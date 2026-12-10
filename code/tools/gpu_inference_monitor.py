#!/usr/bin/env python3
"""
GPU + Inference Performance Monitor for TabbyAPI ExLlamaV3 experiments.
Monitors GPU utilization, VRAM, and inference throughput across models.
"""

import subprocess
import time
import json
import csv
import sys
import os
from datetime import datetime
from collections import defaultdict
import threading
import signal

try:
    import requests
except ImportError:
    print("Installing requests...")
    subprocess.run([sys.executable, "-m", "pip", "install", "requests", "-q"])
    import requests

# Configuration
PORTS = {
    5017: "Qwen3-8B (Judge)",
    5018: "Qwen3-8B (Target)",
    5040: "Mistral-24B (Reflective)"
}
SAMPLE_INTERVAL = 2  # seconds
OUTPUT_DIR = "/home/cluster-user/Documents/Auto_LLM/logs/gpu_monitor"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Global state
running = True
inference_stats = defaultdict(lambda: {
    "total_requests": 0,
    "total_tokens_generated": 0,
    "total_prompt_tokens": 0,
    "last_request_time": None,
    "active_requests": 0,
    "requests_per_interval": 0,
    "tokens_per_interval": 0
})

def signal_handler(sig, frame):
    global running
    print("\n[!] Stopping monitor...")
    running = False

signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

def get_gpu_stats():
    """Get GPU utilization and memory stats via nvidia-smi."""
    try:
        result = subprocess.run([
            "nvidia-smi",
            "--query-gpu=index,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu",
            "--format=csv,noheader,nounits"
        ], capture_output=True, text=True, timeout=5)

        gpu_stats = []
        for line in result.stdout.strip().split('\n'):
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 6:
                gpu_stats.append({
                    "gpu_id": int(parts[0]),
                    "utilization_pct": float(parts[1]) if parts[1] != '[N/A]' else 0,
                    "memory_used_mb": float(parts[2]) if parts[2] != '[N/A]' else 0,
                    "memory_total_mb": float(parts[3]) if parts[3] != '[N/A]' else 0,
                    "power_w": float(parts[4]) if parts[4] != '[N/A]' else 0,
                    "temp_c": float(parts[5]) if parts[5] != '[N/A]' else 0
                })
        return gpu_stats
    except Exception as e:
        print(f"Error getting GPU stats: {e}")
        return []

def get_gpu_process_stats():
    """Get per-process GPU memory usage."""
    try:
        result = subprocess.run([
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits"
        ], capture_output=True, text=True, timeout=5)

        # Get UUID to index mapping
        uuid_result = subprocess.run([
            "nvidia-smi", "--query-gpu=uuid,index", "--format=csv,noheader"
        ], capture_output=True, text=True, timeout=5)

        uuid_to_idx = {}
        for line in uuid_result.stdout.strip().split('\n'):
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 2:
                uuid_to_idx[parts[0]] = int(parts[1])

        process_stats = defaultdict(lambda: defaultdict(float))
        for line in result.stdout.strip().split('\n'):
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 3:
                pid = parts[0]
                gpu_idx = uuid_to_idx.get(parts[1], -1)
                mem = float(parts[2]) if parts[2] != '[N/A]' else 0
                process_stats[pid][gpu_idx] = mem

        return dict(process_stats)
    except Exception as e:
        print(f"Error getting process stats: {e}")
        return {}

def get_model_stats(port):
    """Get current model stats from TabbyAPI."""
    try:
        # Get generation stats
        resp = requests.get(f"http://localhost:{port}/v1/generation_stats", timeout=2)
        if resp.status_code == 200:
            return resp.json()
    except:
        pass
    return None

def get_health_stats(port):
    """Get health/queue stats from TabbyAPI."""
    try:
        resp = requests.get(f"http://localhost:{port}/health", timeout=2)
        if resp.status_code == 200:
            return resp.json()
    except:
        pass
    return None

def print_dashboard(gpu_stats, process_stats, model_stats, elapsed_time):
    """Print a real-time dashboard."""
    os.system('clear' if os.name == 'posix' else 'cls')

    print("=" * 80)
    print(f"  GPU + INFERENCE MONITOR  |  Elapsed: {elapsed_time:.0f}s / 840s  |  {datetime.now().strftime('%H:%M:%S')}")
    print("=" * 80)

    # GPU Stats
    print("\n┌─ GPU UTILIZATION & MEMORY ────────────────────────────────────────────────┐")
    for gpu in gpu_stats:
        mem_pct = (gpu['memory_used_mb'] / gpu['memory_total_mb'] * 100) if gpu['memory_total_mb'] > 0 else 0
        util_bar = "█" * int(gpu['utilization_pct'] / 5) + "░" * (20 - int(gpu['utilization_pct'] / 5))
        mem_bar = "█" * int(mem_pct / 5) + "░" * (20 - int(mem_pct / 5))
        print(f"│ GPU {gpu['gpu_id']}: Util [{util_bar}] {gpu['utilization_pct']:5.1f}%  "
              f"Mem [{mem_bar}] {gpu['memory_used_mb']/1024:5.1f}/{gpu['memory_total_mb']/1024:.0f}GB")
        print(f"│       Power: {gpu['power_w']:5.0f}W  Temp: {gpu['temp_c']:.0f}°C")
    print("└──────────────────────────────────────────────────────────────────────────┘")

    # Model Stats
    print("\n┌─ MODEL INFERENCE STATS ───────────────────────────────────────────────────┐")
    for port, name in PORTS.items():
        stats = model_stats.get(port, {})
        if stats:
            tokens_gen = stats.get('tokens_generated', 0)
            tokens_per_sec = stats.get('tokens_per_second', 0)
            queue_depth = stats.get('queue_depth', 0)
            cached = stats.get('cached_tokens', 0)
            print(f"│ {name:30} │ {tokens_per_sec:6.1f} tok/s │ Queue: {queue_depth:2} │ Gen: {tokens_gen:8}")
        else:
            print(f"│ {name:30} │ No stats available")
    print("└──────────────────────────────────────────────────────────────────────────┘")

    # Bottleneck Analysis
    print("\n┌─ BOTTLENECK ANALYSIS ─────────────────────────────────────────────────────┐")

    # Identify potential issues
    issues = []

    # Check GPU utilization imbalance
    if gpu_stats:
        utils = [g['utilization_pct'] for g in gpu_stats]
        mem_pcts = [(g['memory_used_mb'] / g['memory_total_mb'] * 100) for g in gpu_stats]

        max_util_gpu = max(range(len(utils)), key=lambda i: utils[i])
        min_util_gpu = min(range(len(utils)), key=lambda i: utils[i])

        if max(utils) - min(utils) > 20:
            issues.append(f"Util imbalance: GPU {max_util_gpu} @ {utils[max_util_gpu]:.0f}% vs GPU {min_util_gpu} @ {utils[min_util_gpu]:.0f}%")

        if max(mem_pcts) > 95:
            high_mem_gpu = max(range(len(mem_pcts)), key=lambda i: mem_pcts[i])
            issues.append(f"GPU {high_mem_gpu} near VRAM limit ({mem_pcts[high_mem_gpu]:.0f}%)")

        if min(mem_pcts) < 50 and max(mem_pcts) > 85:
            low_mem_gpu = min(range(len(mem_pcts)), key=lambda i: mem_pcts[i])
            issues.append(f"GPU {low_mem_gpu} underutilized ({mem_pcts[low_mem_gpu]:.0f}% VRAM) - rebalance?")

    for issue in issues[:3]:
        print(f"│ ⚠️  {issue}")

    if not issues:
        print("│ ✓ No obvious bottlenecks detected")

    print("└──────────────────────────────────────────────────────────────────────────┘")

    print("\n[Press Ctrl+C to stop and generate report]")

def main():
    global running

    start_time = time.time()
    duration = 14 * 60  # 14 minutes

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_file = os.path.join(OUTPUT_DIR, f"gpu_monitor_{timestamp}.csv")
    json_file = os.path.join(OUTPUT_DIR, f"gpu_monitor_{timestamp}.json")

    all_samples = []

    print(f"[*] Starting GPU monitor for {duration}s")
    print(f"[*] Output: {csv_file}")
    print(f"[*] Monitoring ports: {list(PORTS.keys())}")

    # CSV header
    with open(csv_file, 'w', newline='') as f:
        writer = csv.writer(f)
        header = [
            'timestamp', 'elapsed_s',
            'gpu0_util', 'gpu0_mem_mb', 'gpu0_power', 'gpu0_temp',
            'gpu1_util', 'gpu1_mem_mb', 'gpu1_power', 'gpu1_temp',
            'gpu2_util', 'gpu2_mem_mb', 'gpu2_power', 'gpu2_temp',
        ]
        for port in PORTS:
            header.extend([f'port_{port}_tps', f'port_{port}_queue'])
        writer.writerow(header)

    sample_count = 0
    while running and (time.time() - start_time) < duration:
        elapsed = time.time() - start_time

        # Collect stats
        gpu_stats = get_gpu_stats()
        process_stats = get_gpu_process_stats()

        model_stats = {}
        for port in PORTS:
            stats = get_model_stats(port)
            if stats:
                model_stats[port] = stats

        # Store sample
        sample = {
            "timestamp": datetime.now().isoformat(),
            "elapsed_s": elapsed,
            "gpu_stats": gpu_stats,
            "model_stats": model_stats
        }
        all_samples.append(sample)

        # Write to CSV
        with open(csv_file, 'a', newline='') as f:
            writer = csv.writer(f)
            row = [datetime.now().isoformat(), f"{elapsed:.1f}"]

            for i in range(3):
                if i < len(gpu_stats):
                    g = gpu_stats[i]
                    row.extend([g['utilization_pct'], g['memory_used_mb'], g['power_w'], g['temp_c']])
                else:
                    row.extend([0, 0, 0, 0])

            for port in [5017, 5020, 5040]:
                stats = model_stats.get(port, {})
                row.extend([
                    stats.get('tokens_per_second', 0),
                    stats.get('queue_depth', 0)
                ])

            writer.writerow(row)

        # Display dashboard
        print_dashboard(gpu_stats, process_stats, model_stats, elapsed)

        sample_count += 1
        time.sleep(SAMPLE_INTERVAL)

    # Save full JSON
    with open(json_file, 'w') as f:
        json.dump({
            "config": {
                "duration_s": duration,
                "sample_interval_s": SAMPLE_INTERVAL,
                "ports": PORTS
            },
            "samples": all_samples
        }, f, indent=2)

    # Generate summary report
    print("\n" + "=" * 80)
    print("  MONITORING COMPLETE - ANALYSIS REPORT")
    print("=" * 80)

    if all_samples:
        # Calculate averages
        gpu_avg = [{"util": 0, "mem": 0, "power": 0} for _ in range(3)]
        gpu_max = [{"util": 0, "mem": 0} for _ in range(3)]
        gpu_min = [{"util": 100, "mem": float('inf')} for _ in range(3)]

        model_tps_sum = {p: 0 for p in PORTS}
        model_tps_count = {p: 0 for p in PORTS}
        model_tps_max = {p: 0 for p in PORTS}

        for sample in all_samples:
            for g in sample.get('gpu_stats', []):
                idx = g['gpu_id']
                if idx < 3:
                    gpu_avg[idx]['util'] += g['utilization_pct']
                    gpu_avg[idx]['mem'] += g['memory_used_mb']
                    gpu_avg[idx]['power'] += g['power_w']
                    gpu_max[idx]['util'] = max(gpu_max[idx]['util'], g['utilization_pct'])
                    gpu_max[idx]['mem'] = max(gpu_max[idx]['mem'], g['memory_used_mb'])
                    gpu_min[idx]['util'] = min(gpu_min[idx]['util'], g['utilization_pct'])
                    gpu_min[idx]['mem'] = min(gpu_min[idx]['mem'], g['memory_used_mb'])

            for port, stats in sample.get('model_stats', {}).items():
                if port in model_tps_sum:
                    tps = stats.get('tokens_per_second', 0)
                    if tps > 0:
                        model_tps_sum[port] += tps
                        model_tps_count[port] += 1
                        model_tps_max[port] = max(model_tps_max[port], tps)

        n = len(all_samples)
        print("\n┌─ GPU SUMMARY ─────────────────────────────────────────────────────────────┐")
        for i in range(3):
            avg_util = gpu_avg[i]['util'] / n if n > 0 else 0
            avg_mem = gpu_avg[i]['mem'] / n if n > 0 else 0
            avg_power = gpu_avg[i]['power'] / n if n > 0 else 0
            print(f"│ GPU {i}: Avg Util: {avg_util:5.1f}%  (min: {gpu_min[i]['util']:5.1f}%, max: {gpu_max[i]['util']:5.1f}%)")
            print(f"│        Avg VRAM: {avg_mem/1024:5.1f}GB (min: {gpu_min[i]['mem']/1024:5.1f}GB, max: {gpu_max[i]['mem']/1024:5.1f}GB)")
            print(f"│        Avg Power: {avg_power:5.0f}W")
        print("└───────────────────────────────────────────────────────────────────────────┘")

        print("\n┌─ MODEL THROUGHPUT SUMMARY ─────────────────────────────────────────────────┐")
        for port, name in PORTS.items():
            count = model_tps_count[port]
            avg_tps = model_tps_sum[port] / count if count > 0 else 0
            max_tps = model_tps_max[port]
            print(f"│ {name:30} │ Avg: {avg_tps:6.1f} tok/s │ Max: {max_tps:6.1f} tok/s")
        print("└───────────────────────────────────────────────────────────────────────────┘")

        # Recommendations
        print("\n┌─ RECOMMENDATIONS ──────────────────────────────────────────────────────────┐")

        # Check for GPU imbalance
        avg_utils = [gpu_avg[i]['util'] / n for i in range(3)]
        avg_mems = [gpu_avg[i]['mem'] / n for i in range(3)]

        if max(avg_mems) / min(avg_mems) > 2:
            low_gpu = avg_mems.index(min(avg_mems))
            high_gpu = avg_mems.index(max(avg_mems))
            print(f"│ ⚠️  VRAM imbalance: GPU {low_gpu} has {avg_mems[low_gpu]/1024:.1f}GB vs GPU {high_gpu} with {avg_mems[high_gpu]/1024:.1f}GB")
            print(f"│    Consider redistributing model layers to GPU {low_gpu}")

        if min(avg_utils) < 50 and max(avg_utils) > 80:
            low_util_gpu = avg_utils.index(min(avg_utils))
            print(f"│ ⚠️  GPU {low_util_gpu} underutilized ({avg_utils[low_util_gpu]:.0f}%)")
            print(f"│    This GPU may be waiting on others - check model split")

        # Check for memory pressure
        for i in range(3):
            max_mem = gpu_max[i]['mem']
            if max_mem > 22000:  # Near 24GB limit
                print(f"│ ⚠️  GPU {i} near VRAM limit ({max_mem/1024:.1f}GB) - may cause cache thrashing")

        print("└───────────────────────────────────────────────────────────────────────────┘")

    print(f"\n[*] Full data saved to:")
    print(f"    CSV: {csv_file}")
    print(f"    JSON: {json_file}")

    return csv_file, json_file

if __name__ == "__main__":
    main()
