"""Multi-instance orchestrator for GAMBIT LLM roles.

Commands: plan | up | down | status | emit-env [--force-direct]
Reads infra/instance_plan.yaml; state persists in infra/.state.json.
"""

import argparse
import copy
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
INFRA_DIR = REPO_ROOT / "infra"
PLAN_PATH = INFRA_DIR / "instance_plan.yaml"
STATE_PATH = INFRA_DIR / ".state.json"
RUNTIME_CONFIGS_DIR = INFRA_DIR / "tabby_configs"
PROXY_RUNTIME_CFG = INFRA_DIR / ".proxy.runtime.json"
RUNTIME_ENV = INFRA_DIR / ".runtime.env"
LOG_DIR = REPO_ROOT / "journal_experiments" / "logs"


def _normalize_model_for_env(model_name: str) -> List[str]:
    """Must match ExLlamaV3Client._normalize_model_suffixes."""
    for prefix in ("exl3:", "exl2:", "exllamav3:"):
        if model_name.lower().startswith(prefix):
            model_name = model_name[len(prefix):]
            break
    base = model_name.lower()
    base = re.sub(r'[_-](exl[23]|gguf|awq|gptq)[_-]?\d*b?p?w?.*$', '', base, flags=re.IGNORECASE)
    base = re.sub(r'[_-]\d+bpw$', '', base, flags=re.IGNORECASE)
    v1 = base.replace('-', '_').replace('.', '_').rstrip('_')
    v2 = re.sub(r'[^a-z0-9]+', '_', base).rstrip('_')
    seen, out = set(), []
    for v in [v1, v2]:
        if v and v not in seen:
            seen.add(v); out.append(v)
    return out


@dataclass
class Placement:
    role: str
    instance_idx: int
    gpu_id: int          # primary GPU; -1 sentinel when preserve_layout=True (multi-GPU)
    port: int
    config_src: str
    config_dst: str
    estimated_gb: float
    preserve_layout: bool = False  # if True: use config_src verbatim (don't collapse gpu_split,
                                   # don't pin CUDA_VISIBLE_DEVICES). For multi-GPU layer-split.


@dataclass
class State:
    placements: List[Placement] = field(default_factory=list)
    pids: Dict[str, int] = field(default_factory=dict)
    proxy_runtime_cfg: str = ""

    def save(self):
        with open(STATE_PATH, "w") as f:
            json.dump({
                "placements": [asdict(p) for p in self.placements],
                "pids": self.pids,
                "proxy_runtime_cfg": self.proxy_runtime_cfg,
            }, f, indent=2)

    @classmethod
    def load(cls) -> "State":
        if not STATE_PATH.exists():
            return cls()
        with open(STATE_PATH) as f:
            data = json.load(f)
        placements = []
        # Defensive load: old state.json files predate the preserve_layout
        # field. Filter to known dataclass field names so future additions
        # also load without crashing.
        known_fields = {f.name for f in fields(Placement)}
        for p in data.get("placements", []):
            placements.append(Placement(**{k: v for k, v in p.items() if k in known_fields}))
        return cls(
            placements=placements,
            pids=data.get("pids", {}),
            proxy_runtime_cfg=data.get("proxy_runtime_cfg", ""),
        )


def query_gpu_free_gb() -> Dict[int, float]:
    """Returns {gpu_id: free_GB} via nvidia-smi."""
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=5, check=True,
    )
    out = {}
    for line in res.stdout.strip().splitlines():
        idx, free_mib = [x.strip() for x in line.split(",")]
        out[int(idx)] = int(free_mib) / 1024.0
    return out


def _resolve_tabby_dir(plan: dict) -> Path:
    # TABBY_DIR env (set in .env per machine) wins; YAML default is a portable ~-relative fallback.
    return Path(os.path.expanduser(os.environ.get("TABBY_DIR") or plan["defaults"]["tabby_dir"]))


def _resolve_tabby_python(plan: dict) -> str:
    return os.path.expanduser(os.environ.get("TABBY_PYTHON") or plan["defaults"]["tabby_python"])


def _read_base_port(plan: dict, role: dict) -> int:
    base_cfg_path = _resolve_tabby_dir(plan) / "configs" / role["base_config"]
    if not base_cfg_path.exists():
        raise FileNotFoundError(f"base config not found: {base_cfg_path}")
    with open(base_cfg_path) as f:
        cfg = yaml.safe_load(f)
    port = cfg.get("network", {}).get("port")
    if not isinstance(port, int):
        raise ValueError(f"base config {role['base_config']} has no integer network.port: got {port!r}")
    return port


def _scan_all_tabby_configs(plan: dict) -> Dict[str, int]:
    """Scan tabbyAPI/configs/*.yml for {normalized_suffix: port}. Last alphabetical wins on collision."""
    cfgs_dir = _resolve_tabby_dir(plan) / "configs"
    if not cfgs_dir.is_dir():
        return {}
    out: Dict[str, int] = {}
    for cfg_path in sorted(cfgs_dir.glob("config_*.yml")):
        try:
            cfg = yaml.safe_load(open(cfg_path))
            mn = cfg.get("model", {}).get("model_name", "")
            port = cfg.get("network", {}).get("port")
            if not isinstance(port, int) or not mn:
                continue
            for suffix in _normalize_model_for_env(mn):
                out[suffix] = port
        except Exception:
            continue
    return out


def virtual_port_for(plan: dict, role: dict) -> int:
    offset = int(plan["defaults"].get("proxy_port_offset", 900))
    return _read_base_port(plan, role) + offset


def plan_placements(plan: dict) -> List[Placement]:
    """Greedy first-fit: prefer declared GPUs, fall back to any. Skips on no fit."""
    safety = float(plan["defaults"].get("safety_margin_gb", 1.0))
    free = query_gpu_free_gb()
    available_gpus = set(free.keys())
    print(f"[plan] Detected {len(available_gpus)} GPU(s): {sorted(available_gpus)}")
    print(f"[plan] GPU free memory (after {safety} GB safety margin):")
    for g, f in sorted(free.items()):
        print(f"  GPU {g}: {f:.1f} GB free → {f - safety:.1f} GB usable")

    tracker = {g: f - safety for g, f in free.items()}
    placements: List[Placement] = []
    used_ports: Dict[int, str] = {}

    for role_name, role in plan["roles"].items():
        instances = int(role["instances"])
        est = float(role["estimated_gb"])
        preferred_raw = list(role.get("preferred_gpus", []))
        # Drop GPU IDs that don't exist on this machine (portable plans).
        preferred = [g for g in preferred_raw if g in available_gpus]
        if preferred_raw and len(preferred) < len(preferred_raw):
            missing = [g for g in preferred_raw if g not in available_gpus]
            print(f"  note: role={role_name}: preferred_gpus {missing} don't exist on this machine; ignoring")
        base_port = _read_base_port(plan, role)
        base_config = role["base_config"]

        per_instance = role.get("per_instance", {}) or {}

        for i in range(instances):
            inst_port = base_port + i
            if inst_port in used_ports:
                raise ValueError(
                    f"port collision: role={role_name} instance={i} would use port {inst_port}, "
                    f"already taken by {used_ports[inst_port]}"
                )
            used_ports[inst_port] = f"{role_name}/{i}"

            # Per-instance override (e.g., layer-split judge_1 across multiple GPUs).
            # When preserve_layout=True, the orchestrator skips FFD packing for this
            # instance — the gpu_split inside the override config is authoritative.
            override = per_instance.get(i, {}) or per_instance.get(str(i), {}) or {}
            inst_config = override.get("config", base_config)
            preserve_layout = bool(override.get("preserve_layout", False))

            if preserve_layout:
                placements.append(Placement(
                    role=role_name, instance_idx=i, gpu_id=-1, port=inst_port,
                    config_src=inst_config, config_dst="", estimated_gb=est,
                    preserve_layout=True,
                ))
                print(f"  {role_name}_{i}: preserve_layout config={inst_config} (multi-GPU; "
                      f"gpu_split decided by config)")
                continue

            candidates_pref = [g for g in preferred if tracker.get(g, -1) >= est]
            candidates_any = [g for g in tracker if tracker[g] >= est and g not in preferred]
            chosen = None
            if candidates_pref:
                chosen = max(candidates_pref, key=lambda g: tracker[g])
            elif candidates_any:
                chosen = max(candidates_any, key=lambda g: tracker[g])
                print(f"  WARN: role={role_name} instance={i}: no preferred GPU has ≥{est}GB, falling back to GPU {chosen}")
            else:
                print(f"  ERROR: role={role_name} instance={i}: no GPU has ≥{est}GB free, skipping")
                continue

            tracker[chosen] -= est
            placements.append(Placement(
                role=role_name, instance_idx=i, gpu_id=chosen, port=inst_port,
                config_src=inst_config, config_dst="", estimated_gb=est,
            ))

    return placements


def render_per_instance_config(p: Placement, plan: dict) -> str:
    """Copy base config and override port. Normally collapses gpu_split into a
    single-GPU allocation (CUDA_VISIBLE_DEVICES handles isolation at launch).
    For preserve_layout instances (layer-split across multiple GPUs), the
    config's gpu_split is kept verbatim and CUDA_VISIBLE_DEVICES is not pinned.
    """
    tabby_dir = _resolve_tabby_dir(plan)
    src_path = tabby_dir / "configs" / p.config_src
    if not src_path.exists():
        raise FileNotFoundError(f"base config not found: {src_path}")

    with open(src_path) as f:
        cfg = yaml.safe_load(f)

    cfg.setdefault("network", {})
    cfg["network"]["port"] = p.port

    cfg.setdefault("model", {})
    if not p.preserve_layout:
        orig_split = cfg["model"].get("gpu_split", [])
        if isinstance(orig_split, list) and len(orig_split) > 0:
            # Sum preserves the original allocation when CUDA_VISIBLE_DEVICES collapses to device 0.
            intended_gb = sum(int(x) for x in orig_split if isinstance(x, (int, float)))
        else:
            intended_gb = int(p.estimated_gb) + 6
        cfg["model"]["gpu_split_auto"] = False
        cfg["model"]["gpu_split"] = [intended_gb]
    # else: keep gpu_split as authored in the source config (e.g., [0, 4, 4])

    RUNTIME_CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "split" if p.preserve_layout else f"gpu{p.gpu_id}"
    dst_path = RUNTIME_CONFIGS_DIR / f"{p.role}_{p.instance_idx}_{suffix}_port{p.port}.yml"
    with open(dst_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
    p.config_dst = str(dst_path)
    return str(dst_path)


def launch_tabby(p: Placement, plan: dict) -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    tabby_dir = _resolve_tabby_dir(plan)
    py = _resolve_tabby_python(plan)
    suffix = "split" if p.preserve_layout else f"gpu{p.gpu_id}"
    log_path = LOG_DIR / f"tabby_{p.role}_{p.instance_idx}_{suffix}_port{p.port}.log"

    env = os.environ.copy()
    if not p.preserve_layout:
        # Single-GPU instance: pin to its assigned GPU.
        env["CUDA_VISIBLE_DEVICES"] = str(p.gpu_id)
    # Else: layer-split — let the process see all GPUs; gpu_split in the config decides layout.

    log_fh = open(log_path, "ab")
    proc = subprocess.Popen(
        [py, "main.py", "--config", p.config_dst],
        cwd=str(tabby_dir),
        env=env,
        stdout=log_fh, stderr=subprocess.STDOUT,
        preexec_fn=os.setpgrp,
        close_fds=True,
    )
    where = "multi-GPU (split)" if p.preserve_layout else f"GPU {p.gpu_id}"
    print(f"  started {p.role}_{p.instance_idx} on {where}:{p.port} (PID {proc.pid}, log {log_path.name})")
    return proc.pid


def wait_healthy(port: int, timeout_s: int = 180) -> bool:
    import urllib.request
    import socket
    socket.setdefaulttimeout(3)
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                body = json.loads(r.read())
                if body.get("status") == "healthy":
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def write_runtime_env(placements: List[Placement], plan: dict) -> str:
    """Emit infra/.runtime.env with role-port + per-model port exports."""
    lines = [
        "# Auto-generated by infra/multi_instance.py — DO NOT EDIT.",
        "",
    ]
    seen_keys = set()
    for role_name, role in plan["roles"].items():
        if not any(p.role == role_name for p in placements):
            continue
        vp = virtual_port_for(plan, role)
        lines.append(f"# role: {role_name}")
        lines.append(f"export {role_name.upper()}_PORT={vp}")

        tabby_dir = _resolve_tabby_dir(plan)
        base_cfg_path = tabby_dir / "configs" / role["base_config"]
        try:
            with open(base_cfg_path) as f:
                base_cfg = yaml.safe_load(f)
            model_name = base_cfg.get("model", {}).get("model_name", "")
        except Exception:
            model_name = ""
        if model_name:
            for suffix in _normalize_model_for_env(model_name):
                key = f"EXLLAMAV3_MODEL_PORT_{suffix}"
                if key in seen_keys: continue
                seen_keys.add(key)
                lines.append(f"export {key}={vp}    # {model_name}")
                lines.append(f"export VLLM_MODEL_PORT_{suffix}={vp}    # {model_name}")
        lines.append("")

    INFRA_DIR.mkdir(parents=True, exist_ok=True)
    with open(RUNTIME_ENV, "w") as f:
        f.write("\n".join(lines) + "\n")
    return str(RUNTIME_ENV)


def write_proxy_runtime_config(placements: List[Placement], plan: dict):
    by_role: Dict[str, List[Placement]] = {}
    for p in placements:
        by_role.setdefault(p.role, []).append(p)

    frontends = []
    for role_name, role in plan["roles"].items():
        if role_name not in by_role:
            continue
        backends = [f"http://127.0.0.1:{p.port}" for p in sorted(by_role[role_name], key=lambda x: x.instance_idx)]
        frontends.append({
            "name": role_name,
            "bind": "127.0.0.1",
            "port": virtual_port_for(plan, role),
            "backends": backends,
        })

    cfg = {
        "frontends": frontends,
        "health_check_interval_s": plan["defaults"].get("proxy_health_check_interval_s", 10),
        "failures_before_down": plan["defaults"].get("proxy_health_check_failures_before_down", 3),
        "successes_before_up": plan["defaults"].get("proxy_health_check_successes_before_up", 1),
    }
    with open(PROXY_RUNTIME_CFG, "w") as f:
        json.dump(cfg, f, indent=2)
    return str(PROXY_RUNTIME_CFG)


def launch_proxy(runtime_cfg_path: str) -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / "proxy.log"
    proxy_py = INFRA_DIR / "proxy.py"
    log_fh = open(log_path, "ab")
    proc = subprocess.Popen(
        [sys.executable, str(proxy_py), "--config", runtime_cfg_path],
        cwd=str(REPO_ROOT),
        stdout=log_fh, stderr=subprocess.STDOUT,
        preexec_fn=os.setpgrp,
        close_fds=True,
    )
    print(f"  started proxy (PID {proc.pid}, log {log_path.name})")
    return proc.pid


def cmd_plan(plan: dict):
    placements = plan_placements(plan)
    if not placements:
        print("[plan] no placements made"); return
    print(f"\n[plan] {len(placements)} instance(s) planned:")
    print(f"  {'role':<12} {'inst':>4} {'gpu':>3} {'port':>5} {'est_gb':>6}  base_config")
    for p in placements:
        print(f"  {p.role:<12} {p.instance_idx:>4} {p.gpu_id:>3} {p.port:>5} {p.estimated_gb:>6.1f}  {p.config_src}")
    # Group by role and warn if not all instances fit
    by_role = {}
    for p in placements:
        by_role.setdefault(p.role, 0)
        by_role[p.role] += 1
    print()
    for role_name, role in plan["roles"].items():
        wanted = int(role["instances"])
        got = by_role.get(role_name, 0)
        flag = "✓" if got == wanted else "WARN"
        print(f"  {flag}  role={role_name}: planned {got}/{wanted} instances")


def cmd_up(plan: dict):
    state = State.load()
    if state.pids:
        print(f"[up] state.json shows {len(state.pids)} processes already running. Run 'down' first.")
        return

    placements = plan_placements(plan)
    if not placements:
        print("[up] no placements; aborting"); return

    print(f"\n[up] generating per-instance configs and launching {len(placements)} TabbyAPI instance(s)…")
    for p in placements:
        render_per_instance_config(p, plan)
        pid = launch_tabby(p, plan)
        state.pids[f"{p.role}_{p.instance_idx}"] = pid
        state.placements.append(p)
        state.save()      # save incrementally so a crash mid-launch is recoverable

    print(f"\n[up] waiting for instances to report healthy (180s each)…")
    healthy_set = set()
    for p in placements:
        ok = wait_healthy(p.port)
        if ok:
            healthy_set.add(p.port)
            print(f"  ✓ {p.role}_{p.instance_idx} on :{p.port} healthy")
        else:
            print(f"  ✗ {p.role}_{p.instance_idx} on :{p.port} FAILED to become healthy in 180s")

    if not healthy_set:
        print("[up] no instances came up; aborting proxy launch")
        return

    print(f"\n[up] writing proxy config + runtime env + launching proxy…")
    cfg_path = write_proxy_runtime_config(placements, plan)
    state.proxy_runtime_cfg = cfg_path
    env_path = write_runtime_env(placements, plan)
    print(f"  wrote runtime env: {env_path}")
    proxy_pid = launch_proxy(cfg_path)
    state.pids["proxy"] = proxy_pid
    state.save()

    print(f"\n[up] verifying virtual ports respond…")
    time.sleep(3)
    placed_roles = {p.role for p in placements}
    for role_name, role in plan["roles"].items():
        if role_name not in placed_roles:
            continue
        vp = virtual_port_for(plan, role)
        ok = wait_healthy(vp, timeout_s=15)
        flag = "✓" if ok else "✗"
        print(f"  {flag} {role_name} virtual port :{vp}")

    # Spawn the auto-restart watcher (detached) so dead instances/proxy come back automatically.
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    watch_log = LOG_DIR / "watch.log"
    watch_proc = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "watch"],
        cwd=str(REPO_ROOT),
        stdout=open(watch_log, "ab"), stderr=subprocess.STDOUT,
        preexec_fn=os.setpgrp,
        close_fds=True,
    )
    state.pids["watch"] = watch_proc.pid
    state.save()
    print(f"  started watch daemon (PID {watch_proc.pid}, log {watch_log.name})")

    print(f"\n[up] DONE. State persisted to {STATE_PATH}")
    print(f"     Clients should use virtual ports:")
    for role_name, role in plan["roles"].items():
        if role_name in placed_roles:
            print(f"       {role_name}: http://127.0.0.1:{virtual_port_for(plan, role)}")


def cmd_status(_plan: dict):
    state = State.load()
    if not state.pids:
        print("[status] nothing tracked in state.json — nothing was started by us, or 'down' was already called")
        return
    print(f"[status] {len(state.pids)} tracked PIDs:")
    print(f"  {'name':<20} {'pid':>8} {'alive':>6} {'etime':>10} {'cmd':<60}")
    for name, pid in state.pids.items():
        alive = pid_alive(pid)
        etime = ps_etime(pid) if alive else "—"
        cmd = ps_cmd(pid)[:60] if alive else "—"
        print(f"  {name:<20} {pid:>8} {'✓' if alive else '✗':>6} {etime:>10} {cmd:<60}")

    # Probe proxy /__proxy/status if alive
    if "proxy" in state.pids and pid_alive(state.pids["proxy"]):
        print("\n[status] proxy frontend → backend health:")
        # Find the first virtual port to probe; the endpoint is the same on every fe
        try:
            with open(state.proxy_runtime_cfg) as f:
                rcfg = json.load(f)
            if rcfg["frontends"]:
                vp = rcfg["frontends"][0]["port"]
                import urllib.request
                with urllib.request.urlopen(f"http://127.0.0.1:{vp}/__proxy/status", timeout=3) as r:
                    data = json.loads(r.read())
                for fe in data:
                    print(f"  {fe['frontend']:<12} bind={fe['bind']}")
                    for b in fe['backends']:
                        flag = "✓" if b['healthy'] else "✗"
                        print(f"      {flag} {b['url']:<32} active={b['active']:>3} total={b['total']:>5} fails={b['fails']}")
        except Exception as e:
            print(f"  (could not query proxy status: {e})")


def cmd_down(_plan: dict):
    state = State.load()
    if not state.pids:
        print("[down] nothing tracked; nothing to stop")
        return
    # Order: kill watch first (so it doesn't try to revive things), then proxy (no new requests), then TabbyAPIs.
    order = ([n for n in state.pids if n == "watch"]
             + [n for n in state.pids if n == "proxy"]
             + [n for n in state.pids if n not in ("watch", "proxy")])
    for name in order:
        pid = state.pids[name]
        if not pid_alive(pid):
            print(f"  - {name} (PID {pid}) already gone")
            continue
        print(f"  - stopping {name} (PID {pid})…")
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            try: os.kill(pid, signal.SIGTERM)
            except ProcessLookupError: pass
    time.sleep(5)
    for name, pid in state.pids.items():
        if pid_alive(pid):
            print(f"  - {name} still alive after SIGTERM, sending SIGKILL")
            try: os.killpg(os.getpgid(pid), signal.SIGKILL)
            except Exception:
                try: os.kill(pid, signal.SIGKILL)
                except Exception: pass

    if STATE_PATH.exists():
        STATE_PATH.unlink()
    if RUNTIME_ENV.exists():
        RUNTIME_ENV.unlink()
    print("[down] DONE")


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def ps_etime(pid: int) -> str:
    try:
        r = subprocess.run(["ps", "-o", "etime=", "-p", str(pid)], capture_output=True, text=True, timeout=3)
        return r.stdout.strip()
    except Exception:
        return "?"


def ps_cmd(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode("utf-8", errors="replace").strip()
    except Exception:
        return "?"


def load_plan(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def cmd_watch(plan: dict):
    """Long-running daemon: restart any tracked TabbyAPI/proxy that dies."""
    POLL_S = 30
    print(f"[watch] armed; polling every {POLL_S}s")
    while True:
        try:
            state = State.load()
            if not state.pids:
                time.sleep(POLL_S); continue

            placement_by_name = {f"{p.role}_{p.instance_idx}": p for p in state.placements}
            changed = False

            for name in list(state.pids):
                pid = state.pids[name]
                if pid_alive(pid):
                    continue

                if name == "proxy":
                    print(f"[watch] proxy (was PID {pid}) DOWN — restarting")
                    new_pid = launch_proxy(state.proxy_runtime_cfg)
                    state.pids["proxy"] = new_pid
                else:
                    placement = placement_by_name.get(name)
                    if placement is None:
                        print(f"[watch] {name} (was PID {pid}) DOWN but no placement on file — skipping")
                        continue
                    where = "multi-GPU (split)" if placement.preserve_layout else f"GPU {placement.gpu_id}"
                    print(f"[watch] {name} (was PID {pid}) DOWN on {where}:{placement.port} — restarting")
                    render_per_instance_config(placement, plan)
                    new_pid = launch_tabby(placement, plan)
                    state.pids[name] = new_pid
                    if not wait_healthy(placement.port, timeout_s=120):
                        print(f"[watch]   ✗ {name} did not become healthy after restart")
                changed = True

            if changed:
                state.save()
        except Exception as e:
            print(f"[watch] error: {type(e).__name__}: {e}", flush=True)
        time.sleep(POLL_S)


def cmd_emit_env(plan: dict, force_direct: bool = False):
    """Emit runtime env: active-role port exports + per-model ports for all known configs.

    Default is proxy mode (uses virtual ports → load-balanced across all instances
    declared in instance_plan.yaml). Pass force_direct=True ONLY for one-off
    debugging of a single backend; this bypasses the proxy and silently sends
    all traffic to instance 0 of each role, wasting any additional instances'
    GPU memory.
    """
    if force_direct:
        multi_roles = {
            r: int(plan["roles"][r].get("instances", 1) or 1)
            for r in plan["roles"]
            if int(plan["roles"][r].get("instances", 1) or 1) > 1
        }
        if multi_roles:
            print("[emit-env] WARNING: --force-direct on multi-instance plan:")
            for r, n in multi_roles.items():
                print(f"           {r}: {n} instances → only instance 0 will receive traffic")
            print("           Other instances will be loaded but idle.")

    INFRA_DIR.mkdir(parents=True, exist_ok=True)
    mode = "direct" if force_direct else "multi"
    lines = [
        "# Auto-generated by infra/multi_instance.py — DO NOT EDIT.",
        f"# Mode: {mode}",
        "",
        f"export ORCHESTRATOR_MODE={mode}",
        "",
    ]
    seen_keys: Dict[str, int] = {}

    for role_name, role in plan["roles"].items():
        if force_direct:
            port = _read_base_port(plan, role)
        else:
            port = virtual_port_for(plan, role)
        lines.append(f"# role: {role_name}")
        lines.append(f"export {role_name.upper()}_PORT={port}")
        base_cfg_path = _resolve_tabby_dir(plan) / "configs" / role["base_config"]
        try:
            base_cfg = yaml.safe_load(open(base_cfg_path))
            model_name = base_cfg.get("model", {}).get("model_name", "")
        except Exception:
            model_name = ""
        if model_name:
            for suffix in _normalize_model_for_env(model_name):
                key = f"EXLLAMAV3_MODEL_PORT_{suffix}"
                if key in seen_keys: continue
                seen_keys[key] = port
                lines.append(f"export {key}={port}    # {model_name}")
                lines.append(f"export VLLM_MODEL_PORT_{suffix}={port}    # {model_name}")
        lines.append("")

    all_configs = _scan_all_tabby_configs(plan)
    extras = [(k, p) for k, p in sorted(all_configs.items()) if f"EXLLAMAV3_MODEL_PORT_{k}" not in seen_keys]
    if extras:
        lines.append(f"# from {_resolve_tabby_dir(plan)}/configs/")
        for suffix, port in extras:
            key = f"EXLLAMAV3_MODEL_PORT_{suffix}"
            seen_keys[key] = port
            lines.append(f"export {key}={port}")
            lines.append(f"export VLLM_MODEL_PORT_{suffix}={port}")
        lines.append("")

    n_entries = len([k for k in seen_keys if k.startswith('EXLLAMAV3_MODEL_PORT_')])
    with open(RUNTIME_ENV, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[emit-env] wrote {RUNTIME_ENV} (mode={mode}, "
          f"{n_entries} model port entries, EXLLAMAV3_MODEL_PORT_* + VLLM_MODEL_PORT_*)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["plan", "up", "down", "status", "emit-env", "watch"])
    parser.add_argument("--plan", default=str(PLAN_PATH), help="path to instance_plan.yaml")
    parser.add_argument("--force-direct", action="store_true",
                        help="(emit-env only) emit direct-mode env (bypasses proxy → only "
                             "instance 0 of each role gets traffic). For one-off backend "
                             "debugging only; bumps GPU memory budget for nothing on multi-"
                             "instance plans.")
    args = parser.parse_args()

    plan = load_plan(Path(args.plan))
    if args.command == "emit-env":
        cmd_emit_env(plan, force_direct=args.force_direct)
        return
    {
        "plan": cmd_plan,
        "up": cmd_up,
        "status": cmd_status,
        "down": cmd_down,
        "watch": cmd_watch,
    }[args.command](plan)


if __name__ == "__main__":
    main()
