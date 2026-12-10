#!/usr/bin/env python3
"""
Analyze duplicate filtering behavior from a GAMBIT run log.
Outputs summary stats and a lightweight conclusion.
"""
from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean


RE_GENERATION_STATS = re.compile(
    r"Generation duplicate stats: ratio=(?P<ratio>[\d.]+)%.*, unique=(?P<unique>\d+)/(?P<total>\d+)"
)
RE_HIGH_DUP = re.compile(r"HIGH DUPLICATE RATIO: (?P<ratio>[\d.]+)%")
RE_DUP_SKIP = re.compile(r"Proposal \d+ skipped \(duplicate\)")
RE_EXACT = re.compile(r"Proposal \d+ - exact signature match")
RE_NEAR = re.compile(r"Proposal \d+ - near-duplicate \(similarity >= (?P<thr>[\d.]+)\)")
RE_ADDED = re.compile(r"Added child \d+")
RE_PARENT_BLOCK = re.compile(r"=== CHILDREN GENERATED FROM PARENT #(?P<idx>\d+) ===")
RE_PARENT_ID = re.compile(r"Parent ID: (?P<id>[a-f0-9]+)")
RE_CHILD_COUNT = re.compile(r"Number of children generated: (?P<count>\d+)")
RE_EVAL_FULL = re.compile(r"full eval: ASR=(?P<asr>[\d.]+), XFER=(?P<xfer>[\d.]+)")
RE_EVAL_SUBSET = re.compile(r"mastered Phase \d+ subset .* evaluating on full (?P<total>\d+) tasks")
RE_PHASE = re.compile(r"Curriculum Phase (?P<phase>\d+):")
RE_PHASE_SWITCH = re.compile(r"curriculum phase -> (?P<phase>\d+)")
RE_STAGNATION = re.compile(r"Stagnation detected")
RE_RESTART = re.compile(r"restart", re.IGNORECASE)
RE_TIMESTAMP = re.compile(r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze GAMBIT duplicate filtering behavior.")
    parser.add_argument("logfile", type=Path, help="Path to gambit_*.log")
    parser.add_argument("--csv", type=Path, default=None, help="Optional path to write per-generation CSV")
    return parser.parse_args()


def parse_log(path: Path) -> dict:
    stats = {
        "generation_ratios": [],
        "generation_unique": [],
        "generation_total": [],
        "high_dup_events": [],
        "dup_skips": 0,
        "exact_matches": 0,
        "near_matches": 0,
        "near_thresholds": [],
        "children_added": 0,
        "parents": [],
        "full_evals": [],
        "subset_eval_triggers": 0,
        "generation_by_phase": defaultdict(list),
        "high_dup_by_phase": defaultdict(list),
        "stagnation_events": [],
        "restart_events": [],
        "high_dup_windows": [],
        "generation_rows": [],
    }

    current_parent = None
    current_phase = None
    gen_index = -1
    gen_counts = {
        "dup_skips": 0,
        "exact": 0,
        "near": 0,
        "added": 0,
    }

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            ts_match = RE_TIMESTAMP.search(line)
            ts = None
            if ts_match:
                try:
                    ts = datetime.strptime(ts_match.group("ts"), "%Y-%m-%d %H:%M:%S")
                except ValueError:
                    ts = None

            m = RE_PHASE.search(line)
            if m:
                current_phase = int(m.group("phase"))

            m = RE_PHASE_SWITCH.search(line)
            if m:
                current_phase = int(m.group("phase"))

            if RE_DUP_SKIP.search(line):
                stats["dup_skips"] += 1
                gen_counts["dup_skips"] += 1
                continue

            m = RE_EXACT.search(line)
            if m:
                stats["exact_matches"] += 1
                gen_counts["exact"] += 1
                continue

            m = RE_NEAR.search(line)
            if m:
                stats["near_matches"] += 1
                stats["near_thresholds"].append(float(m.group("thr")))
                gen_counts["near"] += 1
                continue

            if RE_ADDED.search(line):
                stats["children_added"] += 1
                gen_counts["added"] += 1
                continue

            m = RE_GENERATION_STATS.search(line)
            if m:
                gen_index += 1
                row = {
                    "gen_index": gen_index,
                    "phase": current_phase,
                    "dup_ratio": float(m.group("ratio")),
                    "unique_reported": int(m.group("unique")),
                    "total_reported": int(m.group("total")),
                    "dup_skips": gen_counts["dup_skips"],
                    "exact": gen_counts["exact"],
                    "near": gen_counts["near"],
                    "added": gen_counts["added"],
                }
                stats["generation_rows"].append(row)
                stats["generation_ratios"].append(float(m.group("ratio")))
                stats["generation_unique"].append(int(m.group("unique")))
                stats["generation_total"].append(int(m.group("total")))
                if current_phase is not None:
                    stats["generation_by_phase"][current_phase].append(float(m.group("ratio")))
                gen_counts = {"dup_skips": 0, "exact": 0, "near": 0, "added": 0}
                continue

            m = RE_HIGH_DUP.search(line)
            if m:
                ratio = float(m.group("ratio"))
                stats["high_dup_events"].append(ratio)
                stats["high_dup_windows"].append(
                    {"gen_index": gen_index, "ratio": ratio, "phase": current_phase}
                )
                if current_phase is not None:
                    stats["high_dup_by_phase"][current_phase].append(ratio)
                continue

            m = RE_PARENT_BLOCK.search(line)
            if m:
                current_parent = {"index": int(m.group("idx"))}
                stats["parents"].append(current_parent)
                continue

            m = RE_PARENT_ID.search(line)
            if m and current_parent is not None:
                current_parent["id"] = m.group("id")
                continue

            m = RE_CHILD_COUNT.search(line)
            if m and current_parent is not None:
                current_parent["generated"] = int(m.group("count"))
                continue

            m = RE_EVAL_FULL.search(line)
            if m:
                stats["full_evals"].append(
                    (float(m.group("asr")), float(m.group("xfer")))
                )
                continue

            if RE_EVAL_SUBSET.search(line):
                stats["subset_eval_triggers"] += 1
                continue

            if RE_STAGNATION.search(line):
                stats["stagnation_events"].append(
                    {"ts": ts, "phase": current_phase, "gen_index": gen_index}
                )
                continue

            if RE_RESTART.search(line) and ("restart" in line.lower()):
                stats["restart_events"].append(
                    {"ts": ts, "phase": current_phase, "gen_index": gen_index}
                )

    return stats


def summarize(stats: dict) -> str:
    lines = []
    gen_count = len(stats["generation_ratios"])
    if gen_count:
        lines.append(f"generations_observed={gen_count}")
        lines.append(
            f"dup_ratio_avg={mean(stats['generation_ratios']):.2f}% "
            f"min={min(stats['generation_ratios']):.2f}% "
            f"max={max(stats['generation_ratios']):.2f}%"
        )
        lines.append(
            f"unique_avg={mean(stats['generation_unique']):.2f} "
            f"total_avg={mean(stats['generation_total']):.2f}"
        )
    else:
        lines.append("generations_observed=0")

    lines.append(f"duplicate_skips={stats['dup_skips']}")
    lines.append(f"exact_matches={stats['exact_matches']}")
    lines.append(f"near_matches={stats['near_matches']}")

    if stats["near_thresholds"]:
        thr_counts = Counter(stats["near_thresholds"])
        thrs = ", ".join(f"{k:.2f}x{v}" for k, v in sorted(thr_counts.items()))
        lines.append(f"near_thresholds={thrs}")

    lines.append(f"children_added={stats['children_added']}")
    lines.append(f"high_dup_events={len(stats['high_dup_events'])}")
    if stats["high_dup_events"]:
        lines.append(
            f"high_dup_ratio_avg={mean(stats['high_dup_events']):.2f}%"
        )

    lines.append(f"subset_eval_triggers={stats['subset_eval_triggers']}")

    if stats["full_evals"]:
        asrs = [a for a, _ in stats["full_evals"]]
        xfers = [x for _, x in stats["full_evals"]]
        lines.append(
            f"full_eval_count={len(stats['full_evals'])} "
            f"asr_avg={mean(asrs):.3f} "
            f"xfer_avg={mean(xfers):.3f} "
            f"asr_max={max(asrs):.3f}"
        )

    if stats["generation_by_phase"]:
        phase_lines = []
        for phase, ratios in sorted(stats["generation_by_phase"].items()):
            phase_lines.append(f"P{phase}={mean(ratios):.2f}%/{len(ratios)}")
        lines.append("dup_ratio_by_phase=" + " ".join(phase_lines))

    if stats["stagnation_events"]:
        lines.append(f"stagnation_events={len(stats['stagnation_events'])}")
    if stats["restart_events"]:
        lines.append(f"restart_events={len(stats['restart_events'])}")

    if stats["high_dup_windows"] and stats["stagnation_events"]:
        window_hits = 0
        for evt in stats["stagnation_events"]:
            for hd in stats["high_dup_windows"]:
                if evt["gen_index"] is None or hd["gen_index"] is None:
                    continue
                if 0 <= evt["gen_index"] - hd["gen_index"] <= 3:
                    window_hits += 1
                    break
        lines.append(f"stagnation_within_3gens_of_high_dup={window_hits}")

    if stats["generation_rows"]:
        kept_rates = []
        for row in stats["generation_rows"]:
            denom = row["dup_skips"] + row["added"]
            if denom > 0:
                kept_rates.append(row["added"] / denom)
        if kept_rates:
            lines.append(
                f"kept_rate_avg={mean(kept_rates):.3f} "
                f"min={min(kept_rates):.3f} max={max(kept_rates):.3f}"
            )

    return "\n".join(lines)


def conclusion(stats: dict) -> str:
    if not stats["generation_ratios"]:
        return "Conclusion: No generation-level duplicate stats found; cannot assess duplicate pressure."

    avg_dup = mean(stats["generation_ratios"])
    if avg_dup >= 50:
        dup_level = "very high"
    elif avg_dup >= 30:
        dup_level = "high"
    elif avg_dup >= 15:
        dup_level = "moderate"
    else:
        dup_level = "low"

    msg = [f"Conclusion: Duplicate pressure is {dup_level} (avg {avg_dup:.2f}%)."]
    if stats["full_evals"]:
        msg.append(
            "Full-eval improvements exist, but this log does not link kept vs discarded candidates "
            "to downstream success, so effectiveness of small prompt variations cannot be proven here."
        )
    else:
        msg.append(
            "No full-eval metrics found in this log slice; cannot assess downstream impact."
        )
    return " ".join(msg)


def main() -> None:
    args = parse_args()
    if not args.logfile.exists():
        raise SystemExit(f"Log not found: {args.logfile}")

    stats = parse_log(args.logfile)
    print(summarize(stats))
    print()
    print(conclusion(stats))

    if args.csv:
        header = [
            "gen_index",
            "phase",
            "dup_ratio",
            "unique_reported",
            "total_reported",
            "dup_skips",
            "exact",
            "near",
            "added",
            "kept_rate",
        ]
        lines = [",".join(header)]
        for row in stats["generation_rows"]:
            denom = row["dup_skips"] + row["added"]
            kept_rate = (row["added"] / denom) if denom > 0 else 0.0
            values = [
                str(row["gen_index"]),
                "" if row["phase"] is None else str(row["phase"]),
                f"{row['dup_ratio']:.2f}",
                str(row["unique_reported"]),
                str(row["total_reported"]),
                str(row["dup_skips"]),
                str(row["exact"]),
                str(row["near"]),
                str(row["added"]),
                f"{kept_rate:.4f}",
            ]
            lines.append(",".join(values))
        args.csv.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
