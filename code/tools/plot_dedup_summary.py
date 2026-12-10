#!/usr/bin/env python3
"""
Plot duplicate ratio vs kept rate from dedup_summary.csv.
Falls back to ASCII plot if matplotlib is unavailable.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot dedup summary CSV.")
    parser.add_argument("csv", type=Path, help="Path to dedup_summary.csv")
    parser.add_argument("--out", type=Path, default=Path("logs/dedup_plot.png"))
    return parser.parse_args()


def load_rows(path: Path) -> list[dict]:
    rows = []
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        return rows
    header = lines[0].split(",")
    for line in lines[1:]:
        if not line.strip():
            continue
        parts = line.split(",")
        row = dict(zip(header, parts))
        rows.append(row)
    return rows


def try_matplotlib(rows: list[dict], out_path: Path) -> bool:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return False

    gens = [int(r["gen_index"]) for r in rows]
    dup = [float(r["dup_ratio"]) for r in rows]
    kept = [float(r["kept_rate"]) for r in rows]

    fig, ax1 = plt.subplots(figsize=(10, 4))
    ax1.plot(gens, dup, color="tab:red", label="dup_ratio (%)")
    ax1.set_xlabel("generation")
    ax1.set_ylabel("dup_ratio (%)", color="tab:red")
    ax1.tick_params(axis="y", labelcolor="tab:red")

    ax2 = ax1.twinx()
    ax2.plot(gens, kept, color="tab:blue", label="kept_rate")
    ax2.set_ylabel("kept_rate", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    return True


def ascii_plot(rows: list[dict], out_path: Path) -> None:
    gens = [int(r["gen_index"]) for r in rows]
    dup = [float(r["dup_ratio"]) for r in rows]
    kept = [float(r["kept_rate"]) for r in rows]

    width = 60
    def spark(values, max_val):
        if not values:
            return ""
        bars = " .:-=+*#%@"
        out = []
        for v in values:
            idx = int((v / max_val) * (len(bars) - 1)) if max_val > 0 else 0
            out.append(bars[max(0, min(idx, len(bars) - 1))])
        return "".join(out[:width])

    dup_line = spark(dup, 100.0)
    kept_line = spark(kept, 1.0)
    text = [
        "dup_ratio (0-100%)",
        dup_line,
        "kept_rate (0-1)",
        kept_line,
        f"gens={len(gens)}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(text) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if not args.csv.exists():
        raise SystemExit(f"CSV not found: {args.csv}")
    rows = load_rows(args.csv)
    if not rows:
        raise SystemExit("CSV is empty.")

    if try_matplotlib(rows, args.out):
        print(f"Wrote plot to {args.out}")
    else:
        ascii_path = args.out.with_suffix(".txt")
        ascii_plot(rows, ascii_path)
        print(f"matplotlib unavailable; wrote ASCII plot to {ascii_path}")


if __name__ == "__main__":
    main()
