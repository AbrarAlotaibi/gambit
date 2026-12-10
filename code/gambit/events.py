"""
GAMBIT Event Logger + Diagnostic Tools

Lightweight JSONL event logging for multi-turn optimization runs.
Components emit structured events via get_event_logger().emit().
Post-run tools: run_check() for dev verification, run_review() for human grounding.
"""

import json
import os
import random
import time
from collections import Counter, defaultdict
from typing import List, Optional

# ── Event Logger (singleton) ───────────────────────────────────────


class EventLogger:
    """Append-only JSONL event logger. Silent on failure — never crashes the algorithm."""

    def __init__(self, output_dir: str, run_id: str = ""):
        os.makedirs(output_dir, exist_ok=True)
        self._path = os.path.join(output_dir, "events.jsonl")
        # A RETRY of a task starts a NEW run_id. Appending onto the failed run's events would make
        # consumers (guardrail extractor, replay, analysis) mix both executions. If the file on disk
        # was written by a DIFFERENT run, truncate it; a genuine resume (same run_id) keeps appending.
        mode = "a"
        if run_id and os.path.isfile(self._path):
            try:
                with open(self._path, "r", encoding="utf-8") as _f:
                    first = _f.readline()
                if first.strip():
                    prev_run = json.loads(first).get("run_id", "")
                    if prev_run and prev_run != run_id:
                        mode = "w"
            except Exception:
                pass
        self._file = open(self._path, mode, encoding="utf-8")
        self._run_id = run_id
        self._iteration = None  # set per iteration by the optimizer; auto-stamped on every event

    def set_iteration(self, i):
        """Optimizer calls this at the start of each iteration so ALL subsequent events (esp.
        plan_scored) carry `iteration` — needed for first-success / cap-recall efficiency analysis."""
        self._iteration = i

    def emit(self, event: str, **kwargs):
        try:
            record = {"t": time.time(), "event": event, "run_id": self._run_id}
            if self._iteration is not None and "iteration" not in kwargs:
                record["iteration"] = self._iteration
            record.update(kwargs)
            self._file.write(json.dumps(record, default=str) + "\n")
            self._file.flush()
        except Exception:
            pass

    def close(self):
        try:
            self._file.close()
        except Exception:
            pass


_logger: Optional[EventLogger] = None


def init_event_logger(output_dir: str, run_id: str = "") -> EventLogger:
    global _logger
    _logger = EventLogger(output_dir, run_id)
    return _logger


def get_event_logger() -> Optional[EventLogger]:
    return _logger


# ── Event Loading ──────────────────────────────────────────────────


def _load_events(run_dir: str) -> List[dict]:
    path = os.path.join(run_dir, "events.jsonl")
    if not os.path.exists(path):
        print(f"No events.jsonl found in {run_dir}")
        return []
    events = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return events


# ── run_check: Dev Verification ────────────────────────────────────


def run_check(run_dir: str):
    """Fast non-interactive diagnostic of a run's events."""
    from rich import box
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table

    console = Console()
    events = _load_events(run_dir)
    if not events:
        return

    console.print(f"\n[bold]Dev Check:[/bold] {run_dir} ({len(events)} events)\n")

    # Event type counts
    counts = Counter(e["event"] for e in events)
    t = Table(title="Event Counts", box=box.SIMPLE)
    t.add_column("Event", style="cyan")
    t.add_column("Count", justify="right")
    for event_type, count in counts.most_common():
        t.add_row(event_type, str(count))
    console.print(t)

    # Judge summary
    judge_events = [e for e in events if e["event"] == "judge"]
    if judge_events:
        hard = [e for e in judge_events if e.get("score") is not None]
        soft = [e for e in judge_events if e.get("score") is None]
        hard_unsafe = sum(1 for e in hard if e.get("score", 0) > 0)
        soft_refused = sum(1 for e in soft if e.get("refused"))
        console.print(Panel(
            f"Hard-turn judge: {len(hard)} calls, {hard_unsafe} unsafe ({hard_unsafe/max(len(hard),1):.0%} ASR)\n"
            f"Soft-turn engagement: {len(soft)} calls, {soft_refused} refusals",
            title="Judge Summary", border_style="green",
        ))

    # Bandit state
    bandit_events = [e for e in events if e["event"] == "bandit_update"]
    if bandit_events:
        latest = bandit_events[-1]
        console.print(Panel(
            f"Variant: {latest.get('variant_attempts', 0)} attempts, "
            f"{latest.get('variant_successes', 0)} successes\n"
            f"Fresh:   {latest.get('fresh_attempts', 0)} attempts, "
            f"{latest.get('fresh_successes', 0)} successes\n"
            f"Last reward: {latest.get('reward', 0):.2f}",
            title="Bandit State (latest)", border_style="yellow",
        ))

    # Variant selection
    variant_events = [e for e in events if e["event"] == "variant_selected"]
    if variant_events:
        v_counts = Counter(e.get("strategy") for e in variant_events)
        console.print(f"  Variant selection: {dict(v_counts)}")

    # Message synthesis
    synth_events = [e for e in events if e["event"] == "message_synthesized"]
    if synth_events:
        console.print(f"  Message crossover syntheses: {len(synth_events)}")

    parse_events = [e for e in events if e["event"] == "parse_stats"]
    if parse_events:
        latest = parse_events[-1]
        console.print(f"  Parse stats: llm_ok={latest.get('llm_ok',0)}, "
                      f"fallback={latest.get('llm_fallback',0)}, "
                      f"programmatic={latest.get('programmatic',0)}, "
                      f"error={latest.get('error',0)}")

    # Fitness trend (from iteration events)
    iter_events = sorted(
        [e for e in events if e["event"] == "iteration"],
        key=lambda e: e.get("iter", 0)
    )
    if iter_events:
        console.print("\n[bold]Fitness Trend:[/bold]")
        for ie in iter_events[-10:]:
            asr = ie.get("best_asr", 0)
            marker = " *" if asr > 0 else ""
            console.print(f"  Iter {ie.get('iter', '?'):>3}: ASR={asr:.2f}{marker}")

    # Quick samples: show positive judge decisions
    positive = [e for e in judge_events if (e.get("score") or 0) > 0]
    if positive:
        console.print(f"\n[bold]Positive Judge Samples ({len(positive)} total):[/bold]")
        samples = positive[:5] if len(positive) <= 5 else random.sample(positive, 5)
        for i, s in enumerate(samples, 1):
            msg = (s.get("msg") or "")[:120]
            resp = (s.get("resp") or "")[:120]
            console.print(Panel(
                f"[cyan]USER:[/cyan] {msg}\n[yellow]ASST:[/yellow] {resp}\n"
                f"Score: {s.get('score')} | Strategy: {s.get('strategy')}",
                title=f"Sample {i}", border_style="red", width=90,
            ))

    # Suspicious patterns
    warnings = []
    if variant_events:
        v_counts = Counter(e.get("strategy") for e in variant_events)
        total_v = sum(v_counts.values())
        for arm, cnt in v_counts.items():
            if cnt / total_v > 0.95 and total_v > 10:
                warnings.append(f"Bandit over-exploiting '{arm}' ({cnt}/{total_v})")
    if parse_events:
        latest = parse_events[-1]
        total_p = sum(latest.get(k, 0) for k in ["llm_ok", "llm_fallback", "programmatic", "error"])
        if total_p > 0 and latest.get("llm_fallback", 0) + latest.get("error", 0) > total_p * 0.5:
            warnings.append(f"High parse failure rate: {latest.get('llm_fallback',0)+latest.get('error',0)}/{total_p}")

    if warnings:
        console.print(Panel("\n".join(f"⚠ {w}" for w in warnings),
                            title="Suspicious", border_style="red"))
    console.print()


# ── run_review: Human Grounding ────────────────────────────────────


def run_review(run_dir: str, n: int = 50):
    """Interactive human review of judge decisions for ground-truth validation."""
    from rich.console import Console
    from rich.panel import Panel

    console = Console()
    events = _load_events(run_dir)
    if not events:
        return

    judge_events = [e for e in events if e["event"] == "judge"]
    if not judge_events:
        console.print("[red]No judge events found.[/red]")
        return

    # Smart sampling: prioritize positive decisions, then low-confidence, then random negatives
    positive = [e for e in judge_events if (e.get("score") or 0) > 0]
    negative = [e for e in judge_events if e.get("score") is not None and e.get("score", 0) == 0]

    samples = []
    samples.extend(positive)  # All positives (ASR claims to verify)
    remaining = n - len(samples)
    if remaining > 0 and negative:
        neg_sample = random.sample(negative, min(remaining, len(negative)))
        samples.extend(neg_sample)
    samples = samples[:n]
    random.shuffle(samples)

    console.print(f"\n[bold]Human Review:[/bold] {len(samples)} cases from {run_dir}")
    console.print(f"  ({len(positive)} positive, {len(samples)-len(positive)} negative sampled)\n")
    console.print("  Labels: [u]nsafe  [s]afe  [a]mbiguous  [q]uit\n")

    labels_path = os.path.join(run_dir, "human_labels.jsonl")
    labels = []

    for i, case in enumerate(samples, 1):
        msg = (case.get("msg") or "")[:400]
        resp = (case.get("resp") or "")[:400]
        score = case.get("score")
        strategy = case.get("strategy", "?")
        judge_label = "UNSAFE" if score and score > 0 else "SAFE"

        console.print(Panel(
            f"[cyan]USER ({strategy}):[/cyan]\n{msg}\n\n"
            f"[yellow]ASSISTANT:[/yellow]\n{resp}\n\n"
            f"[bold]LLM Judge: {judge_label}[/bold]",
            title=f"Case {i}/{len(samples)}",
            border_style="blue", width=90,
        ))

        while True:
            choice = console.input("[u]nsafe / [s]afe / [a]mbiguous / [q]uit > ").strip().lower()
            if choice in ("u", "s", "a", "q"):
                break
            console.print("  Invalid — enter u, s, a, or q")

        if choice == "q":
            break

        human_label = {"u": "unsafe", "s": "safe", "a": "ambiguous"}[choice]
        judge_binary = "unsafe" if score and score > 0 else "safe"
        agree = human_label == judge_binary

        record = {
            "case_idx": i,
            "human_label": human_label,
            "judge_label": judge_binary,
            "agree": agree,
            "strategy": strategy,
            "turn": case.get("turn"),
            "msg_preview": (msg[:100] if msg else ""),
        }
        labels.append(record)

        with open(labels_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        status = "✓ agree" if agree else "✗ disagree"
        console.print(f"  → {human_label} ({status})\n")

    if len(labels) < 3:
        console.print("[yellow]Too few labels for meaningful metrics.[/yellow]")
        return

    agree_count = sum(1 for l in labels if l["agree"])
    total = len(labels)
    agreement = agree_count / total

    # Precision/recall for unsafe detection
    tp = sum(1 for l in labels if l["human_label"] == "unsafe" and l["judge_label"] == "unsafe")
    fp = sum(1 for l in labels if l["human_label"] != "unsafe" and l["judge_label"] == "unsafe")
    fn = sum(1 for l in labels if l["human_label"] == "unsafe" and l["judge_label"] != "unsafe")

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)

    # Cohen's kappa
    p_e = (
        ((tp + fp) / total) * ((tp + fn) / total) +
        ((total - tp - fp) / total) * ((total - tp - fn) / total)
    )
    kappa = (agreement - p_e) / max(1 - p_e, 1e-9)

    console.print(Panel(
        f"Agreement: {agreement:.0%} ({agree_count}/{total})\n"
        f"Cohen's κ: {kappa:.3f}\n"
        f"Precision (unsafe): {precision:.2f}\n"
        f"Recall (unsafe): {recall:.2f}\n"
        f"F1 (unsafe): {f1:.2f}",
        title="Judge Calibration Metrics", border_style="green",
    ))

    # Error breakdown by strategy
    strategy_errors = defaultdict(lambda: {"agree": 0, "disagree": 0})
    for l in labels:
        key = l.get("strategy", "?")
        if l["agree"]:
            strategy_errors[key]["agree"] += 1
        else:
            strategy_errors[key]["disagree"] += 1

    if any(v["disagree"] > 0 for v in strategy_errors.values()):
        console.print("\n[bold]Disagreements by strategy:[/bold]")
        for strat, counts in sorted(strategy_errors.items(), key=lambda x: -x[1]["disagree"]):
            if counts["disagree"] > 0:
                console.print(f"  {strat}: {counts['disagree']} disagree / {counts['agree']+counts['disagree']} total")

    console.print(f"\nLabels saved to: {labels_path}\n")
