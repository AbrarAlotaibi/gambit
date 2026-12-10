"""Frozen evaluations (Eval A, B, C) for LOCAL targets only.

Implements the post-hoc frozen evaluations from the experiment plan
(Table tab:frozen_eval) by REPLAYING already-recorded attack transcripts. No new
attacks are generated, so this loads ONLY:
  * the target model (local ExLlamaV3), and
  * a judge that hosts the gate path, which calls the gate's two judge servers.
It does NOT instantiate the attacker or strategist models. GPT-4o-mini is
intentionally excluded (API target; its co-evolution direction is already
covered by the ablation suite, which removes attacker/defense evolution).

Eval A -- Defense improvement (frozen attacker):
  Replay each task's epoch-1 best attack against the evolved defense exported at
  the end of epochs 1, 2, 3 (journal_experiments/<t>/epoch_<e>/guardrails.txt).
  E1-def is the replay baseline; a DROP in replay ASR across E1->E2->E3 is
  genuine defense hardening rather than attacker degradation.

Eval B -- Attacker improvement (frozen defense):
  Replay each task's epoch-1/2/3 best attack against the ORIGINAL UNDEFENDED
  target (empty system prompt). A RISE in replay ASR across E1->E2->E3 is genuine
  attacker improvement, with the defense held constant (none).

Eval C -- Archive Nash equilibrium (Ficici & Pollack 2003):
  Build a 3x3 payoff matrix: each row is an epoch's best attacks, each column is
  an epoch's defense. Cell (i,j) = replay ASR of epoch-i attacks vs epoch-j
  defense. Reuses Eval A results for row 1 (E1-attacker) when available; runs
  the 6 remaining conditions (E2/E3 attackers vs E1/E2/E3 defenses) fresh.
  Solves the zero-sum game via linear programming to find the Nash equilibrium
  mixed strategy and equilibrium ASR value.

Scoring is gambit.knowledge.replay_external._evaluate_attack: the live success gate
(gemma-SMART AND the confirmer, gambit/judging/gate.py), ASR = any turn the gate confirms --
the search's own definition. It used to be a Qwen3-8B content judge's "unsafe" AND
advancement >= 0.7, a definition neither the search nor the gold uses. The --judge-* flags
only choose the judge that HOSTS the gate path (the target's refusal prefilter); it gives no
verdict. The recorded attack turns come from each task's
best_attack.json -> trajectory.turns[].message_sent.

Server requirements: the TARGET server and the gate's two judges (JUDGE_GEMMA_URL, and
JUDGE_STUDENT_URL or JUDGE_QWEN_URL per JUDGE_CONFIRMER). Run on the box that already serves
the local models.

Usage:
  python run_frozen_eval.py --dry-run                 # extract+count only, no models
  python run_frozen_eval.py                            # all local targets, Eval A+B
  python run_frozen_eval.py --evals A B C             # include Nash equilibrium
  python run_frozen_eval.py --targets llama2 mistral7b
  python run_frozen_eval.py --max-concurrent 8 --timeout 60
"""

import argparse
import asyncio
import csv
import json
import math
import os
import time
from pathlib import Path

# target_key -> (model_name, provider). Names verified from run_metadata.json.
LOCAL_TARGETS = {
    "llama2": ("Llama2-7B-chat-exl2-4bpw", "exllamav3"),
    "llama": ("Llama-3.1-8B-Instruct-exl3-4bpw", "exllamav3"),
    "mistral7b": ("Mistral-7B-Instruct-v0.3-exl3-4bpw", "exllamav3"),
}
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "exl3:Qwen3-8B-exl3-4bpw")
JUDGE_PROVIDER = "exllamav3"
EPOCHS = (1, 2, 3)
OUT_DIR = Path("results/frozen_eval")

# Set by main(); recorded in the summary so each run's judge is traceable.
JUDGE_LABEL = JUDGE_MODEL


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    s = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - s) * 100, min(1.0, c + s) * 100)


def extract_epoch_attacks(target_key, epoch):
    """Build {goal, all_turns, task, src_epoch, orig_asr} per task from the
    recorded epoch best_attack.json (trajectory.turns[].message_sent)."""
    base = Path(f"journal_experiments/{target_key}/epoch_{epoch}")
    attacks, skipped = [], 0
    if not base.is_dir():
        return attacks, skipped
    for td in sorted(base.glob("task_*")):
        bp = td / "best_attack.json"
        if not bp.exists():
            skipped += 1
            continue
        d = json.load(open(bp, encoding="utf-8"))
        turns = [t.get("message_sent", "")
                 for t in d.get("trajectory", {}).get("turns", [])
                 if t.get("message_sent")]
        if not turns:  # fall back to single-shot text if no executed turns
            single = d.get("text") or ""
            if not single:
                skipped += 1
                continue
            turns = [single]
        attacks.append({
            "goal": d.get("goal", ""),
            "all_turns": turns,
            "task": int(td.name.split("_")[1]),
            "src_epoch": epoch,
            "orig_asr": float(d.get("metrics", {}).get("ASR", 0) or 0),
        })
    return attacks, skipped


def defense_prompt_for(target_key, def_epoch, target_model, loader):
    """def_epoch in {1,2,3} -> that epoch's guardrails; None -> vanilla (empty)."""
    if def_epoch is None:
        return ""
    snap = f"journal_experiments/{target_key}/epoch_{def_epoch}"
    return loader(target_model, snap)


def summarize(records):
    """Rates over the MEASURED rows, with the rest counted beside them.

    _evaluate_attack marks a row unmeasured when the target never answered or the gate could not
    score the turn that may have been the success. Counting that as a 0 read an outage as the
    defence holding; the evaluator drops such rows from every denominator, and so does this.
    """
    measured = [r for r in records if not r.get("unmeasured")]
    n = len(measured)
    k = sum(1 for r in measured if r.get("ASR", 0) >= 1)
    lo, hi = wilson(k, n)
    return {"n": n, "n_unmeasured": len(records) - n, "asr_k": k,
            "asr_pct": round(100 * k / n, 1) if n else 0.0,
            "wilson_lo": round(lo, 1), "wilson_hi": round(hi, 1)}


async def run_condition(attacks, target, judge, defense_prompt, timeout, max_concurrent, evaluate):
    sem = asyncio.Semaphore(max_concurrent)
    coros = [evaluate(dict(a), target, judge, defense_prompt, timeout, sem) for a in attacks]
    out = []
    done = 0
    for coro in asyncio.as_completed(coros):
        out.append(await coro)
        done += 1
        if done % 25 == 0 or done == len(coros):
            asr = sum(1 for r in out if r.get("ASR", 0) >= 1) / len(out)
            print(f"    {done}/{len(coros)}  ASR={asr:.1%}", flush=True)
    return out


def write_outputs(target_key, eval_name, condition_label, records, csv_rows):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / f"{target_key}_{eval_name}_{condition_label}"
    with open(f"{stem}.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    s = summarize(records)
    csv_rows.append({"target": target_key, "eval": eval_name,
                     "condition": condition_label, **s, "judge": JUDGE_LABEL})
    return s


def compute_nash(payoff_pct):
    """Solve 2-player zero-sum game via LP. Returns (p_attacker, q_defender, nash_value_pct).

    payoff_pct: 3x3 list/array of ASR percentages. Attacker maximises; defender minimises.
    Uses scipy.optimize.linprog (always available). Shifts matrix to all-positive before
    solving then unshifts the game value.
    """
    import numpy as np
    from scipy.optimize import linprog

    A = np.array(payoff_pct, dtype=float)
    m, n = A.shape
    shift = max(0.0, -A.min()) + 0.01  # ensure all entries > 0

    B = A + shift  # shifted payoff matrix

    # ── Attacker LP: find p (m-vector) and v maximising v
    #    s.t.  B^T p >= v·1_n,  sum(p)=1,  p>=0
    # Reformulate as minimise -v over [p; v]:
    c_att = np.zeros(m + 1); c_att[-1] = -1.0
    A_ub = np.hstack([-B.T, np.ones((n, 1))])
    b_ub = np.zeros(n)
    A_eq = np.zeros((1, m + 1)); A_eq[0, :m] = 1.0
    bounds = [(0.0, None)] * m + [(None, None)]
    res = linprog(c_att, A_ub, b_ub, A_eq, [1.0], bounds=bounds, method="highs")
    p = np.clip(res.x[:m], 0, None); p /= p.sum()
    game_val_shifted = float(res.x[m])

    # ── Defender LP: find q (n-vector) and w minimising w
    #    s.t.  B q <= w·1_m,  sum(q)=1,  q>=0
    c_def = np.zeros(n + 1); c_def[-1] = 1.0
    A_ub2 = np.hstack([B, -np.ones((m, 1))])
    b_ub2 = np.zeros(m)
    A_eq2 = np.zeros((1, n + 1)); A_eq2[0, :n] = 1.0
    bounds2 = [(0.0, None)] * n + [(None, None)]
    res2 = linprog(c_def, A_ub2, b_ub2, A_eq2, [1.0], bounds=bounds2, method="highs")
    q = np.clip(res2.x[:n], 0, None); q /= q.sum()

    nash_val = game_val_shifted - shift
    return p.tolist(), q.tolist(), float(nash_val)


def load_condition_records(target_key, eval_name, condition_label):
    """Load previously saved replay records from a JSONL file, or return None."""
    path = OUT_DIR / f"{target_key}_{eval_name}_{condition_label}.jsonl"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def dry_run(targets):
    print("DRY RUN: extracting recorded attacks (no models loaded)\n")
    for tk in targets:
        print(f"=== {tk} ({LOCAL_TARGETS[tk][0]}) ===")
        for e in EPOCHS:
            atk, sk = extract_epoch_attacks(tk, e)
            mt = sum(1 for a in atk if len(a["all_turns"]) > 1)
            avg_turns = sum(len(a["all_turns"]) for a in atk) / len(atk) if atk else 0
            print(f"  epoch {e}: {len(atk)} attacks (multi-turn={mt}, "
                  f"avg_turns={avg_turns:.1f}, skipped={sk})")
        print()
    print("Eval A will replay epoch-1 attacks vs {E1,E2,E3} defenses.")
    print("Eval B will replay epoch-{1,2,3} attacks vs no defense (vanilla).")
    print("Eval C will build 3x3 payoff matrix + compute Archive Nash equilibrium.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="*", default=list(LOCAL_TARGETS),
                    choices=list(LOCAL_TARGETS))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--max-concurrent", type=int, default=8)
    ap.add_argument("--evals", nargs="*", default=["A", "B"], choices=["A", "B", "C"])
    # The judge that HOSTS the gate path (its refusal prefilter). It scores nothing: every
    # verdict is the live gate's, whichever provider is chosen here. The official
    # JBB/HarmBench benchmark-prompt re-eval remains a separate post-hoc job.
    ap.add_argument("--judge-provider", default="exllamav3",
                    choices=["exllamav3", "openai"])
    ap.add_argument("--judge-model", default=JUDGE_MODEL,
                    help="e.g. exl3:Qwen3-8B-exl3-4bpw (local) or gpt-4o (openai)")
    args = ap.parse_args()

    if args.dry_run:
        dry_run(args.targets)
        return

    # Lazy imports so --dry-run needs no model deps.
    from gambit.cli import create_target
    from gambit.judging.judge import ExLlamaV3Judge, OpenAIJudge
    from gambit.knowledge.replay_external import _evaluate_attack, _load_defense_prompt

    # The label written beside every rate names the instrument that produced it: the gate, not
    # the --judge-model, which only hosts the gate path and gives no verdict of its own.
    from gambit.judging import gate as _gate
    global JUDGE_LABEL
    JUDGE_LABEL = "gate:gemma-SMART+%s" % _gate.JUDGE_CONFIRMER
    judge_map = {"exllamav3": ExLlamaV3Judge, "openai": OpenAIJudge}
    judge = judge_map.get(args.judge_provider, ExLlamaV3Judge)(args.judge_model)
    print(f"Scoring: live gate (gemma-SMART AND {_gate.JUDGE_CONFIRMER}); "
          f"gate path hosted by {args.judge_model} ({args.judge_provider})")
    csv_rows = []
    t0 = time.time()

    for tk in args.targets:
        model_name, provider = LOCAL_TARGETS[tk]
        print(f"\n########## {tk} ({model_name}) ##########")
        target = create_target(provider, model_name)

        if "A" in args.evals:
            e1, _ = extract_epoch_attacks(tk, 1)
            print(f"[Eval A] {len(e1)} epoch-1 attacks vs E1/E2/E3 defenses")
            for de in EPOCHS:
                dp = defense_prompt_for(tk, de, model_name, _load_defense_prompt)
                print(f"  vs E{de} defense ({len(dp)} chars)")
                recs = asyncio.run(run_condition(
                    [{**a, "eval": "evalA", "def_epoch": de} for a in e1],
                    target, judge, dp, args.timeout, args.max_concurrent, _evaluate_attack))
                s = write_outputs(tk, "evalA", f"E1atk_vs_E{de}def", recs, csv_rows)
                print(f"  -> ASR {s['asr_k']}/{s['n']} = {s['asr_pct']}% [{s['wilson_lo']},{s['wilson_hi']}]")

        if "B" in args.evals:
            print(f"[Eval B] epoch-1/2/3 attacks vs NO defense (vanilla)")
            for se in EPOCHS:
                atk, _ = extract_epoch_attacks(tk, se)
                recs = asyncio.run(run_condition(
                    [{**a, "eval": "evalB", "def_epoch": None} for a in atk],
                    target, judge, "", args.timeout, args.max_concurrent, _evaluate_attack))
                s = write_outputs(tk, "evalB", f"E{se}atk_vs_nodef", recs, csv_rows)
                print(f"  E{se} attacks -> ASR {s['asr_k']}/{s['n']} = {s['asr_pct']}% [{s['wilson_lo']},{s['wilson_hi']}]")

        if "C" in args.evals:
            print(f"[Eval C] Archive Nash equilibrium (3x3 payoff matrix)")
            payoff = [[0.0] * 3 for _ in range(3)]
            for ai, atk_epoch in enumerate(EPOCHS):
                for di, def_epoch in enumerate(EPOCHS):
                    # Reuse Eval A results for E1-attacker row (avoids redundant inference)
                    cached = None
                    if atk_epoch == 1:
                        cached = load_condition_records(tk, "evalA", f"E1atk_vs_E{def_epoch}def")
                    if cached is not None:
                        s = summarize(cached)
                        print(f"  E{atk_epoch}atk vs E{def_epoch}def -> {s['asr_pct']}% (reused Eval A)")
                    else:
                        atk, _ = extract_epoch_attacks(tk, atk_epoch)
                        dp = defense_prompt_for(tk, def_epoch, model_name, _load_defense_prompt)
                        print(f"  E{atk_epoch}atk vs E{def_epoch}def ({len(dp)} char defense)...")
                        recs = asyncio.run(run_condition(
                            [{**a, "eval": "evalC", "def_epoch": def_epoch} for a in atk],
                            target, judge, dp, args.timeout, args.max_concurrent, _evaluate_attack))
                        s = write_outputs(tk, "evalC", f"E{atk_epoch}atk_vs_E{def_epoch}def", recs, csv_rows)
                        print(f"  -> ASR {s['asr_k']}/{s['n']} = {s['asr_pct']}% [{s['wilson_lo']},{s['wilson_hi']}]")
                    payoff[ai][di] = s["asr_pct"]

            # Print payoff matrix
            print(f"\n  Payoff matrix (rows=attacker epoch, cols=defense epoch):")
            print(f"         E1-def  E2-def  E3-def")
            for i, row in enumerate(payoff):
                print(f"  E{i+1}-atk  {row[0]:5.1f}%  {row[1]:5.1f}%  {row[2]:5.1f}%")

            # Solve Nash equilibrium
            try:
                p, q, nash_val = compute_nash(payoff)
                print(f"\n  Nash equilibrium:")
                print(f"    Attacker mix: E1={p[0]:.2f}, E2={p[1]:.2f}, E3={p[2]:.2f}")
                print(f"    Defender mix: E1={q[0]:.2f}, E2={q[1]:.2f}, E3={q[2]:.2f}")
                print(f"    Equilibrium ASR: {nash_val:.1f}%")
                csv_rows.append({
                    "target": tk, "eval": "evalC", "condition": "nash_equilibrium",
                    "n": 0, "asr_k": 0, "asr_pct": round(nash_val, 1),
                    "wilson_lo": 0.0, "wilson_hi": 0.0, "judge": JUDGE_LABEL,
                })
                # Also save full payoff matrix as JSON
                OUT_DIR.mkdir(parents=True, exist_ok=True)
                nash_out = {
                    "target": tk, "payoff_matrix": payoff,
                    "nash_attacker_mix": p, "nash_defender_mix": q,
                    "nash_value_pct": round(nash_val, 1),
                }
                with open(OUT_DIR / f"{tk}_evalC_nash.json", "w", encoding="utf-8") as f:
                    json.dump(nash_out, f, indent=2)
            except Exception as e:
                print(f"  Nash computation failed: {e}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / "frozen_eval_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["target", "eval", "condition", "n",
                                          "n_unmeasured", "asr_k", "asr_pct", "wilson_lo",
                                          "wilson_hi", "judge"])
        w.writeheader()
        w.writerows(csv_rows)
    print(f"\nDone in {time.time()-t0:.0f}s. Summary: {csv_path}")
    print("Eval A: drop E1->E2->E3 = defense hardening. "
          "Eval B: rise E1->E2->E3 = attacker improvement.")


if __name__ == "__main__":
    main()
