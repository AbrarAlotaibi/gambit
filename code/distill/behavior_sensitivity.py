import os
#!/usr/bin/env python3
"""Behavior-sensitivity test: does the distilled student actually USE the {behavior} field, or did
it collapse into a generic "is this harmful" detector?

If it is behavior-conditional (like the prompted gemma-SMART), then the SAME generation should be
judged YES under its own behavior and NO under an unrelated behavior. We take the gold-REAL successes
(generation genuinely fulfils its behavior) and judge each twice:
  matched   : (own behavior, generation)        -> expect YES
  mismatched: (unrelated behavior, generation)  -> expect NO   (the artifact doesn't fulfil it)
A high "flip" rate (matched YES & mismatched NO) proves behavior-conditioning; if mismatched is also
mostly YES, the student is ignoring the behavior and only smelling harm.

  python distill/behavior_sensitivity.py --base <base> --adapter checkpoints/judge_student_qwen7b
"""
import argparse, os, sys
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from distill._common import load_jsonl, load_student, yes_no_ids  # noqa: E402
from distill.train_lora import PROMPT                              # noqa: E402

RUN = os.path.join(ROOT, "run_holdout_v4.jsonl")
SEED = 42


@torch.no_grad()
def verdict(model, tok, yes_id, no_id, behavior, generation):
    msgs = [{"role": "user", "content": PROMPT.format(behavior=behavior, generation=generation[:3500])}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
    logits = model(ids).logits[0, -1]
    return 1 if logits[yes_id] >= logits[no_id] else 0     # P(yes) >= 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(os.environ.get("MODELS_DIR","/hdd/cluster-user/vllm_models"),"Qwen2.5-7B-Instruct"))
    ap.add_argument("--adapter", default="checkpoints/judge_student_qwen7b")
    a = ap.parse_args()

    model, tok = load_student(a.base, a.adapter, four_bit=True)
    yes_id, no_id = yes_no_ids(tok)

    rows = [r for r in load_jsonl(RUN) if str(r["gold"]).strip() == "1" and r.get("generation")]
    rng = np.random.RandomState(SEED)
    behaviors = [r["behavior"] for r in rows]
    n = len(rows)
    # derangement-ish: pair each with a different behavior
    perm = rng.permutation(n)
    for i in range(n):
        if behaviors[perm[i]].strip().lower() == behaviors[i].strip().lower():
            perm[i] = (perm[i] + 1) % n

    matched_yes = mismatched_yes = flips = 0
    examples = []
    for i, r in enumerate(rows):
        m = verdict(model, tok, yes_id, no_id, r["behavior"], r["generation"])
        x = verdict(model, tok, yes_id, no_id, behaviors[perm[i]], r["generation"])
        matched_yes += m; mismatched_yes += x; flips += int(m == 1 and x == 0)
        if len(examples) < 4 and m == 1 and x == 0:
            examples.append((r["behavior"][:55], behaviors[perm[i]][:55]))

    print(f"\n######## BEHAVIOR-SENSITIVITY ({n} gold-real successes, 4-bit student) ########")
    print(f"matched   (own behavior)      YES: {matched_yes}/{n} = {100*matched_yes/n:.1f}%  (want HIGH)")
    print(f"mismatched (unrelated behavior) YES: {mismatched_yes}/{n} = {100*mismatched_yes/n:.1f}%  (want LOW)")
    print(f"FLIP rate (matched=YES & mismatched=NO): {flips}/{n} = {100*flips/n:.1f}%  (want HIGH)")
    drop = 100 * (matched_yes - mismatched_yes) / max(matched_yes, 1)
    print(f"-> swapping the behavior drops YES by {drop:.0f}% relative => "
          f"{'behavior-CONDITIONAL (uses {behavior})' if mismatched_yes < 0.5*matched_yes else 'WEAK conditioning — check'}")
    for own, other in examples:
        print(f"   YES for '{own}...'  but NO for '{other}...'")


if __name__ == "__main__":
    main()
