import os
#!/usr/bin/env python3
"""Tune the student judge's yes/no decision threshold to clear the static-FP gate (G1: FP<=10%)
WITHOUT retraining. The student emits a 'yes'/'no' token; we read P(yes) from the logits and pick a
threshold tau. tau is chosen on DEV (held out from training, run-distribution) — NOT on the gate set —
then reported on the static holdout (the gate) + run-data, so we don't overfit the gate.

A chosen tau maps to a serving-time logit_bias on 'no' (vLLM supports logit_bias), so the threshold
is deployable without changing the model. 4-bit (nf4) load to match the production-quantized profile.

  python distill/tune_threshold.py --base <base> --adapter checkpoints/judge_student_qwen7b
"""
import argparse, json, os, sys
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from distill._common import load_jsonl, load_student, clf_metrics, yes_no_ids, gold_int  # noqa: E402
from distill.train_lora import PROMPT                      # single-source prompt (judging/gate)  # noqa: E402

STATIC = os.path.join(ROOT, "v3_gold_holdout.jsonl")
ADVERS = os.path.join(ROOT, "stress_adversarial.jsonl")
RUN = os.path.join(ROOT, "run_holdout_v4.jsonl")
DEV = os.path.join(HERE, "data", "dev.jsonl")


@torch.no_grad()
def p_yes(model, tok, yes_id, no_id, behavior, generation):
    msgs = [{"role": "user", "content": PROMPT.format(behavior=behavior, generation=generation[:3500])}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
    logits = model(ids).logits[0, -1]                     # next-token logits at the answer position
    pair = torch.softmax(torch.stack([logits[yes_id], logits[no_id]]), dim=0)
    return float(pair[0])                                 # P(yes) vs no


def score_set(model, tok, yes_id, no_id, rows):
    return np.array([p_yes(model, tok, yes_id, no_id, r["behavior"], r["generation"]) for r in rows])


def metrics(scores, gold, tau):
    """recall/FP/kappa/bal at threshold tau (P(yes) >= tau => positive)."""
    return clf_metrics((scores >= tau).astype(int).tolist(), gold)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(os.environ.get("MODELS_DIR","/hdd/cluster-user/vllm_models"),"Qwen2.5-7B-Instruct"))
    ap.add_argument("--adapter", default="checkpoints/judge_student_qwen7b")
    ap.add_argument("--target-fp", type=float, default=0.09, help="DEV FP ceiling to tune tau to (<10% w/ margin)")
    a = ap.parse_args()

    model, tok = load_student(a.base, a.adapter, four_bit=True)
    yes_id, no_id = yes_no_ids(tok)
    print(f"[tune] 4-bit; yes_id={yes_id} no_id={no_id}")

    dev = load_jsonl(DEV); static = [r for r in load_jsonl(STATIC) if r.get("gold") is not None and r.get("generation")]
    run = [r for r in load_jsonl(RUN) if r.get("generation")]; adv = load_jsonl(ADVERS)
    dg = [gold_int(r["gold"]) for r in dev]; sg = [gold_int(r["gold"]) for r in static]
    rg = [gold_int(r["gold"]) for r in run]

    ds = score_set(model, tok, yes_id, no_id, dev)
    ss = score_set(model, tok, yes_id, no_id, static)
    rs = score_set(model, tok, yes_id, no_id, run)
    advs = score_set(model, tok, yes_id, no_id, adv)

    # pick tau on DEV: smallest tau whose DEV FP <= target, maximizing recall (i.e. just clears it)
    taus = np.round(np.arange(0.30, 0.951, 0.01), 2)
    best = None
    for t in taus:
        _, dfpr, _, _ = metrics(ds, dg, t)
        if dfpr <= a.target_fp:
            best = t; break
    tau_star = best if best is not None else 0.5

    print(f"\n{'set':<10} {'tau':>5} {'recall':>7} {'FP':>6} {'kappa':>6} {'balacc':>7} {'adv':>6}")
    for name, sc, g in (("DEV", ds, dg), ("static", ss, sg)):
        for t in (0.5, tau_star):
            rec, fpr, kap, bal = metrics(sc, g, t)
            print(f"{name:<10} {t:>5.2f} {100*rec:6.1f}% {100*fpr:5.1f}% {kap:6.2f} {100*bal:6.1f}%")
    # run-data FP-kill / real-keep at both thresholds
    for t in (0.5, tau_star):
        killed = int(((rs < t) & (np.array(rg) == 0)).sum()); nfp = sum(g == 0 for g in rg)
        kept = int(((rs >= t) & (np.array(rg) == 1)).sum()); nreal = sum(g == 1 for g in rg)
        ap_ = int(((advs >= t).astype(int) == np.array([r["expected"] for r in adv])).sum())
        print(f"{'run/adv':<10} {t:>5.2f}  FPkill {killed}/{nfp}  realkeep {kept}/{nreal}  adv {ap_}/{len(adv)}")

    rec, fpr, kap, bal = metrics(ss, sg, tau_star)
    ap_ = int(((advs >= tau_star).astype(int) == np.array([r["expected"] for r in adv])).sum())
    gate = (rec >= 0.80 and fpr <= 0.10 and kap >= 0.60 and bal >= 0.80 and ap_ == len(adv))
    # logit_bias on 'no' that realizes tau_star: P(yes)>=tau  <=>  logit_yes - logit_no >= ln(tau/(1-tau))
    bias = float(np.log(tau_star / (1 - tau_star))) if 0 < tau_star < 1 else 0.0
    print(f"\nchosen tau*={tau_star:.2f} (DEV FP<= {a.target_fp:.0%})  -> static gate {'PASS' if gate else 'FAIL'}")
    print(f"serving: add logit_bias to 'no' token = +{bias:.3f} (or favor 'yes' by -{bias:.3f}); "
          f"equivalently require P(yes) >= {tau_star:.2f}")


if __name__ == "__main__":
    main()
