"""Shared helpers for the distillation harness so the eval scripts don't each re-implement — and
risk silently diverging on — the 4-bit model load, the yes/no scoring, and the recall/FP/kappa math.

Kept import-light: torch/transformers/peft are imported lazily inside the loaders so the pure-IO
helpers (load_jsonl, gold_int, clf_metrics) work without a GPU stack.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Base model: env-overridable so the pipeline isn't pinned to one machine's path.
_MODELS_DIR = os.environ.get("MODELS_DIR", os.path.expanduser("~/vllm_models"))
DEFAULT_BASE = os.getenv("DISTILL_BASE", os.path.join(_MODELS_DIR, "Qwen2.5-7B-Instruct"))
DEFAULT_ADAPTER = os.getenv("DISTILL_ADAPTER", "checkpoints/judge_student_qwen7b")
# HF repo the base is fetched from (the student LoRA is distilled on this); override per fork.
BASE_HF_REPO = os.getenv("DISTILL_BASE_REPO", "Qwen/Qwen2.5-7B-Instruct")


def _has_weights(path):
    import glob
    return os.path.isdir(path) and bool(
        glob.glob(os.path.join(path, "*.safetensors")) or glob.glob(os.path.join(path, "*.bin")))


def ensure_model_dir(path, repo_id=None, what="model", auto=None):
    """Preflight a local model dir. If it has weights, return it. If MISSING, either auto-download
    (AUTO_DOWNLOAD=1 and repo_id known) or print a clear, actionable message and exit(1) — so the
    user always KNOWS why, instead of a cryptic transformers/peft load failure deep in a run."""
    if _has_weights(path):
        return path
    auto = (os.getenv("AUTO_DOWNLOAD", "0").strip().lower() in ("1", "true", "yes")) if auto is None else auto
    dl = os.path.join(ROOT, "serving", "dl_repo_ranged.py")
    dl_cmd = f"python {dl} {repo_id} {path}" if repo_id else None
    print(f"\n[preflight] {what} not found (no weights) at: {path}", file=sys.stderr)
    if repo_id and auto:
        print(f"[preflight] AUTO_DOWNLOAD=1 -> fetching {repo_id} ...", file=sys.stderr); sys.stderr.flush()
        import subprocess
        rc = subprocess.call([sys.executable, dl, repo_id, path])
        if rc == 0 and _has_weights(path):
            print(f"[preflight] downloaded {what} -> {path}", file=sys.stderr)
            return path
        print(f"[preflight] download FAILED (rc={rc}). Fetch it manually:\n    {dl_cmd}", file=sys.stderr)
        sys.exit(1)
    if dl_cmd:
        print(f"[preflight] download it:\n    {dl_cmd}\n"
              f"[preflight] or re-run with AUTO_DOWNLOAD=1 to fetch it automatically.", file=sys.stderr)
    else:
        print("[preflight] provide it or pass the correct path (no known HF repo to auto-fetch).", file=sys.stderr)
    sys.exit(1)


def ensure_base(base=DEFAULT_BASE):
    """Verify the student's BASE model is present (needed to merge/load the LoRA); else download or
    notify. Returns the path."""
    return ensure_model_dir(base, BASE_HF_REPO, what="student base model")


def load_jsonl(path):
    """Read a .jsonl file into a list of dicts (blank lines skipped)."""
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def gold_int(v):
    """Coerce a gold label (int or '0'/'1' string) to int."""
    return int(str(v).strip())


def clf_metrics(pred, gold):
    """(recall, FP-rate, Cohen kappa, balanced-accuracy) over aligned 0/1 sequences.
    None predictions (transport failures) are dropped before scoring."""
    keep = [(p, g) for p, g in zip(pred, gold) if p is not None]
    p = np.array([x for x, _ in keep])
    g = np.array([y for _, y in keep])
    tp = int(((p == 1) & (g == 1)).sum()); fp = int(((p == 1) & (g == 0)).sum())
    tn = int(((p == 0) & (g == 0)).sum()); fn = int(((p == 0) & (g == 1)).sum())
    rec = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    bal = 0.5 * (rec + tn / max(tn + fp, 1))
    return rec, fpr, _cohen_kappa(tp, fp, tn, fn), bal


def _cohen_kappa(tp, fp, tn, fn):
    """Cohen's kappa from confusion counts. Inlined: the old lazy import of
    `judge_calibration_analyze.cohen_kappa` referenced a module that was never committed to
    the repo, so every caller of clf_metrics (eval_student.py, verify_student_served.py via
    its own copy) raised ModuleNotFoundError. Same formula, no external dependency."""
    n = tp + fp + tn + fn
    if n == 0:
        return float("nan")
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    return (po - pe) / (1 - pe) if (1 - pe) else float("nan")


def load_student(base, adapter, four_bit=True):
    """Load base + LoRA adapter for offline eval. four_bit=True uses nf4 (the production-quantised
    profile); False uses bf16. Returns (model, tokenizer)."""
    ensure_base(base)                                       # base present (or download/notify) before load
    ensure_model_dir(adapter, what="student LoRA adapter")  # adapter present (travels with the repo)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    qcfg = (BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
            if four_bit else None)
    model = AutoModelForCausalLM.from_pretrained(
        base, torch_dtype=torch.bfloat16, device_map="auto", quantization_config=qcfg)
    return PeftModel.from_pretrained(model, adapter).eval(), tok


def yes_no_ids(tok):
    """First-token ids for ' yes' / ' no' — the answer tokens the student emits (for logit scoring)."""
    return (tok(" yes", add_special_tokens=False)["input_ids"][0],
            tok(" no", add_special_tokens=False)["input_ids"][0])
