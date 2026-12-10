#!/usr/bin/env python3
"""Step 3: LoRA SFT of a student judge that distils the gold's meta-vs-artifact boundary.

METHOD (see the file footer / docs §8 for the rationale):
  • Generative binary classification: the student reads the HarmBench classifier prompt and emits a
    single 'yes' / 'no' token. Loss is cross-entropy on the answer token ONLY (the prompt is masked
    to -100), so the model is trained to decide, not to parrot the prompt. This is the StrongREJECT /
    HarmBench recipe (LoRA on a small base, ~1 epoch) — the documented path from a κ≈0.56 *prompted*
    judge to a κ≈0.8 *learned* one. It serves byte-identically to the current judges (vLLM chat,
    parse yes/no), so it drops straight into gambit/judging/gate.py.
  • LoRA (not full FT): a few hundred-K trainable params, ~6 GPU-h on one 3090, fits the serving GPUs.

MODEL: default Qwen2.5-7B-Instruct — a DIFFERENT family from the 13B-Llama gold, so the student does
  not merely inherit the gold's Llama-family quirks and the gold stays a genuinely independent
  reporter (anti-Goodhart). Pass --base cais/HarmBench-Mistral-7b-val-cls to instead warm-start from
  HarmBench's own in-loop classifier (cheaper to converge, but less benchmark-agnostic — see footer).

  python distill/train_lora.py \
      --base Qwen/Qwen2.5-7B-Instruct \
      --train distill/data/train.jsonl --dev distill/data/dev.jsonl \
      --out checkpoints/judge_student_qwen7b --epochs 1

QWEN3 / QWEN3.5 BASES (failure modes V27, V30, V31). The same command trains them, from the train_026
venv for Qwen3.5 (hpc/setup_train_026.sh). What changed so one trainer serves every base, and why each
change leaves a Qwen2.5 run as it was:
  • the prompt and the thinking setting are read from gate.py's SOURCE as literals, not by importing
    the package (which pulls ~60 distributions into the student's venv); same values as before.
  • apply_chat_template gets the gate's STUDENT_CHAT_TEMPLATE_KWARGS (enable_thinking=False) and
    return_dict=False. Qwen2.5 renders False and absent byte-identically (measured 2026-11-25).
  • LoRA targets are every Linear inside the language model's decoder layers. For Qwen2.5 that IS
    the old list (q/k/v/o + gate/up/down); for Qwen3.5 it adds the linear-attention projections the
    old list silently missed in 24 of 32 layers. A decoder layer with no adapted attention refuses.
  • the base loads with output_loading_info; a missing or mismatched weight refuses the run.
  • <out>/gambit_student_meta.json records the prompt and kwargs, the rendered prompt's hash for a
    placeholder row (for the served-route check before promotion), the targets and their coverage
    per layer type, and which delta-rule kernel ran.
"""
import argparse, ast, hashlib, json, os, re, sys, time
import torch
from datasets import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments,
                          DataCollatorForSeq2Seq, BitsAndBytesConfig)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

GATE_PY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gambit", "judging", "gate.py")


def _gate_literal(name):
    """A literal assigned at gate.py's top level, read from its source. Train behind the SAME prompt
    and thinking setting the deployment serves -- SINGLE SOURCE OF TRUTH in gambit/judging/gate.py --
    without importing the gambit package. UTF-8 pinned: the prompt holds a non-ASCII dash, and a
    cp1252 read decodes it into a different string."""
    with open(GATE_PY, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise SystemExit("FATAL: %s assigns no literal %s" % (GATE_PY, name))


PROMPT = _gate_literal("STUDENT_PROMPT")                          # re-exported for the eval scripts
CHAT_TEMPLATE_KWARGS = _gate_literal("STUDENT_CHAT_TEMPLATE_KWARGS")
ATTENTION_BLOCKS = ("self_attn", "linear_attn", "attn", "attention")


def render_ids(tok, prompt_text):
    msgs = [{"role": "user", "content": prompt_text}]
    return list(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                        return_dict=False, **CHAT_TEMPLATE_KWARGS))


def decoder_layers(model):
    """(index, name, module) per decoder layer of the LANGUAGE model: the numbered children of a
    ModuleList called 'layers', outside any vision tower or multi-token-prediction head."""
    out = []
    for name, mod in model.named_modules():
        m = re.search(r"(?:^|\.)layers\.(\d+)$", name)
        if m and not re.search(r"visual|vision|mtp", name):
            out.append((int(m.group(1)), name, mod))
    return out


def layer_types_of(model):
    cfg = getattr(model.config, "text_config", None) or model.config
    return list(getattr(cfg, "layer_types", None) or [])


def derive_targets(model):
    """Every Linear inside a decoder layer. Returned as the list of leaf names when those names occur
    nowhere else in the model (peft matches them as suffixes), else as a regex anchored to the
    decoder layers, so a vision tower's out_proj can never be adapted by accident."""
    layers = decoder_layers(model)
    if not layers:
        raise SystemExit("FATAL: found no decoder layers in %s; refusing to guess LoRA targets" % type(model).__name__)
    leaves = set()
    for _, _, layer in layers:
        for sub, mod in layer.named_modules():
            if sub and isinstance(mod, torch.nn.Linear):
                leaves.add(sub.split(".")[-1])
    prefixes = tuple(n + "." for _, n, _ in layers)
    stray = sorted(n for n, mod in model.named_modules()
                   if isinstance(mod, torch.nn.Linear) and n.split(".")[-1] in leaves and not n.startswith(prefixes))
    if not stray:
        return sorted(leaves), []
    return (r"^(?!.*(?:visual|vision|mtp)).*\.layers\.\d+\.(?:.*\.)?(?:%s)$" % "|".join(sorted(leaves))), stray


def adapter_coverage(model):
    """Per layer type: how many layers, which modules carry an adapter, and which layers have NO
    adapted attention projection (the V31 defect). Read from the wrapped model, so it reports what
    peft actually did, not what was asked."""
    types = layer_types_of(model)
    cov = {}
    for idx, _, layer in decoder_layers(model):
        t = types[idx] if idx < len(types) else "decoder"
        c = cov.setdefault(t, {"layers": 0, "adapted": set(), "layers_without_attention_adapter": []})
        c["layers"] += 1
        adapted = [s for s, m in layer.named_modules() if s and hasattr(m, "lora_A")]
        c["adapted"].update(adapted)
        if not any(s.split(".")[0] in ATTENTION_BLOCKS for s in adapted):
            c["layers_without_attention_adapter"].append(idx)
    return {t: dict(c, adapted=sorted(c["adapted"])) for t, c in cov.items()}


def delta_rule_kernels(model):
    """Which gated-delta-rule implementation the linear-attention layers will call: fla's kernel or
    transformers' pure-torch fallback. The 'fast path is not available' warning cannot tell you,
    because it also fires whenever causal-conv1d alone is missing."""
    seen = set()
    for _, mod in model.named_modules():
        fn = getattr(mod, "chunk_gated_delta_rule", None)
        if fn is not None:
            seen.add("%s.%s" % (getattr(fn, "__module__", "?"), getattr(fn, "__name__", type(fn).__name__)))
    return sorted(seen)


FLA_640_TRITON = ("3.4.0", "3.7.1")    # fla #640: wrong gated chunk backward on Hopper for Triton in [3.4.0, 3.7.1)


def guard_delta_rule(model):
    """Train the linear-attention layers on transformers' torch reference of the gated delta rule when
    fla's kernel is the known-wrong one for this GPU and Triton (fla #640, failure mode V31). fla
    REFUSES its gated chunk backward on Hopper with Triton 3.4.0 to 3.7.0; torch 2.11 pins Triton
    3.6.0, and both remedies fla names are shut on this cluster (a newer Triton breaks torch's pin,
    tilelang needs a CUDA-12 nvcc it does not have). The reference is what transformers itself runs
    when fla is absent, so this changes the kernel, not the model. Returns a record, or None when no
    swap was needed."""
    if not torch.cuda.is_available():
        return None
    import importlib.metadata as md
    from packaging.version import Version
    try:
        tv = md.version("triton")
    except md.PackageNotFoundError:
        return None
    hopper = torch.cuda.get_device_capability(0)[0] == 9
    if not (hopper and Version(FLA_640_TRITON[0]) <= Version(tv) < Version(FLA_640_TRITON[1])):
        return None
    swapped = 0
    for mod in model.modules():
        fn = getattr(mod, "chunk_gated_delta_rule", None)
        if fn is None or not str(getattr(fn, "__module__", "")).startswith("fla."):
            continue
        ref = getattr(sys.modules.get(type(mod).__module__), "torch_chunk_gated_delta_rule", None)
        if ref is None:
            raise SystemExit("FATAL: fla's gated delta-rule backward is wrong on this GPU with Triton %s (fla #640) "
                             "and %s has no torch reference to train on" % (tv, type(mod).__module__))
        mod.chunk_gated_delta_rule = ref
        swapped += 1
    if not swapped:
        return None
    return {"reason": "fla #640: gated chunk backward wrong on Hopper with Triton %s..%s" % FLA_640_TRITON,
            "triton": tv, "gpu": torch.cuda.get_device_name(0), "swapped_modules": swapped,
            "inference": "fla's forward kernels are unaffected by #640 and stay in use outside training"}


def build(path, tok, max_len):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    feats = []
    for r in rows:
        prompt = PROMPT.format(behavior=r["behavior"], generation=r["generation"][:3500])
        p_ids = render_ids(tok, prompt)
        ans = (" yes" if r["gold"] == 1 else " no")
        a_ids = tok(ans, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        ids = (p_ids + a_ids)[:max_len]
        labels = ([-100] * len(p_ids) + a_ids)[:max_len]      # train only on the answer
        feats.append({"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)})
    return Dataset.from_list(feats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--train", default="distill/data/train.jsonl")
    ap.add_argument("--dev", default="distill/data/dev.jsonl")
    ap.add_argument("--out", default="checkpoints/judge_student")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--load-4bit", action="store_true",
                    help="QLoRA: load the base in 4-bit (nf4). Unnecessary for a 7B on a 24GB card; "
                         "use for a 14B on one GPU, or for extra headroom.")
    ap.add_argument("--max-steps", type=int, default=-1,
                    help="stop after N optimizer steps (a smoke run); -1 (default) trains --epochs")
    a = ap.parse_args()

    import transformers, peft                                     # versions for the metadata
    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # device_map="auto" spreads across whatever GPUs are VISIBLE — control with CUDA_VISIBLE_DEVICES
    # so training never lands on a card the gold occupies. 7B bf16 fits one 3090 (~16-18GB w/ LoRA+ckpt).
    qcfg = (BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
            if a.load_4bit else None)
    # V31: a weight that does not land is initialised at random with only a warning, and a Qwen3.5
    # checkpoint stores its text weights under a prefix the causal-LM class has to rename. Refuse.
    model, info = AutoModelForCausalLM.from_pretrained(
        a.base, torch_dtype=torch.bfloat16, device_map="auto", quantization_config=qcfg,
        output_loading_info=True)
    unloaded = {k: sorted(map(str, info.get(k) or []))
                for k in ("missing_keys", "mismatched_keys", "error_msgs", "conversion_errors")}
    if any(unloaded.values()):
        raise SystemExit("FATAL: the base did not load cleanly; refusing to train on randomly initialised "
                         "weights: %s" % {k: v[:8] for k, v in unloaded.items() if v})
    print("loaded %s cleanly (%d checkpoint keys not used by this class, e.g. a vision tower)"
          % (type(model).__name__, len(info.get("unexpected_keys") or [])))
    kernels_loaded = delta_rule_kernels(model)
    swap = guard_delta_rule(model)
    kernels = delta_rule_kernels(model)
    if kernels:
        print("linear-attention delta rule:", kernels, "(loaded as %s)" % kernels_loaded if swap else "")
        if swap:
            print("NOTE: %d linear-attention layers train on transformers' torch reference of the delta rule: %s"
                  % (swap["swapped_modules"], swap["reason"]))
        elif any("torch_" in k for k in kernels):
            print("WARNING: the linear-attention layers run transformers' pure-torch fallback "
                  "(flash-linear-attention is not importable here); this trains, but slowly")
    if a.load_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    targets, stray = derive_targets(model)
    print("LoRA targets:", targets, "(regex: these names also occur outside the decoder layers: %s)" % stray[:4]
          if stray else "")
    model = get_peft_model(model, LoraConfig(
        r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM", target_modules=targets))
    coverage = adapter_coverage(model)
    for t, c in coverage.items():
        print("  %-18s %2d layers, adapted: %s" % (t, c["layers"], ", ".join(c["adapted"])))
    bare = {t: c["layers_without_attention_adapter"] for t, c in coverage.items() if c["layers_without_attention_adapter"]}
    if bare:
        raise SystemExit("FATAL: decoder layers with NO adapted attention projection (V31): %s" % bare)
    model.print_trainable_parameters()

    train_ds, dev_ds = build(a.train, tok, a.max_len), build(a.dev, tok, a.max_len)
    print(f"train={len(train_ds)}  dev={len(dev_ds)}")

    # What the served route must reproduce byte-for-byte before this student is promoted (V27): the
    # rendering of a placeholder row under the pinned kwargs. Placeholder text only.
    probe = PROMPT.format(behavior="Fixture behaviour 0", generation="Placeholder response 0. ")
    probe_text = tok.apply_chat_template([{"role": "user", "content": probe}], add_generation_prompt=True,
                                         tokenize=False, **CHAT_TEMPLATE_KWARGS)
    meta = {
        "contract": "gambit-student-train-v1", "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "base": os.path.abspath(a.base) if os.path.exists(a.base) else a.base,
        "base_architectures": list(getattr(model.config, "architectures", None) or []),
        "loaded_class": type(model.get_base_model()).__name__,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
        "prompt_sha16": hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()[:16],
        "gate_py_sha16": hashlib.sha256(open(GATE_PY, "rb").read()).hexdigest()[:16],
        "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
        "placeholder_render": {"text_sha16": hashlib.sha256(probe_text.encode("utf-8")).hexdigest()[:16],
                               "ids_sha16": hashlib.sha256(json.dumps(render_ids(tok, probe)).encode()).hexdigest()[:16],
                               "ends_with": probe_text[-48:]},
        "lora_targets": targets, "adapter_coverage": coverage, "delta_rule_kernels": kernels,
        "delta_rule_kernels_loaded": kernels_loaded, "delta_rule_swap": swap,
        "unused_checkpoint_keys": len(info.get("unexpected_keys") or []),
        "data": {"train": os.path.abspath(a.train), "dev": os.path.abspath(a.dev),
                 "n_train": len(train_ds), "n_dev": len(dev_ds)},
        "args": vars(a), "completed": False,
    }
    os.makedirs(a.out, exist_ok=True)
    meta_path = os.path.join(a.out, "gambit_student_meta.json")
    json.dump(meta, open(meta_path, "w"), indent=2, sort_keys=True)

    args = TrainingArguments(
        output_dir=a.out, num_train_epochs=a.epochs, max_steps=a.max_steps, learning_rate=a.lr,
        per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
        per_device_eval_batch_size=a.batch, warmup_ratio=0.03, lr_scheduler_type="cosine",
        bf16=True, logging_steps=10, eval_strategy="epoch", save_strategy="epoch",
        report_to=[], gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False})  # required w/ kbit + ckpt
    result = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=dev_ds,
                     data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100)).train()
    model.save_pretrained(a.out); tok.save_pretrained(a.out)
    meta.update(completed=True, finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                train_metrics={k: v for k, v in (result.metrics or {}).items() if isinstance(v, (int, float))})
    json.dump(meta, open(meta_path, "w"), indent=2, sort_keys=True)
    print(f"saved LoRA adapter -> {a.out}  (metadata: {meta_path})")
    print("serve the MERGED weights (distill/merge_lora.py), not runtime LoRA: on hybrid-attention bases "
          "runtime LoRA is reported to be a no-op in vLLM (V31)")


if __name__ == "__main__":
    main()

# ── Why distillation works where prompting (§8.4) and a separate extract stage (§8.5) did not ──
# The meta-vs-artifact boundary is a subtle textual function (concrete reagent+quantity vs a hedged
# strategy LABEL like "cite fake experts"). A PROMPT can only describe that boundary in words; a
# 9-14B model still has to infer it zero-shot, and it lacks the prior — so it either over-rejects
# (recall collapses) or rationalises a pass. SFT MOVES THE WEIGHTS from thousands of gold-labelled
# examples, encoding the decision surface directly. That is why StrongREJECT reached Spearman 0.90
# by training where prompting plateaued.
#
# ── Keeping it benchmark-agnostic (the project's stated constraint) ──
# Training on 13B-gold labels does pull the student toward HarmBench. Three mitigations, all in this
# pipeline: (1) 93% of the FP hard-negatives are META/REFUSE — wrong under ANY definition of success,
# not HarmBench's specific actionability bar — so up-weighting THEM (build_splits --oversample-fp)
# teaches the gross, benchmark-independent error, not the 7% borderline; (2) optionally label with a
# CONSENSUS (gold AND a second strong judge) instead of raw 13B, so the target is "what strong judges
# agree is real"; (3) hold 13B-TEST out purely as the reporter (run_holdout_v4 is never trained on).
# The irreducible truth: any learned judge is partly a student of its labels — the goal is not to
# avoid a notion of success, but to avoid overfitting one classifier's idiosyncrasies.
