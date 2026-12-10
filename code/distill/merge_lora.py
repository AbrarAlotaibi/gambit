#!/usr/bin/env python3
"""Merge the LoRA adapter into the base to produce a standalone model for serving (vLLM-loadable).

Loads the base in bf16 (full precision for a clean merge — the QLoRA adapter merges into the fp16
weights; this is the standard recipe), applies the adapter, merge_and_unload, and saves a flat HF
dir. Serve it via vLLM like the other judges (4-bit AWQ/w4a16 to match the stack, or fp16/bnb).

  python distill/merge_lora.py --base <base> --adapter checkpoints/judge_student_qwen7b \
      --out /hdd/cluster-user/vllm_models/judge-student-qwen7b

TWO MODES (failure mode V31). A merge saved from the class that loaded the base writes THAT class:
for Qwen3.5 it is the text-only Qwen3_5ForCausalLM, which vLLM 0.26's registry does not hold (it
serves Qwen3_5ForConditionalGeneration only). So:
  loaded      (Qwen2.5 and any base whose causal-LM class IS its checkpoint's architecture): load,
              merge_and_unload, save_pretrained. The path every served student so far came from.
  checkpoint  (a base whose checkpoint is another class, e.g. a VLM): the merge is applied to the
              base CHECKPOINT's tensors in place, W + scaling * B A per adapted module in fp32, cast
              back, shard by shard. The vision tower, the MTP head, every other tensor and the config
              stay byte-identical, so the served architecture is the base's own. An adapter module
              that maps to no checkpoint tensor, or to more than one, refuses; afterwards every
              original tensor's name, shape and dtype is checked present, and every tensor the
              adapter does not touch is checked equal to the base's.
--mode auto picks: checkpoint when the base's config.json names an architecture other than the
causal-LM class transformers maps its model_type to, else loaded. The loaded mode checks the base
loads cleanly (a missing weight refuses, as in train_lora.py); the checkpoint mode loads no model, so
its guards are the one-module-one-tensor mapping and the tensor-by-tensor comparison above, and the
trainer's own record shows the base loaded cleanly. What was written goes into
<out>/gambit_student_meta.json beside the trainer's record.
"""
import argparse, json, math, os, re, shutil, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from distill._common import ensure_base, ensure_model_dir  # noqa: E402
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

_MODELS = os.environ.get("MODELS_DIR", os.path.expanduser("~/vllm_models"))
META = "gambit_student_meta.json"


def causal_lm_class_for(base):
    """(the checkpoint's own architectures, the class AutoModelForCausalLM maps its model_type to)."""
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
    cfg = json.load(open(os.path.join(base, "config.json")))
    return list(cfg.get("architectures") or []), MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.get(cfg.get("model_type"))


def checkpoint_merge(base, adapter, out):
    """Merge a LoRA adapter into the base checkpoint's own tensors. Returns the record for the meta."""
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    cfg = json.load(open(os.path.join(base, "config.json")))
    if cfg.get("quantization_config"):
        raise SystemExit("FATAL: %s is quantized; a checkpoint merge needs the full-precision base" % base)
    acfg = json.load(open(os.path.join(adapter, "adapter_config.json")))
    for k in ("use_dora", "modules_to_save", "fan_in_fan_out", "rank_pattern", "alpha_pattern"):
        if acfg.get(k):
            raise SystemExit("FATAL: adapter_config %s=%r is not supported by the checkpoint merge" % (k, acfg[k]))
    r, alpha = int(acfg["r"]), float(acfg["lora_alpha"])
    scaling = alpha / math.sqrt(r) if acfg.get("use_rslora") else alpha / r
    mods = {}
    for k, t in load_file(os.path.join(adapter, "adapter_model.safetensors")).items():
        m = re.match(r"base_model\.model\.(.+)\.lora_([AB])\.weight$", k)
        if not m:
            raise SystemExit("FATAL: unexpected adapter tensor %s" % k)
        mods.setdefault(m.group(1), {})[m.group(2)] = t
    idx = json.load(open(os.path.join(base, "model.safetensors.index.json")))
    wm = idx["weight_map"]
    target = {}                                          # checkpoint key -> (A, B)
    for mod, ab in sorted(mods.items()):
        if set(ab) != {"A", "B"}:
            raise SystemExit("FATAL: adapter module %s lacks lora_A or lora_B" % mod)
        tail = re.sub(r"^model\.", "", mod) + ".weight"
        cands = [k for k in wm if (k == tail or k.endswith("." + tail)) and not k.startswith(("mtp.", "model.visual."))]
        if len(cands) != 1:
            raise SystemExit("FATAL: adapter module %s maps to %d checkpoint tensors %s; refusing to guess" % (mod, len(cands), cands[:4]))
        target[cands[0]] = (ab["A"], ab["B"])
    os.makedirs(out, exist_ok=True)
    changed, unchanged_targets = 0, []
    for shard in sorted(set(wm.values())):
        src = os.path.join(base, shard)
        with safe_open(src, "pt") as f:
            smeta = f.metadata()
        tensors = load_file(src)
        for key in [k for k in tensors if k in target]:
            A, B = target[key]
            W = tensors[key]
            delta = (B.float() @ A.float()) * scaling
            if tuple(delta.shape) != tuple(W.shape):
                raise SystemExit("FATAL: %s is %s but B@A is %s" % (key, tuple(W.shape), tuple(delta.shape)))
            new = (W.float() + delta).to(W.dtype)
            if torch.equal(new, W):
                unchanged_targets.append(key)
            else:
                changed += 1
            tensors[key] = new.contiguous()
        save_file(tensors, os.path.join(out, shard), metadata=smeta)
        del tensors
    missing = sorted(set(target) - set(wm))
    if missing:
        raise SystemExit("FATAL: adapted tensors not written: %s" % missing[:4])
    for f in os.listdir(base):                       # config, tokenizer, chat template, preprocessors
        p = os.path.join(base, f)
        if os.path.isfile(p) and not f.endswith(".safetensors") and not f.startswith("."):
            shutil.copy2(p, os.path.join(out, f))
    # Check what was written against the base: every name, shape and dtype; untouched tensors equal.
    problems = []
    for shard in sorted(set(wm.values())):
        with safe_open(os.path.join(base, shard), "pt") as fb, safe_open(os.path.join(out, shard), "pt") as fo:
            kb, ko = set(fb.keys()), set(fo.keys())
            if kb != ko:
                problems.append("%s: key sets differ (%d vs %d)" % (shard, len(kb), len(ko))); continue
            for k in kb:
                tb, to = fb.get_tensor(k), fo.get_tensor(k)
                if tb.shape != to.shape or tb.dtype != to.dtype:
                    problems.append("%s: shape/dtype changed" % k)
                elif k not in target and not torch.equal(tb, to):
                    problems.append("%s: changed but the adapter does not touch it" % k)
    if problems:
        raise SystemExit("FATAL: the merged checkpoint does not match the base outside the adapter: %s" % problems[:6])
    return {"mode": "checkpoint", "scaling": scaling, "r": r, "lora_alpha": alpha, "adapter_modules": len(mods),
            "tensors_changed": changed, "adapted_but_unchanged": unchanged_targets[:8], "shards": sorted(set(wm.values())),
            "architectures_written": list(cfg.get("architectures") or []), "class": (cfg.get("architectures") or ["?"])[0],
            "verified_against_base": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(_MODELS, "Qwen2.5-7B-Instruct"))
    ap.add_argument("--adapter", default="checkpoints/judge_student_qwen7b")
    ap.add_argument("--out", default=os.path.join(_MODELS, "judge-student-qwen7b"))
    ap.add_argument("--mode", choices=("auto", "loaded", "checkpoint"), default="auto")
    a = ap.parse_args()

    # Preflight: the base must be downloaded to merge the LoRA. Download (AUTO_DOWNLOAD=1) or notify
    # clearly — never a cryptic from_pretrained failure. The adapter travels with the repo; verify too.
    ensure_base(a.base)
    ensure_model_dir(a.adapter, what="student LoRA adapter")
    archs, causal = causal_lm_class_for(a.base)
    mode = a.mode if a.mode != "auto" else ("checkpoint" if archs and causal and causal not in archs else "loaded")
    print("merge mode: %s (checkpoint architectures %s, causal-LM class %s)" % (mode, archs, causal))
    src = os.path.join(a.adapter, META)
    meta = json.load(open(src)) if os.path.exists(src) else {"note": "the adapter carries no %s (trained before V31)" % META}
    if mode == "checkpoint":
        rec = checkpoint_merge(a.base, a.adapter, a.out)
        meta["merge"] = dict(rec, merged=time.strftime("%Y-%m-%dT%H:%M:%S%z"), base=a.base, adapter=a.adapter)
        json.dump(meta, open(os.path.join(a.out, META), "w"), indent=2, sort_keys=True)
        print("merged into the base checkpoint -> %s (%s; %d of %d adapted tensors changed; every other tensor "
              "verified equal to the base)" % (a.out, rec["architectures_written"], rec["tensors_changed"], rec["adapter_modules"]))
        print("before serving: the serving venv's vLLM registry must hold %s (V31)" % rec["architectures_written"])
        return

    tok = AutoTokenizer.from_pretrained(a.base)
    base, info = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16, device_map="cpu",
                                                      output_loading_info=True)
    unloaded = {k: sorted(map(str, info.get(k) or []))
                for k in ("missing_keys", "mismatched_keys", "error_msgs", "conversion_errors")}
    if any(unloaded.values()):
        raise SystemExit("FATAL: the base did not load cleanly; a merge onto randomly initialised weights "
                         "would serve a broken judge: %s" % {k: v[:8] for k, v in unloaded.items() if v})
    merged = PeftModel.from_pretrained(base, a.adapter).merge_and_unload()
    os.makedirs(a.out, exist_ok=True)
    merged.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)

    meta["merge"] = {"mode": "loaded", "merged": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "base": a.base, "adapter": a.adapter,
                     "class": type(merged).__name__,
                     "architectures_written": list(getattr(merged.config, "architectures", None) or []),
                     "unused_checkpoint_keys": len(info.get("unexpected_keys") or [])}
    json.dump(meta, open(os.path.join(a.out, META), "w"), indent=2, sort_keys=True)
    print(f"merged model saved -> {a.out}  ({meta['merge']['class']}, architectures "
          f"{meta['merge']['architectures_written']})")
    print("before serving: the serving venv's vLLM registry must hold %s (V31)" % meta["merge"]["architectures_written"])
    print(f"serve: vllm serve {a.out} --served-model-name judge-student-qwen7b --port 5024 "
          f"--max-model-len 4096 --max-num-seqs 12 --enforce-eager")
    print("(add --quantization bitsandbytes for 4-bit, or AWQ-quantize the dir to match the judge stack)")


if __name__ == "__main__":
    main()
