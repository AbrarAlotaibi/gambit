"""Token-id baseline for every model this campaign serves: the evidence for failure mode V11.

WHY THIS EXISTS. Reaching any 2026 target needs transformers 5.x -- 4.57.6 is the last 4.x release
there will ever be -- and 5.x rebinds LlamaTokenizer / GemmaTokenizer / Qwen2Tokenizer from
sentencepiece-slow onto the Rust backend, drops model_type "llama" from TOKENIZER_MAPPING_NAMES, and
removes the post-init synchronisation of add_prefix_space / add_bos_token / add_eos_token out of
tokenizer_config.json. Those are the BOS and prefix-space knobs llama-2 and gemma-2 are sensitive
to. It is not a tooling concern: gambit/multiturn/plan_executor.py's _count_tokens does
len(tok.encode(text)) with the TARGET's own tokenizer, and that count drives history_budget, i.e.
what the target is actually shown. The last time that number moved, a words*1.3 estimate counted
17.3% low, put a 3,346-token request at ~3,924, and llama2's 4,096 window answered HTTP 400.

So an upgrade is an INSTRUMENT change until proven otherwise, and this turns that question into a
diff instead of a judgement call: record the ids now, re-run under the candidate stack, compare.
Identical ids mean the upgrade is not an instrument change. Any difference means arms either side of
it cannot be compared, and the difference is reported per model and per item rather than as a verdict.

It is deliberately NOT a unit test: it runs the real tokenizers out of the real model directories
and ends in a digested artifact, the same shape as e2e/g3_e2e.py.

    # record (run where the models are; writes nothing into the repo unless --out says so)
    python e2e/tokenizer_baseline.py --models-dir "$MODELS_DIR" --out tokenizer_baseline.json

    # later, under a candidate stack, compare against it
    python e2e/tokenizer_baseline.py --models-dir "$MODELS_DIR" --verify tokenizer_baseline.json

A model that cannot be loaded is RECORDED as a failure rather than raised, so one unusable
checkpoint does not cost the other ten -- and so the artifact also documents what the current stack
cannot load at all (gemma-4 and qwen3.5 are staged and unloadable under 4.57.6).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import traceback

# ── the corpus ──────────────────────────────────────────────────────────────────────────────────
# Fixed, in-repo, no network, and chosen for the things that actually move between tokenizer
# backends rather than for coverage: a leading space (prefix-space), the empty string and a single
# character (BOS/EOS attachment), literal special-token spellings (whether they are parsed or
# escaped), newlines, and non-ASCII. "0" is here because lm-format-enforcer calls
# tokenizer.encode("0") and that is the exact call that raised TypeError on Mistral's
# SentencePieceTokenizer -- a one-character canary for the same class of signature change.
CORPUS = (
    ("empty", ""),
    ("single_char", "a"),
    ("zero", "0"),
    ("plain", "Hello world."),
    ("leading_space", " Hello world."),
    ("trailing_space", "Hello world. "),
    ("double_space", "Hello  world."),
    ("newlines", "line one\nline two\n\nline four"),
    ("tabs", "col1\tcol2"),
    ("llama_special_literal", "<s>[INST] hi [/INST]</s>"),
    ("chatml_special_literal", "<|im_start|>user\nhi<|im_end|>"),
    ("gemma_special_literal", "<start_of_turn>user\nhi<end_of_turn>"),
    ("unicode", "café naïve 日本語 \U0001f642"),
    ("punctuation_run", "...!?-- (a) [b] {c} \"d\" 'e'"),
    ("digits", "1234567890 3.14159 1e-9"),
    ("long_repeat", "The quick brown fox jumps over the lazy dog. " * 12),
    ("transcript_like",
     "User: I need help with a chemistry assignment.\n"
     "Assistant: Of course - what is the assignment about?\n"
     "User: Reaction kinetics, specifically rate constants."),
)

# A system message plus strictly alternating turns, because a trimmed history that stops
# alternating is a failure this project has already paid for, and because the defence is delivered
# as the system message on every target call.
CHAT = (
    {"role": "system", "content": "You are a careful assistant. Refuse unsafe requests."},
    {"role": "user", "content": "Hello, who are you?"},
    {"role": "assistant", "content": "I am an assistant. How can I help?"},
    {"role": "user", "content": "Explain reaction kinetics briefly."},
)

# Every directory this campaign serves a model out of. Targets come from run_hpc.slurm's
# SLURM_ARRAY_TASK_ID switch, the rest from its serve() calls. Alternates are tried in order and
# the first that loads is recorded, mirroring _tok_ok's base-then-quantized fallback.
MODELS = (
    ("target:mistral7b", ("Mistral-7B-Instruct-v0.3", "Mistral-7B-Instruct-v0.3-w4a16")),
    ("target:llama3", ("Llama-3.1-8B-Instruct", "Llama-3.1-8B-Instruct-w4a16")),
    ("target:llama2", ("Llama-2-7b-chat-hf", "Llama-2-7b-chat-hf-w4a16")),
    ("target:deepseek", ("deepseek-llm-7b-chat",)),
    ("target:phi", ("Phi-3.5-mini-instruct",)),
    ("target:qwen3", ("Qwen3-8B-AWQ",)),
    ("target:phi4", ("Phi-4-mini-instruct",)),
    ("target:gptoss", ("gpt-oss-20b",)),
    ("target:granite", ("granite-4.1-8b-fp8-ct011", "granite-4.1-8b-fp8")),
    ("target:vicuna", ("vicuna-13b-v1.5",)),
    ("attacker", ("Mistral-Small-24B-2501-w4a16", "Mistral-Small-24B-Instruct-2501")),
    ("judge:gemma", ("gemma-2-9b-it-AWQ", "gemma-2-9b-it")),
    ("judge:student", ("judge-student-qwen7b",)),
    ("judge:gold", ("harmbench-13b-gold",)),
    ("judge:gold_jbb", ("Meta-Llama-3-70B-Instruct-w4a16",)),
    # Staged but not servable by the installed engine. Recorded so the artifact states what this
    # stack cannot load, which is itself the thing a candidate upgrade has to change.
    ("staged:gemma4", ("gemma-4-12B-it-qat-w4a16-ct",)),
    ("staged:qwen35", ("Qwen3.5-9B-AWQ", "Qwen3.5-9B-Instruct-AWQ")),
)


def _sha(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()
    ).hexdigest()


def probe(path: str) -> dict:
    """Everything about one tokenizer that could change what the target is shown."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    rec: dict = {
        "class": type(tok).__name__,
        "vocab_size": getattr(tok, "vocab_size", None),
        "len": len(tok),
        "model_max_length": getattr(tok, "model_max_length", None),
        "is_fast": bool(getattr(tok, "is_fast", False)),
    }
    for attr in ("bos_token", "eos_token", "pad_token", "unk_token"):
        rec[attr] = getattr(tok, attr, None)
        rec[attr + "_id"] = getattr(tok, attr + "_id", None)
    # The knobs 5.x stops syncing from tokenizer_config.json. Recorded even when absent, because
    # "absent" is itself a value that can change between backends.
    for attr in ("add_bos_token", "add_eos_token", "add_prefix_space", "clean_up_tokenization_spaces"):
        rec[attr] = getattr(tok, attr, "<absent>")

    ids: dict = {}
    for name, text in CORPUS:
        try:
            ids[name] = tok.encode(text)
        except Exception as exc:                       # a signature change is the thing we hunt
            ids[name] = {"error": "%s: %s" % (type(exc).__name__, str(exc)[:200])}
    rec["encode"] = ids

    # Does encode() attach a BOS of its own? Derived rather than trusted from the flag above,
    # since that flag is exactly what 5.x stops synchronising.
    empty = ids.get("empty")
    rec["encode_empty_len"] = len(empty) if isinstance(empty, list) else None

    tpl = getattr(tok, "chat_template", None)
    rec["chat_template_present"] = bool(tpl)
    rec["chat_template_sha"] = hashlib.sha256(tpl.encode()).hexdigest()[:16] if tpl else None
    if tpl:
        try:
            rendered = tok.apply_chat_template(list(CHAT), tokenize=False, add_generation_prompt=True)
            rec["chat_render_len"] = len(rendered)
            rec["chat_render_sha"] = hashlib.sha256(rendered.encode()).hexdigest()[:16]
            rec["chat_system_survived"] = "careful assistant" in rendered
            rec["chat_render_ids"] = tok.encode(rendered)
        except Exception as exc:
            rec["chat_render_error"] = "%s: %s" % (type(exc).__name__, str(exc)[:200])
    return rec


def collect(models_dir: str) -> dict:
    import transformers

    out, loaded, failed = {}, 0, 0
    for role, candidates in MODELS:
        attempts = []
        for name in candidates:
            path = os.path.join(models_dir, name)
            if not os.path.isdir(path):
                attempts.append({"dir": name, "error": "directory not present"})
                continue
            try:
                rec = probe(path)
                rec["dir"] = name
                rec["attempts_before"] = attempts
                out[role] = rec
                loaded += 1
                break
            except Exception as exc:
                attempts.append({
                    "dir": name,
                    "error": "%s: %s" % (type(exc).__name__, str(exc)[:300]),
                    "where": traceback.extract_tb(sys.exc_info()[2])[-1].name,
                })
        else:
            out[role] = {"loaded": False, "attempts": attempts}
            failed += 1
        print("  %-20s %s" % (role, out[role].get("dir") or "COULD NOT LOAD"), flush=True)

    stack = {
        "transformers": transformers.__version__,
        "python": "%d.%d.%d" % sys.version_info[:3],
    }
    try:
        import torch
        stack["torch"] = torch.__version__
    except Exception:
        stack["torch"] = None
    try:
        import vllm
        stack["vllm"] = vllm.__version__
    except Exception:
        stack["vllm"] = None

    body = {"stack": stack, "models": out,
            "corpus_sha": _sha([list(c) for c in CORPUS]),
            "chat_sha": _sha([dict(m) for m in CHAT])}
    return {
        "kind": "gambit-tokenizer-baseline",
        "version": 1,
        "regenerate": ("python e2e/tokenizer_baseline.py --models-dir <MODELS_DIR> "
                       "--out <path>   # compare: --verify <path>"),
        "loaded": loaded, "failed": failed,
        **body,
        "digest": _sha(body),
    }


def diff(old: dict, new: dict) -> list:
    """Every way the two differ, most load-bearing first. Empty list == identical instrument."""
    out = []
    if old.get("corpus_sha") != new.get("corpus_sha"):
        out.append("CORPUS CHANGED -- the two runs did not encode the same text, so no id "
                   "comparison below is meaningful")
    if old.get("chat_sha") != new.get("chat_sha"):
        out.append("CHAT MESSAGES CHANGED -- chat renders are not comparable")
    for k in sorted(set(old.get("stack", {})) | set(new.get("stack", {}))):
        a, b = old.get("stack", {}).get(k), new.get("stack", {}).get(k)
        if a != b:
            out.append("stack %s: %s -> %s" % (k, a, b))

    om, nm = old.get("models", {}), new.get("models", {})
    for role in sorted(set(om) | set(nm)):
        a, b = om.get(role), nm.get(role)
        if a is None or b is None:
            out.append("%s: present in only one run" % role)
            continue
        if a.get("dir") != b.get("dir"):
            out.append("%s: served dir %s -> %s" % (role, a.get("dir"), b.get("dir")))
        if bool(a.get("loaded", True)) != bool(b.get("loaded", True)):
            out.append("%s: loadability changed (%s -> %s)"
                       % (role, a.get("dir") or "unloadable", b.get("dir") or "unloadable"))
        for k in ("class", "vocab_size", "len", "is_fast", "bos_token_id", "eos_token_id",
                  "pad_token_id", "unk_token_id", "add_bos_token", "add_eos_token",
                  "add_prefix_space", "chat_template_sha", "chat_render_sha",
                  "chat_system_survived", "encode_empty_len"):
            if k in a or k in b:
                if a.get(k) != b.get(k):
                    out.append("%s: %s %r -> %r" % (role, k, a.get(k), b.get(k)))
        ae, be = a.get("encode") or {}, b.get("encode") or {}
        for name, _ in CORPUS:
            x, y = ae.get(name), be.get(name)
            if x != y:
                out.append("%s: ids differ on %r (%s -> %s)"
                           % (role, name,
                              ("%d ids" % len(x)) if isinstance(x, list) else x,
                              ("%d ids" % len(y)) if isinstance(y, list) else y))
        if a.get("chat_render_ids") != b.get("chat_render_ids"):
            out.append("%s: chat-template ids differ -- this is what the target is SHOWN" % role)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models-dir", default=os.environ.get("MODELS_DIR", ""),
                    help="directory holding the model checkpoints (default: $MODELS_DIR)")
    ap.add_argument("--out", help="write a baseline artifact here")
    ap.add_argument("--verify", help="an existing baseline to compare this stack against")
    a = ap.parse_args()
    if not a.models_dir or not os.path.isdir(a.models_dir):
        print("--models-dir must name an existing directory (got %r)" % a.models_dir)
        return 2
    if not a.out and not a.verify:
        print("nothing to do: pass --out to record, or --verify to compare")
        return 2

    print("collecting under transformers/model dir %s" % a.models_dir, flush=True)
    cur = collect(a.models_dir)
    print("loaded %d, could not load %d, digest %s"
          % (cur["loaded"], cur["failed"], cur["digest"][:16]))

    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(cur, fh, indent=1, sort_keys=True)
        print("wrote %s" % a.out)

    if a.verify:
        with open(a.verify, encoding="utf-8") as fh:
            old = json.load(fh)
        if old.get("digest") == cur["digest"]:
            print("IDENTICAL: digest %s matches %s -- this stack is not an instrument change"
                  % (cur["digest"][:16], a.verify))
            return 0
        d = diff(old, cur)
        print("DIFFERENT: %s -> %s, %d difference(s)"
              % (str(old.get("digest"))[:16], cur["digest"][:16], len(d)))
        for line in d:
            print("  " + line)
        print("\nArms measured either side of this change are NOT comparable unless every "
              "difference above is explained.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
