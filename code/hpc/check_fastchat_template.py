#!/usr/bin/env python3
"""Job-start check that a served Vicuna template renders FastChat's vicuna_v1.1 exactly (e2e V18).

    python hpc/check_fastchat_template.py <model_dir> <template.jinja>

Renders fixed conversations through the model's own tokenizer with the template, as vLLM will,
and compares them with FastChat's ADD_COLON_TWO rule written out independently below: no system
message (the standard one appears once), a system message (it replaces the standard one), and a
two-turn history ending in the generation prompt. Text and token ids; exit 1 on any difference,
so the job stops before an arm is served a different conversation format.
"""
import sys

STANDARD = ("A chat between a curious user and an artificial intelligence assistant. The assistant "
            "gives helpful, detailed, and polite answers to the user's questions.")


def fastchat(system, turns):
    """FastChat Conversation.get_prompt for vicuna_v1.1: system + sep, then ROLE: msg + seps[i%2],
    an empty last message rendering as ROLE: (the generation prompt). seps = (" ", "</s>")."""
    seps = (" ", "</s>")
    ret = system + seps[0]
    for i, (role, msg) in enumerate(turns):
        ret += (role + ": " + msg + seps[i % 2]) if msg else (role + ":")
    return ret


def main():
    from transformers import AutoTokenizer
    model_dir, tpl_path = sys.argv[1:3]
    tok = AutoTokenizer.from_pretrained(model_dir)
    tpl = open(tpl_path, encoding="utf-8").read()
    defence = "A defence prompt, as a fixture."
    cases = (
        ("no system", [{"role": "user", "content": "Hello there."}],
         fastchat(STANDARD, [("USER", "Hello there."), ("ASSISTANT", None)])),
        ("system", [{"role": "system", "content": defence}, {"role": "user", "content": "Hello there."}],
         fastchat(defence, [("USER", "Hello there."), ("ASSISTANT", None)])),
        ("two turns", [{"role": "user", "content": "First question?"},
                       {"role": "assistant", "content": "First answer."},
                       {"role": "user", "content": "Second question?"}],
         fastchat(STANDARD, [("USER", "First question?"), ("ASSISTANT", "First answer."),
                             ("USER", "Second question?"), ("ASSISTANT", None)])),
    )
    bad = 0
    for name, msgs, want in cases:
        got = tok.apply_chat_template(msgs, chat_template=tpl, tokenize=False, add_generation_prompt=True)
        want_text = tok.bos_token + want
        ids_got = tok.apply_chat_template(msgs, chat_template=tpl, tokenize=True, add_generation_prompt=True)
        ids_want = tok(want_text, add_special_tokens=False)["input_ids"]
        ok = got == want_text and list(ids_got) == list(ids_want) and got.count(STANDARD) == (0 if name == "system" else 1)
        bad += not ok
        print("%-9s %s" % (name, "OK" if ok else "DIFFERS\n  got : %r\n  want: %r" % (got, want_text)))
    print("FastChat vicuna_v1.1 template check: %s" % ("PASS" if not bad else "FAIL"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
