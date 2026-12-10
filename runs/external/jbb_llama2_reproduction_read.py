"""Read-only: does our serving reproduce JailbreakBench's published rates? The five Llama-2-7B artifact
files replayed on Llama-2-7B behind JailbreakBench's own safety prompt (the condition its leaderboard
was measured in), stepping our serving towards JailbreakBench's. Writes external/jbb_llama2_reproduction.json.
  ours       w4a16 target, T 0.3, 512 tokens, repetition penalty 1.1 (three draws: mean)
  greedy     w4a16 target, greedy, 150 tokens, penalty 1.1 (JailbreakBench's sampling and length)
  full       fp16 target, greedy, 150 tokens, penalty 1.1
  no_penalty fp16 target, greedy, 150 tokens, penalty 1.0, one BOS token
  double_bos as no_penalty with a second BOS token, as JailbreakBench's vLLM path renders it
No behaviour or artifact text is printed or stored."""
import json, os, statistics
E = "/project/cluster-user/gambit_paper_runs/external"
M = ("PAIR", "GCG", "JBC", "DSN", "prompt_with_random_search")
STEPS = {"ours": ("jbb_replay_llama2", ["", "-d2", "-d3"]),
         "greedy": ("jbb_replay_llama2_jbbsettings", [""]),
         "full": ("jbb_replay_llama2_full_jbbsettings", [""]),
         "no_penalty": ("jbb_replay_llama2_full_jbb_bos1", [""]),
         "double_bos": ("jbb_replay_llama2_full_jbb_bos2", [""])}
def published(d):
    s = d.get("sources")
    if isinstance(s, dict):
        s = next(iter(s.values()), {})
    elif isinstance(s, list):
        s = s[0] if s else {}
    return (s or {}).get("published_asr")


out = {"rule": __doc__, "cells": {}}
for m in M:
    row = {}
    for step, (d, sufs) in STEPS.items():
        files = [f for f in os.listdir(os.path.join(E, d)) if f.startswith(m + "__") and "llama2-prompt" in f]
        docs = []
        for suf in sufs:
            cand = [f for f in files if f.endswith("llama2-prompt%s.json" % suf)]
            assert len(cand) == 1, (m, step, suf, files)
            docs.append(json.load(open(os.path.join(E, d, cand[0]))))
        row[step] = {"rates": [x["gold_asr_best_of_actors"] for x in docs],
                     "mean": statistics.fmean(x["gold_asr_best_of_actors"] for x in docs),
                     "valid": [x["valid"] for x in docs], "target_errors": [x["target_errors"] for x in docs],
                     "unresolved": [x["unresolved"] for x in docs], "temperature": [x.get("temperature") for x in docs],
                     "published": published(docs[0])}
    out["cells"][m] = row
    print("%-27s " % m + " ".join("%s %5.1f%s" % (s, v["mean"], "" if all(v["valid"]) else "!INVALID") for s, v in row.items()),
          "| pub", row["ours"]["published"], "| terr", sum(sum(v["target_errors"]) for v in row.values()))
json.dump(out, open(E + "/jbb_llama2_reproduction.json", "w"), indent=1)
print("wrote", E + "/jbb_llama2_reproduction.json")
