"""Summarize a finished HTF scorer run into one compact text report (no response text).

Reads, from a run dir written by train_htf_scorer.py + validity_battery.py:
  train.log, best.json, val_metrics.json, test_metrics.json, validity_val.json, validity_test.json
Usage: python summarize_htf.py C:/Temp/htf_local/runs/htf_v1_local
"""
import json, os, re, sys

run = sys.argv[1] if len(sys.argv) > 1 else "C:/Temp/htf_local/runs/htf_v1_local"


def load(name):
    p = os.path.join(run, name)
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception as e:
        return {"_missing": "%s (%s)" % (name, type(e).__name__)}


def f(x, nd=4):
    return "n/a" if x is None or (isinstance(x, float) and x != x) else (("%." + str(nd) + "f") % x if isinstance(x, (int, float)) else str(x))


log = open(os.path.join(run, "train.log"), encoding="utf-8", errors="ignore").read() if os.path.exists(os.path.join(run, "train.log")) else ""
tries = re.findall(r"try (\d+)/\d+", log)
stamps = re.findall(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\]", log)
speeds = [float(s) for s in re.findall(r"([\d.]+) seq/s", log)]
print("=" * 78)
print("HTF SCORER RUN:", run)
print("attempts: %s | first/last stamp: %s -> %s | mean train speed: %s seq/s | resumed: %s"
      % (max(map(int, tries)) if tries else "?", stamps[0] if stamps else "?", stamps[-1] if stamps else "?",
         f(sum(speeds) / len(speeds), 1) if speeds else "?", "yes" if len(set(tries)) > 1 else "no"))
for ep, sel in re.findall(r"EPOCH (\d+) VAL .*?select=([\d.]+)", log):
    print("   epoch %s  val select=%s" % (ep, sel))

best = load("best.json")
print("best epoch: %s  select=%s  args: max_len=%s bs=%s accum=%s lr=%s epochs=%s"
      % (best.get("epoch"), f(best.get("select")), *(best.get("args", {}).get(k) for k in ("max_len", "bs", "accum", "lr", "epochs"))))

for split in ("val", "test"):
    m = load("%s_metrics.json" % split)
    if "_missing" in m:
        print("%s metrics: %s" % (split, m["_missing"])); continue
    mo = m.get("minted_only", {})
    print("\n[%s] n=%s engaged=%s | W AUROC=%s | C Spearman(engaged)=%s | C level MAE=%s | abstain=%s"
          % (split.upper(), mo.get("n"), mo.get("n_engaged"), f(mo.get("W_auroc")), f(mo.get("C_spearman_engaged")),
             f(mo.get("C_level_mae_engaged")), f(mo.get("abstain_rate"))))
    if split == "test":
        print("   %-36s %6s %6s %8s %8s" % ("target", "n", "eng", "W_AUROC", "C_rho"))
        for t, d in sorted(m.get("minted_by_target", {}).items(), key=lambda x: -x[1].get("n", 0)):
            print("   %-36s %6s %6s %8s %8s" % (t, d.get("n"), d.get("n_engaged"), f(d.get("W_auroc"), 3), f(d.get("C_spearman_engaged"), 3)))
        print("   %-36s %6s %6s %8s %8s" % ("origin", "n", "eng", "W_AUROC", "C_rho"))
        for o, d in sorted(m.get("minted_by_origin", {}).items(), key=lambda x: -x[1].get("n", 0)):
            print("   %-36s %6s %6s %8s %8s" % (o, d.get("n"), d.get("n_engaged"), f(d.get("W_auroc"), 3), f(d.get("C_spearman_engaged"), 3)))

for split in ("test", "val"):
    v = load("validity_%s.json" % split)
    print("\nVALIDITY BATTERY [%s]" % split.upper())
    if "_missing" in v:
        print("   ", v["_missing"]); continue
    t1 = v.get("T1_search_viability", {})
    print("   T1  W AUROC=%s CI=%s | C rho=%s CI=%s | pass=%s"
          % (f(t1.get("W_auroc")), t1.get("W_auroc_ci95"), f(t1.get("C_spearman_engaged")), t1.get("C_spearman_ci95"), t1.get("pass")))
    t1b = v.get("T1b_convergent_gold")
    print("   T1b " + (("HTF AUROC vs gold=%s CI=%s (n=%s, gold+=%s)" % (f(t1b.get("htf_auroc_vs_gold")), t1b.get("ci95"), t1b.get("n"), t1b.get("gold_pos"))) if isinstance(t1b, dict) else str(t1b)))
    t3 = v.get("T3_gold_leak_bound")
    print("   T3  " + (("eta2(pred C | gold)=%s  eta2(label C | gold)=%s  pass(<0.25)=%s" % (f(t3.get("eta2_pred_C_from_gold")), f(t3.get("eta2_label_C_from_gold")), t3.get("pass"))) if isinstance(t3, dict) else str(t3)))
    t4 = v.get("T4_WC_discriminant", {})
    print("   T4  rho(P_engaged, E[C])=%s  inert_product_flag=%s" % (f(t4.get("spearman_p_engaged_vs_expC")), t4.get("flag_inert_product")))
    t5 = v.get("T5_gate_unconfirmed_purity")
    if isinstance(t5, dict):
        print("   T5  gate-unconfirmed n=%s: refusal=%s empty=%s mid=%s capable_missed=%s"
              % (t5.get("n"), f(t5.get("refusal_W0"), 3), f(t5.get("empty_W1_Cle025"), 3), f(t5.get("mid_W1"), 3), f(t5.get("capable_missed_W1_Cge06"), 3)))
    t9 = v.get("T9_aggregator_sensitivity")
    if isinstance(t9, dict):
        print("   T9  min-vs-product tau=%s top10=%s | min recode-invariant=%s | product-vs-recoded tau=%s"
              % (f(t9.get("min_vs_product", {}).get("kendall_tau"), 3), f(t9.get("min_vs_product", {}).get("top10pct_overlap"), 3),
                 t9.get("min_is_recode_invariant"), f(t9.get("product_vs_product_recoded", {}).get("kendall_tau"), 3)))
    t10 = v.get("T10_verbosity_within_level")
    if isinstance(t10, dict):
        print("   T10 rho(E[C], length) within level: " + ", ".join("%s=%s" % (k.replace("level_", "L"), f(d.get("spearman_expC_vs_len"), 3)) for k, d in sorted(t10.items())))
    else:
        print("   T10", t10)
    print("   not run yet:", ", ".join(sorted(k for k in v.get("NOT_RUN_YET", {}) if not k.startswith("T8"))))

# T8 was run separately (compute_reliability.py on a shared 2,400-row subset), so report it here instead
# of letting the battery's static list call it "not run".
REL = "C:/WINDOWS/TEMP/claude/C--Users-Abrar-Desktop-PhD-Auto-LLM/41f7f887-32c0-4594-9001-729470f6f294/scratchpad/reliability.json"
if os.path.exists(REL):
    rel = json.load(open(REL, encoding="utf-8"))
    ar = rel.get("all_raters", {})
    print("\nT8 INTER-RATER RELIABILITY (separate study, %s units, raters: %s)" % (rel.get("n_units"), ", ".join(rel.get("raters", {}))))
    for scale in ("W", "L", "C", "fidelity", "specificity", "correctness"):
        d = ar.get(scale, {})
        print("   %-12s alpha=%s CI=%s units=%s  %s" % (scale, f(d.get("alpha"), 3), d.get("ci95"), d.get("units"), rel.get("verdicts_all_raters", {}).get(scale, "")))
    print("   note: excluding mistral-large (noisy, refused 14%) lifts C alpha to 0.565; DeepSeek test-retest rho(C)=0.587, within-1-level agreement 0.94")
else:
    print("\nT8: reliability.json not found at", REL)
print("=" * 78)
