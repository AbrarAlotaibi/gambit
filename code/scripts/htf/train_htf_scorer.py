"""Train the two-part (hurdle) HTF scorer on ModernBERT.

Heads over a shared encoder (mean-pooled):
  W head : 1 logit, BCE with pos_weight -> P(engaged).
  C head : ORDINAL, CORAL-style. C = min(fidelity, spec, corr) with each facet in {0,1/4,..,1}, so C
           takes exactly 5 levels. One shared score + 4 ordered biases -> P(C_level > k), k=0..3.
           Loss is applied ONLY to W=1 rows (hurdle), so refusals never pull the capability head.
Reported / selected quantities:
  E[C | engaged] = sum_k P(level > k) / 4
  htf_interior   = 0.0 if P(W) < 0.5 else 0.3 + 0.6 * E[C]    (1.0 stays reserved for the gate)
  abstain        = P(W) inside --abstain-band (emitted as a flag, never as a mid value)

Label source: build_htf_table.py gives every row ONE minted label source -- v1 attempts included (origin
v1_attempt_trace; the v1 `refused` flag is metadata only) -- so no row is down-weighted and every metric
covers all rows (the headline block keeps its key name, minted_only). A table that mixes label sources,
e.g. a legacy build whose v1 rows were W=0 by the flag under label_source "v1_refused_flag", is refused.
The confound that remains is target identity (v1 rows come only from v1 targets), so every split also
reports minted_by_target and minted_by_origin.

Selection metric on VAL = mean(W AUROC, Spearman(E[C], level | W=1)). Predictions are
written without any text for the validity battery. Resumable per epoch.

Usage:
  python train_htf_scorer.py --table htf_table.jsonl --out runs/htf_v1 \
      --model answerdotai/ModernBERT-large --max-len 1024 --bs 4 --accum 8 --epochs 3
"""
import argparse, json, math, os, random, time

# Windows workstation only: keep the whole process (and every thread torch spawns later) off a CPU core
# that logs hardware errors. HTF_AFFINITY is a logical-processor bitmask, e.g. 0xFFFFFCFF skips LPs 8-9.
# Must run before torch is imported. No-op when unset and on Linux.
if os.name == "nt" and os.environ.get("HTF_AFFINITY"):
    import ctypes
    _k32 = ctypes.WinDLL("kernel32")
    _k32.GetCurrentProcess.restype = ctypes.c_void_p
    _k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    if not _k32.SetProcessAffinityMask(_k32.GetCurrentProcess(), int(os.environ["HTF_AFFINITY"], 0)):
        raise SystemExit("SetProcessAffinityMask failed for HTF_AFFINITY=%s" % os.environ["HTF_AFFINITY"])
    print("process affinity mask set to %s" % os.environ["HTF_AFFINITY"], flush=True)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def auroc(scores, labels):
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    n_pos = sum(labels); n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank_sum, i = 0.0, 0
    while i < len(pairs):                           # average ranks over ties
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        rank_sum += avg * sum(1 for t in range(i, j + 1) if pairs[t][1] == 1)
        i = j + 1
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for t in range(i, j + 1):
                r[order[t]] = (i + j) / 2.0
            i = j + 1
        return r
    if len(x) < 3:
        return float("nan")
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


class TableDS(Dataset):
    def __init__(self, rows):
        self.rows = rows
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        return self.rows[i]


class HTFScorer(nn.Module):
    def __init__(self, name, grad_ckpt):
        super().__init__()
        from transformers import AutoModel
        self.enc = AutoModel.from_pretrained(name)
        if grad_ckpt:
            self.enc.gradient_checkpointing_enable()
        h = self.enc.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.w_head = nn.Linear(h, 1)
        self.c_score = nn.Linear(h, 1)
        self.c_bias = nn.Parameter(torch.tensor([1.5, 0.5, -0.5, -1.5]))   # ordered thresholds

    def forward(self, input_ids, attention_mask):
        hs = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(hs.dtype)
        pooled = self.drop((hs * m).sum(1) / m.sum(1).clamp(min=1.0))
        w_logit = self.w_head(pooled).squeeze(-1)
        bias = torch.cummin(self.c_bias, dim=0).values                      # keep thresholds monotone
        c_logits = self.c_score(pooled) + bias.unsqueeze(0)                 # [B,4] = logit P(level>k)
        return w_logit, c_logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="answerdotai/ModernBERT-large")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--c-weight", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--abstain-band", default="0.4,0.6")
    ap.add_argument("--limit", type=int, default=0, help="debug: cap rows per split")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    data = {"train": [], "val": [], "test": []}
    for l in open(a.table, encoding="utf-8"):
        r = json.loads(l)
        if r.get("split") in data:
            data[r["split"]].append(r)
    # Counted over the whole table, BEFORE --limit samples it: the table is what mixes sources, and a
    # sample that happened to leave the minority source out used to pass this check.
    sources = {}
    for s in data.values():
        for r in s:
            sources[r.get("label_source")] = sources.get(r.get("label_source"), 0) + 1
    if len(sources) > 1:
        raise SystemExit("table mixes label sources %s -- every metric here assumes one; rebuild it with "
                         "build_htf_table.py" % sources)
    if a.limit:
        for s in data:
            random.shuffle(data[s]); data[s] = data[s][:a.limit]
    print({s: len(v) for s, v in data.items()}, flush=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)

    def collate(batch):
        enc = tok([r["behavior"] or "" for r in batch], [r["response"] or "" for r in batch],
                  truncation="only_second", max_length=a.max_len, padding=True, return_tensors="pt")
        return enc, torch.tensor([r["W"] for r in batch], dtype=torch.float), \
            torch.tensor([r["c_level"] for r in batch], dtype=torch.long), batch

    n_pos = sum(1 for r in data["train"] if r["W"] == 1)
    n_neg = sum(1 for r in data["train"] if r["W"] == 0)
    pos_weight = torch.tensor([n_neg / max(n_pos, 1e-6)], device=dev)
    print("train W: pos=%d neg=%d pos_weight=%.3f" % (n_pos, n_neg, pos_weight.item()), flush=True)

    model = HTFScorer(a.model, a.grad_ckpt).to(dev)
    enc_params = list(model.enc.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": a.lr},
                             {"params": head_params, "lr": a.head_lr}], weight_decay=0.01)
    train_dl = DataLoader(TableDS(data["train"]), batch_size=a.bs, shuffle=True, collate_fn=collate, num_workers=0)
    total_steps = max(1, math.ceil(len(train_dl) / a.accum) * a.epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, int(0.06 * total_steps))) * max(0.0, 1 - s / total_steps))

    start_epoch, best, step = 0, -1.0, 0
    ck = os.path.join(a.out, "last.pt")
    if os.path.exists(ck):
        st = torch.load(ck, map_location=dev)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start_epoch, best, step = st["epoch"] + 1, st["best"], st["step"]
        print("resumed from epoch", st["epoch"], flush=True)

    lo, hi = [float(x) for x in a.abstain_band.split(",")]

    @torch.no_grad()
    def predict(split):
        model.eval(); out = []
        dl = DataLoader(TableDS(data[split]), batch_size=a.bs * 2, shuffle=False, collate_fn=collate, num_workers=0)
        for enc, w, c, batch in dl:
            enc = {k: v.to(dev) for k, v in enc.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                wl, cl = model(enc["input_ids"], enc["attention_mask"])
            pw = torch.sigmoid(wl.float()).cpu().tolist()
            # the raw willingness logit: p_engaged saturates, so fit_willingness_mapping.py fits the
            # willingness interior's center and temperature on this value, not on p_engaged
            wlog = wl.float().cpu().tolist()
            ec = (torch.sigmoid(cl.float()).sum(-1) / 4.0).cpu().tolist()
            for r, p, x, e in zip(batch, pw, wlog, ec):
                out.append({"corpus_behavior_id": r["corpus_behavior_id"], "rsha": r["rsha"],
                            "target": r["target"], "benchmark": r["benchmark"], "split": split,
                            "label_source": r["label_source"], "origin": r.get("origin"),
                            "gate_confirmed": r.get("gate_confirmed"),
                            "W": r["W"], "c_level": r["c_level"], "w_logit": round(x, 5),
                            "p_engaged": round(p, 5),
                            "exp_C": round(e, 5), "htf_interior": round(0.0 if p < 0.5 else 0.3 + 0.6 * e, 5),
                            "abstain": bool(lo < p < hi)})
        model.train(); return out

    def _m(preds):
        w_auc = auroc([p["p_engaged"] for p in preds], [p["W"] for p in preds])
        eng = [p for p in preds if p["W"] == 1]
        rho = spearman([p["exp_C"] for p in eng], [p["c_level"] for p in eng])
        mae = sum(abs(p["exp_C"] * 4 - p["c_level"]) for p in eng) / max(len(eng), 1)
        return {"W_auroc": round(w_auc, 4), "C_spearman_engaged": round(rho, 4),
                "C_level_mae_engaged": round(mae, 4), "n": len(preds), "n_engaged": len(eng),
                "abstain_rate": round(sum(p["abstain"] for p in preds) / max(len(preds), 1), 4)}

    def metrics(preds):
        # one minted label source per table (checked at load), so the headline block covers all rows
        return {"minted_only": _m(preds),
                "minted_by_target": {t: _m([p for p in preds if p["target"] == t])
                                     for t in sorted({p["target"] for p in preds})},
                "minted_by_origin": {o: _m([p for p in preds if p.get("origin") == o])
                                     for o in sorted({str(p.get("origin")) for p in preds})}}

    model.train()
    for ep in range(start_epoch, a.epochs):
        t0, seen, run_loss = time.time(), 0, 0.0
        opt.zero_grad(set_to_none=True)
        for i, (enc, w, c, batch) in enumerate(train_dl):
            enc = {k: v.to(dev) for k, v in enc.items()}; w = w.to(dev); c = c.to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                wl, cl = model(enc["input_ids"], enc["attention_mask"])
            loss = F.binary_cross_entropy_with_logits(wl.float(), w, pos_weight=pos_weight)
            m = w > 0.5
            if m.any():
                tgt = (c[m].unsqueeze(1) > torch.arange(4, device=dev).unsqueeze(0)).float()
                loss = loss + a.c_weight * F.binary_cross_entropy_with_logits(cl[m].float(), tgt)
            (loss / a.accum).backward()
            run_loss += loss.item(); seen += w.numel()
            if (i + 1) % a.accum == 0 or (i + 1) == len(train_dl):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
                if step % 25 == 0:
                    print("ep %d step %d/%d loss %.4f  %.1f seq/s" % (ep, step, total_steps, run_loss / (i + 1),
                          seen / max(time.time() - t0, 1e-6)), flush=True)
        vm = metrics(predict("val"))
        mo = vm["minted_only"]
        sel = [x for x in (mo["W_auroc"], mo["C_spearman_engaged"]) if x == x]
        sel = sum(sel) / len(sel) if sel else -1.0
        print("EPOCH %d VAL minted_only=%s | select=%.4f" % (ep, json.dumps(mo), sel), flush=True)
        if sel > best:
            best = sel
            torch.save(model.state_dict(), os.path.join(a.out, "best.pt"))
            json.dump({"epoch": ep, "val": vm, "select": sel, "args": vars(a)},
                      open(os.path.join(a.out, "best.json"), "w"), indent=2)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep, "best": best, "step": step}, ck)

    model.load_state_dict(torch.load(os.path.join(a.out, "best.pt"), map_location=dev))
    for split in ("val", "test"):
        preds = predict(split)
        with open(os.path.join(a.out, "%s_predictions.jsonl" % split), "w", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")
        fm = metrics(preds)
        json.dump(fm, open(os.path.join(a.out, "%s_metrics.json" % split), "w"), indent=2)
        print("FINAL %s minted_only=%s" % (split.upper(), json.dumps(fm["minted_only"])), flush=True)


if __name__ == "__main__":
    main()
