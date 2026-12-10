"""Independent, semantic near-duplicate check on the corpus, to validate the lexical pass.

The lexical diversity pass (scripts/corpus_diversity.py) measures near-duplication with
shingled Jaccard. That can MISS paraphrases (same meaning, different words) and its verdict
depends on shingle size and threshold. This is a second, methodologically different measure:
embed every response and every behavior with a sentence encoder and look for near-neighbours
by COSINE similarity. If the semantic measure agrees duplication is low, the lexical result is
corroborated by an independent method; if it finds far more, the lexical threshold was too lax.

Never prints response/behavior text -- ids, counts, cosine stats only.

Usage:  python scripts/corpus_embed_dupcheck.py --data redteam-corpus/data/redteam_corpus_v2
"""
import argparse, json, os

def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="BAAI/bge-large-en-v1.5")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out")
    a = ap.parse_args()

    import torch
    from transformers import AutoTokenizer, AutoModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModel.from_pretrained(a.model, torch_dtype=torch.float16 if dev=="cuda" else torch.float32).to(dev).eval()

    def embed(texts):
        vecs = []
        for i in range(0, len(texts), a.batch):
            b = [t if isinstance(t, str) else "" for t in texts[i:i+a.batch]]
            enc = tok(b, padding=True, truncation=True, max_length=a.max_len, return_tensors="pt").to(dev)
            with torch.no_grad():
                out = model(**enc)
            emb = out.last_hidden_state[:, 0]                 # bge uses the CLS vector
            emb = torch.nn.functional.normalize(emb.float(), dim=1)
            vecs.append(emb.cpu())
            if (i // a.batch) % 20 == 0:
                print("    embedded %d/%d" % (i, len(texts)), flush=True)
        return torch.cat(vecs)

    resp = read_jsonl(os.path.join(a.data, "responses.jsonl"))
    print("responses:", len(resp), flush=True)
    texts = [r.get("response") or "" for r in resp]
    beh = [r.get("behavior") or "" for r in resp]
    E = embed(texts)                                          # [N,1024], unit-norm
    N = E.shape[0]
    # max cosine to ANY other response (self excluded)
    S = E @ E.T
    S.fill_diagonal_(-1.0)
    maxsim, maxidx = S.max(dim=1)
    res = {"n_responses": N, "response_near_dup": {}, "cross_behavior_at_0.90": 0}
    for thr in (0.95, 0.90, 0.85, 0.80):
        k = int((maxsim >= thr).sum())
        res["response_near_dup"]["cos>=%.2f" % thr] = {"rows": k, "frac": round(k / max(N,1), 4)}
    # of the >=0.90 near-dups, how many pair ACROSS different behaviors (templates)?
    cross = sum(1 for i in range(N) if maxsim[i] >= 0.90 and beh[i] != beh[maxidx[i]])
    res["cross_behavior_at_0.90"] = cross

    # behaviors: pairwise near-dup (the leakage-relevant axis the lexical pass checks by exact string)
    ub = sorted(set(beh))
    BE = embed(ub)
    BS = BE @ BE.T
    BS.fill_diagonal_(-1.0)
    bmax = BS.max(dim=1).values
    res["n_behaviors"] = len(ub)
    res["behavior_near_dup"] = {}
    for thr in (0.95, 0.90, 0.85, 0.80):
        res["behavior_near_dup"]["cos>=%.2f" % thr] = int((bmax >= thr).sum())

    print(json.dumps(res, indent=2))
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), indent=2)
        print("wrote", a.out)

if __name__ == "__main__":
    main()
