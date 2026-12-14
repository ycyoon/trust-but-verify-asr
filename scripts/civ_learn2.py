"""Learned edit verifier v2 (features incl. the external CTC judge). Fit on dev-type data only (SpokenWOZ swozT + dev).
  python scripts/civ_learn2.py OUT_JSON GOLD:CFG,CFG [GOLD:CFG,...]
Label: +1 if h_mix has fewer word errors than h0, 0 if more (ties left out)."""
import json, re, sys
from pathlib import Path
import numpy as np, yaml
sys.path.insert(0, str(Path(__file__).resolve.parent.parent))
import prelude_asr.evaluate as E  # noqa: E402

FEATS = ["d_ctc", "d_ctc_tok", "d_nc", "d_ilm", "d_ac", "n_new", "n_old", "num", "neg", "fmt"]
canon = lambda t: re.sub("[^a-z0-9]", "", E.normalize_v3h(t).lower)


def feat(s):
    s = dict(s, d_ac=s["d_nc"] - s["d_ilm"], fmt=float(canon(s["old"]) == canon(s["new"])))
    return [float(s[f]) for f in FEATS]


if __name__ == "__main__":
    X, y = [], []
    for spec in sys.argv[2:]:
        g, cfgs = spec.split(":"); gold = {r["uid"]: r for r in map(json.loads, open(g))}
        for cp in cfgs.split(","):
            name = yaml.safe_load(open(cp))["name"]
            for r in map(json.loads, open(Path("runs") / name / "civ_ctc.jsonl")):
                if r["uid"] not in gold:
                    continue
                e0 = E.utt_stats(gold[r["uid"]]["ref"], r["h0"])["err"]
                for s in r["spans"]:
                    e1 = E.utt_stats(gold[r["uid"]]["ref"], s["mix"])["err"]
                    if e1 != e0:
                        X.append(feat(s)); y.append(float(e1 < e0))
    X, y = np.array(X), np.array(y); mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = np.c_[(X - mu) / sd, np.ones(len(X))]; w = np.zeros(Z.shape[1])
    for _ in range(3000):
        p = 1 / (1 + np.exp(-Z @ w)); w -= 0.1 * (Z.T @ (p - y) / len(y) + 1e-3 * np.r_[w[:-1], 0])
    acc = ((1 / (1 + np.exp(-Z @ w)) >= 0.5) == (y == 1)).mean
    print(f"edits {len(y)} pos {int(y.sum)} train acc {acc:.3f}")
    for f, v in zip(FEATS, w[:-1]):
        print(f"  {f:10s} {v:+.3f}")
    json.dump(dict(feats=FEATS, mu=mu.tolist, sd=sd.tolist, w=w.tolist), open(sys.argv[1], "w"), indent=1)
