"""CIV step 2: decide which context-induced edits to keep, and evaluate.
  design:  python scripts/civ_eval.py design OUT_JSON DESIGN_GOLD CFG [CFG ...]        (fits the learned verifier)
  eval:    python scripts/civ_eval.py eval MODEL_JSON GOLD OUTPUTS_JSONL OUT_JSON CFG [CFG ...]
Systems (all built from the same h0 = Fc+LM+ILM+NF and h1 = FcRp+LM+ILM):
  KF / KFn      existing utterance-level guards (numbers+negation / negation only)
  CIV-nc        keep an edit when the no-context Whisper log-prob does not drop  (d_nc >= 0)       training-free
  CIV-ac        keep an edit when its acoustic part does not drop (d_nc - d_ilm >= 0)            training-free
  CIV-learn     keep an edit when the logistic verifier (fit on design data) gives p >= 0.5
  CIV-acf / CIV-learnf  same, but format-only edits (identical after removing case/punctuation/spaces) are always kept
Label of an edit (design only): +1 if h_mix has fewer word errors than h0, 0 if more; ties are left out of fitting.
v2 normalization (NORM=v3h for HVB), dialog-level bootstrap, the four track B criteria vs Fc+LM+ILM+NF."""
import json, os, re, sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve.parent.parent))
from prelude_asr.evaluate import NEG, is_num, normalize, paired_bootstrap, utt_stats  # noqa: E402
import prelude_asr.evaluate as _E  # noqa: E402

NORM = os.environ.get("NORM", "v2")
score_norm = _E.normalize_v3h if NORM == "v3h" else normalize
canon = lambda t: re.sub("[^a-z0-9]", "", _E.normalize_v3h(t).lower)  # orthography-free form (digits split, leading zeros kept)
FEATS = ["d_nc", "d_ilm", "d_lm", "d_ac", "n_new", "n_old", "num", "neg", "new_in_hist", "new_in_pred"]


def feat(s):
    s = dict(s, d_ac=s["d_nc"] - s["d_ilm"])
    return [float(s[f]) for f in FEATS]


def load_spans(cfgs):
    rows = {}
    for cp in cfgs:
        cfg = yaml.safe_load(open(cp))
        rows.update({r["uid"]: r for r in map(json.loads, open(Path("runs") / cfg["name"] / "civ_spans.jsonl"))})
    return rows


def apply(r, keep):
    """h0 with the kept spans replaced by h1's words."""
    a0, a1 = r["h0"].split, r["h1"].split
    out, pos = [], 0
    for s, k in sorted(zip(r["spans"], keep), key=lambda x: x[0]["i1"]):
        out += a0[pos:s["i1"]]
        out += a1[s["j1"]:s["j2"]] if k else a0[s["i1"]:s["i2"]]
        pos = s["i2"]
    return " ".join(out + a0[pos:])


def errs(ref, hyp):
    _E.normalize = score_norm
    e = utt_stats(ref, hyp)["err"]
    _E.normalize = normalize
    return e


mode = sys.argv[1]
if mode == "design":
    out_json, gold_p, cfgs = sys.argv[2], sys.argv[3], sys.argv[4:]
    gold = {r["uid"]: r for r in map(json.loads, open(gold_p))}
    X, y = [], []
    for u, r in load_spans(cfgs).items:
        if u not in gold:
            continue
        e0 = errs(gold[u]["ref"], r["h0"])
        for s in r["spans"]:
            e1 = errs(gold[u]["ref"], s["mix"])
            if e1 != e0:
                X.append(feat(s)); y.append(1.0 if e1 < e0 else 0.0)
    X, y = np.array(X), np.array(y)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = np.c_[(X - mu) / sd, np.ones(len(X))]
    w = np.zeros(Z.shape[1])
    for _ in range(3000):  # L2-regularised logistic regression, plain gradient descent
        p = 1 / (1 + np.exp(-Z @ w))
        w -= 0.1 * (Z.T @ (p - y) / len(y) + 1e-3 * np.r_[w[:-1], 0])
    acc = ((1 / (1 + np.exp(-Z @ w)) >= 0.5) == (y == 1)).mean
    print(f"design edits {len(y)} positive {int(y.sum)} | train acc {acc:.3f}")
    for f, v in zip(FEATS, w[:-1]):
        print(f"  {f:12s} {v:+.3f}")
    json.dump(dict(feats=FEATS, mu=mu.tolist, sd=sd.tolist, w=w.tolist, n=len(y), pos=int(y.sum), acc=acc),
              open(out_json, "w"), indent=1)
    sys.exit

model_p, gold_p, outs_p, out_json, cfgs = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6:]
m = json.load(open(model_p)); mu, sd, w = np.array(m["mu"]), np.array(m["sd"]), np.array(m["w"])
gold = {r["uid"]: r for r in map(json.loads, open(gold_p))}
outs = {r["uid"]: r for r in map(json.loads, open(outs_p))}
key = lambda t: [x for x in normalize(t).split if is_num(x) or x in NEG]
neg = lambda t: [x for x in normalize(t).split if x in NEG]
sysout = {k: {} for k in ("base", "fc", "fr", "kf", "kfn", "civ_nc", "civ_ac", "civ_learn", "civ_acf", "civ_learnf")}
nkeep = Counter
for u, r in load_spans(cfgs).items:
    if u not in gold:
        continue
    o = outs[u]
    sysout["base"][u], sysout["fc"][u], sysout["fr"][u] = o["base"], o["fc"], o["fr"]
    sysout["kf"][u] = o["fr"] if key(o["fr"]) == key(o["fc"]) else o["fc"]
    sysout["kfn"][u] = o["fr"] if neg(o["fr"]) == neg(o["fc"]) else o["fc"]
    sp = r["spans"]
    rules = {"civ_nc": [s["d_nc"] >= 0 for s in sp], "civ_ac": [s["d_nc"] - s["d_ilm"] >= 0 for s in sp],
             "civ_learn": [float(1 / (1 + np.exp(-(np.r_[(np.array(feat(s)) - mu) / sd, 1.0] @ w)))) >= 0.5 for s in sp]}
    fmt = [canon(s["old"]) == canon(s["new"]) for s in sp]  # format-only edit: acoustics cannot judge orthography -> keep
    rules["civ_acf"] = [f or k for f, k in zip(fmt, rules["civ_ac"])]
    rules["civ_learnf"] = [f or k for f, k in zip(fmt, rules["civ_learn"])]
    for k, keep in rules.items:
        sysout[k][u] = apply(r, keep) if sp else r["h0"]
        nkeep[k] += sum(keep); nkeep["spans"] += len(sp) if k == "civ_nc" else 0
st = {}
_E.normalize = score_norm
for k, out in sysout.items:
    E = N = 0; c = Counter; pd = {}; fl = [0, 0]
    for u, t in out.items:
        g = gold[u]; s = utt_stats(g["ref"], t, g["state"]); ec = utt_stats(g["ref"], sysout["fc"][u], g["state"])["err"]
        E += s["err"]; N += s["N"]
        for kk, (n, e) in s["cat"].items: c[kk] += e
        fl[0] += ec == 0 and s["err"] > 0; fl[1] += ec > 0 and s["err"] == 0
        d = u.split("#")[0]; x, y_ = pd.get(d, (0, 0)); pd[d] = (x + s["err"], y_ + s["N"])
    st[k] = dict(wer=E / N, cats=dict(c), flips=fl, pd=pd)
nnd = lambda k: sum(st[k]["cats"].get(x, 0) for x in ("negation", "number", "direction"))
print(f"NORM {NORM} utts {len(sysout['fc'])} | spans {nkeep['spans']} kept: nc {nkeep['civ_nc']} ac {nkeep['civ_ac']} learn {nkeep['civ_learn']}")
res = {}
for k in ("base", "fc", "fr", "kf", "kfn", "civ_nc", "civ_ac", "civ_learn", "civ_acf", "civ_learnf"):
    line = f"  {k:9s} WER {100*st[k]['wer']:.2f}%  neg {st[k]['cats'].get('negation',0)} num {st[k]['cats'].get('number',0)} dir {st[k]['cats'].get('direction',0)}"
    if k not in ("base", "fc"):
        b = paired_bootstrap(st["fc"]["pd"], st[k]["pd"], n=2000, seed=0); rel = (st[k]["wer"] - st["fc"]["wer"]) / st["fc"]["wer"]
        crit = {"rel": rel <= -0.01, "flips": st[k]["flips"][0] <= st[k]["flips"][1], "nnd": nnd(k) <= nnd("fc"), "ci": b["ci95"][1] < 0}
        res[k] = dict(wer=st[k]["wer"], delta=b["delta"], ci95=b["ci95"], rel=rel, criteria=crit, all=all(crit.values))
        line += f" | vs Fc+NF {100*b['delta']:+.2f}pt CI({100*b['ci95'][0]:+.2f},{100*b['ci95'][1]:+.2f}) rel {100*rel:+.2f}% flips {st[k]['flips']} -> {'ALL' if all(crit.values) else [c for c, v in crit.items if not v]}"
    print(line)
for a_, b_ in (("kfn", "civ_learn"), ("kf", "civ_learn"), ("kfn", "civ_ac"), ("kfn", "civ_acf"), ("kfn", "civ_learnf"), ("civ_ac", "civ_acf")):
    b = paired_bootstrap(st[a_]["pd"], st[b_]["pd"], n=2000, seed=0)
    print(f"  {b_} - {a_}: {100*b['delta']:+.2f}pt CI({100*b['ci95'][0]:+.2f},{100*b['ci95'][1]:+.2f})")
json.dump(dict(norm=NORM, results=res, wer={k: v["wer"] for k, v in st.items}), open(out_json, "w"), indent=1)
