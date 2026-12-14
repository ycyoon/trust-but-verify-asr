"""Holm-corrected paired dialogue-bootstrap tests for the main comparisons (inputs: runs/civ/pd_<set>.json from civ_ablate PD=).
Two-sided p from B = 10,000 dialogue resamples: p = min(1, 2 * min(#(d>=0)+1, #(d<=0)+1) / (B+1)).
Families: 'test' = 4 test sets x 3 comparisons; 'all' = 11 settings x 3 comparisons.
  python3 scripts/holm_tests.py OUT_MD"""
import json, sys
import numpy as np
S = [("B", "large-v3", "SpokenWOZ test"), ("P", "large-v3", "AppTek A"), ("R", "large-v3", "AppTek B"), ("H", "large-v3", "HVB"),
     ("D", "large-v3", "SpokenWOZ dev"), ("MD", "medium.en", "SpokenWOZ dev"), ("MH", "medium.en", "HVB"),
     ("TD", "turbo", "SpokenWOZ dev"), ("TH", "turbo", "HVB"), ("OD", "OWSM v3.1", "SpokenWOZ dev"), ("OH", "OWSM v3.1", "HVB")]
C = [("ctc", "fc", "CTC verif. − h0"), ("ctc", "kfn", "CTC verif. − KFn"), ("ctc", "civ_ac", "CTC verif. − self-verif.")]
B = 10000


def test(pa, pb, seed=0):
    ids = sorted(pa); ea = np.array([pa[i][0] for i in ids], float); eb = np.array([pb[i][0] for i in ids], float)
    nw = np.array([pa[i][1] for i in ids], float); rng = np.random.default_rng(seed)
    k = rng.integers(0, len(ids), (B, len(ids)))
    d = (eb[k].sum(1) - ea[k].sum(1)) / nw[k].sum(1)
    p = min(1.0, 2 * min(((d >= 0).sum + 1), ((d <= 0).sum + 1)) / (B + 1))
    return (eb.sum - ea.sum) / nw.sum, np.percentile(d, [2.5, 97.5]), p


def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (m - r) * ps[i])); adj[i] = run
    return adj


rows = []
for k, asr, st in S:
    pd = json.load(open(f"runs/civ/pd_{k}.json"))
    for a, b, lab in C:
        d, ci, p = test(pd[b], pd[a]); rows.append(dict(k=k, asr=asr, set=st, cmp=lab, d=d, ci=ci, p=p, test=k in ("B", "P", "R", "H")))
pt = holm(np.array([r["p"] for r in rows if r["test"]])); pa = holm(np.array([r["p"] for r in rows]))
j = 0
for i, r in enumerate(rows):
    r["holm_all"] = pa[i]
    if r["test"]:
        r["holm_test"] = pt[j]; j += 1
f = lambda x: "<0.001" if x < 0.001 else f"{x:.3f}"
L = ["| ASR | Set | Comparison | Δ (pt) | 95% CI | p | Holm p (test family, m=12) | Holm p (all, m=33) |", "|---|---|---|---|---|---|---|---|"]
for r in rows:
    L.append(f"| {r['asr']} | {r['set']} | {r['cmp']} | {100*r['d']:+.2f} | [{100*r['ci'][0]:+.2f}, {100*r['ci'][1]:+.2f}] | {f(r['p'])} | "
             f"{f(r['holm_test']) if r['test'] else '–'} | {f(r['holm_all'])} |")
n_t = sum(r["holm_test"] < 0.05 for r in rows if r["test"]); n_a = sum(r["holm_all"] < 0.05 for r in rows)
L.append(f"\nSignificant after Holm (α = 0.05): test family {n_t}/12, all settings {n_a}/33. Minimum attainable p = {2/(B+1):.4f}.")
open(sys.argv[1], "w").write("\n".join(L) + "\n"); print("\n".join(L))
