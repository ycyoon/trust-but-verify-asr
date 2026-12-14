"""Track B: prediction increment. [FcRp+LM+ILM+KF] vs [Fc+LM+ILM+NF] (criteria in ).
KF = key-token fallback: if numbers/negation words of the prediction system differ from the comparator's
output, use the comparator's output. All weights fixed (lambda_LM, mu_ILM): A (0.2,0.2), Fc/FcRp (0.1,0.2).
  python scripts/eval_trackB.py OUT_DIR A_NAME CFG [CFG ...]     (A_NAME = A0 for sim runs, A for confB)"""
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve.parent.parent))
from prelude_asr.data import load_gold  # noqa: E402
from prelude_asr.evaluate import NEG, is_num, normalize, paired_bootstrap, utt_stats  # noqa: E402
from prelude_asr.numguard import fallback  # noqa: E402
import os  # noqa: E402
import prelude_asr.evaluate as _E  # noqa: E402
NORM = os.environ.get("NORM", "v2")  # v3h: HVB scoring normalization (scoring only; KF/NF keep v2 normalize)
if NORM == "v3h":
    _E.normalize = _E.normalize_v3h

W_A, W_C = (0.2, 0.2), (0.1, 0.2)


def load(run, src):
    lm = {r["uid"]: r for r in map(json.loads, open(run / f"lmscore_{src}.jsonl"))}
    ilm = {r["uid"]: {normalize(c["text"]): c["ilm_norm"] for c in r["cands"]} for r in map(json.loads, open(run / f"ilm_{src}.jsonl"))}
    return {u: [(c["beam_score"], c["lm_norm"], ilm[u][normalize(c["text"])], c["text"]) for c in r["cands"]] for u, r in lm.items}


def pick(c, w):
    return max(c, key=lambda x: x[0] + w[0] * x[1] - w[1] * x[2])[3]


def key_tokens(t):
    return [w for w in normalize(t).split if is_num(w) or w in NEG]


out = Path(sys.argv[1]); (out / "eval").mkdir(parents=True, exist_ok=True)
a_name = sys.argv[2]
rows, gold = [], {}
for cfg_path in sys.argv[3:]:
    cfg = yaml.safe_load(open(cfg_path)); run = Path("runs") / cfg["name"]
    gold.update(load_gold(cfg["data"]["gold"]))
    A, Fc, FR = load(run, a_name), load(run, "Fc"), load(run, "FcRp")
    for u in Fc:
        if u not in gold:  # HVB: unscored turns (<unk>/[unintelligible] or empty reference) are absent from gold
            continue
        base = pick(A[u], W_A)
        fc = fallback(pick(Fc[u], W_C), base)[0]
        fr = pick(FR[u], W_C)
        kf = fr if key_tokens(fr) == key_tokens(fc) else fc
        rows.append(dict(uid=u, base=base, fc=fc, fr=fr, kf=kf, kf_fallback=kf != fr))

names = {"A+LM+ILM": "base", "Fc+LM+ILM+NF": "fc", "FcRp+LM+ILM": "fr", "FcRp+LM+ILM+KF": "kf"}
st = {}
for n, k in names.items:
    E = N = 0; c = Counter; pd = {}; fl = [0, 0]
    for r in rows:
        g = gold[r["uid"]]; s = utt_stats(g["ref"], r[k], g["state"]); ec = utt_stats(g["ref"], r["fc"], g["state"])["err"]
        E += s["err"]; N += s["N"]
        for kk, (nn, e) in s["cat"].items: c[kk] += e
        fl[0] += ec == 0 and s["err"] > 0; fl[1] += ec > 0 and s["err"] == 0
        d = r["uid"].split("#")[0]; x, y = pd.get(d, (0, 0)); pd[d] = (x + s["err"], y + s["N"])
    st[n] = dict(wer=E / N, cats=c, flips_vs_fc=fl, pd=pd)
nnd = lambda s: sum(s["cats"].get(x, 0) for x in ("negation", "number", "direction"))
comp, prim = st["Fc+LM+ILM+NF"], st["FcRp+LM+ILM+KF"]
b = paired_bootstrap(comp["pd"], prim["pd"], n=2000, seed=0)
rel = (prim["wer"] - comp["wer"]) / comp["wer"]
crit = {"rel_<=-1%": rel <= -0.01, "flips_vs_fc_ok": prim["flips_vs_fc"][0] <= prim["flips_vs_fc"][1],
        "nnd_not_up": nnd(prim) <= nnd(comp), "ci_excludes_0": b["ci95"][1] < 0}
print(f"utts {len(rows)} dialogs {len(comp['pd'])} | KF fallbacks {sum(r['kf_fallback'] for r in rows)}")
for n, s in st.items:
    c = s["cats"]
    print(f"  {n:16s} WER {s['wer']:.4f} flips_vs_Fc {s['flips_vs_fc']} neg {c.get('negation',0)} num {c.get('number',0)} dir {c.get('direction',0)} pn {c.get('proper_noun',0)}")
fr_b = paired_bootstrap(comp["pd"], st["FcRp+LM+ILM"]["pd"], seed=0)
base_b = paired_bootstrap(st["A+LM+ILM"]["pd"], prim["pd"], seed=0)
print(f"PRIMARY FcRp+LM+ILM+KF - Fc+LM+ILM+NF: {b['delta']:+.4f} CI({b['ci95'][0]:+.4f},{b['ci95'][1]:+.4f}) rel {100*rel:+.2f}% nnd {nnd(prim)} vs {nnd(comp)} -> {crit} CONFIRMED={all(crit.values)}")
print(f"  descr FcRp+LM+ILM (no KF) - Fc+LM+ILM+NF: {fr_b['delta']:+.4f} CI({fr_b['ci95'][0]:+.4f},{fr_b['ci95'][1]:+.4f})")
print(f"  descr FcRp+LM+ILM+KF - A+LM+ILM: {base_b['delta']:+.4f} CI({base_b['ci95'][0]:+.4f},{base_b['ci95'][1]:+.4f})")
json.dump(dict(criteria=crit, confirmed=all(crit.values), rel=rel, delta=b["delta"], ci95=b["ci95"],
               systems={n: {k: (dict(v) if k == "cats" else v) for k, v in s.items if k != "pd"} for n, s in st.items}),
          open(out / "eval" / ("trackB.json" if NORM == "v2" else f"trackB_{NORM}.json"), "w"), indent=1, default=str)
with open(out / "eval" / ("trackB_outputs.jsonl" if NORM == "v2" else f"trackB_outputs_{NORM}.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
