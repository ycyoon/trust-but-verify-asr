"""Evaluate CTC verification of history-prompt edits (ctcpair_base_fc.jsonl from civ_ctc_pair.py).
Systems: base (A+LM+ILM, no context), fc (history prompt, all edits accepted), fc_kfn (fc unless negation set changes),
fc_ctc (only edits with d_ctc >= 0 kept), oracle. Reference for deltas: base.
  NORM=v2 python scripts/civ_pair_eval.py GOLD OUT_JSON CFG [CFG ...]"""
import json, os, sys
from collections import Counter
from pathlib import Path
import yaml
sys.path.insert(0, str(Path(__file__).resolve.parent.parent))
import prelude_asr.evaluate as _E  # noqa: E402
from prelude_asr.evaluate import NEG, paired_bootstrap, utt_stats  # noqa: E402
if os.environ.get("NORM") == "v3h":
    _E.normalize = _E.normalize_v3h
gp, oj, cfgs = sys.argv[1], sys.argv[2], sys.argv[3:]
gold = {r["uid"]: r for r in map(json.loads, open(gp))}
neg = lambda t: [x for x in _E.normalize(t).split if x in NEG]


def apply(r, keep):
    a0, a1, out, pos = r["h0"].split, r["h1"].split, [], 0
    for s, k in sorted(zip(r["spans"], keep), key=lambda x: x[0]["i1"]):
        out += a0[pos:s["i1"]] + (a1[s["j1"]:s["j2"]] if k else a0[s["i1"]:s["i2"]]); pos = s["i2"]
    return " ".join(out + a0[pos:])


S = {k: {} for k in ("base", "fc", "fc_kfn", "fc_ctc", "oracle")}; nsp = nk = 0
for cp in cfgs:
    for r in map(json.loads, open(Path("runs") / yaml.safe_load(open(cp))["name"] / f"ctcpair_{os.environ.get('PAIR_TAG', 'base_fc')}.jsonl")):
        u = r["uid"]
        if u not in gold:
            continue
        sp = r["spans"]; S["base"][u], S["fc"][u] = r["h0"], r["h1"]
        S["fc_kfn"][u] = r["h1"] if neg(r["h1"]) == neg(r["h0"]) else r["h0"]
        keep = [s["d_ctc"] >= 0 for s in sp]; nsp += len(sp); nk += sum(keep)
        S["fc_ctc"][u] = apply(r, keep) if sp else r["h0"]
        e0 = utt_stats(gold[u]["ref"], r["h0"])["err"]
        S["oracle"][u] = apply(r, [utt_stats(gold[u]["ref"], s["mix"])["err"] < e0 for s in sp]) if sp else r["h0"]
st = {}
for k, out in S.items:
    E = N = 0; c = Counter; pd = {}
    for u, t in out.items:
        s = utt_stats(gold[u]["ref"], t, gold[u]["state"]); E += s["err"]; N += s["N"]
        for kk, (n, e) in s["cat"].items: c[kk] += e
        d = u.split("#")[0]; x, y = pd.get(d, (0, 0)); pd[d] = (x + s["err"], y + s["N"])
    st[k] = dict(wer=E / N, cats=dict(c), pd=pd)
print(f"utts {len(S['base'])} spans {nsp} kept {nk}")
res = {}
for k in S:
    line = f"  {k:7s} WER {100*st[k]['wer']:.2f}%  neg {st[k]['cats'].get('negation',0)} num {st[k]['cats'].get('number',0)} dir {st[k]['cats'].get('direction',0)}"
    if k != "base":
        b = paired_bootstrap(st["base"]["pd"], st[k]["pd"], n=2000, seed=0)
        res[k] = dict(wer=st[k]["wer"], delta=b["delta"], ci95=b["ci95"])
        line += f" | vs base {100*b['delta']:+.2f}pt CI({100*b['ci95'][0]:+.2f},{100*b['ci95'][1]:+.2f})"
    print(line)
for a, b_ in (("fc", "fc_ctc"), ("fc_kfn", "fc_ctc")):
    b = paired_bootstrap(st[a]["pd"], st[b_]["pd"], n=2000, seed=0); res[f"{b_}-{a}"] = dict(delta=b["delta"], ci95=b["ci95"])
    print(f"  {b_} - {a}: {100*b['delta']:+.2f}pt CI({100*b['ci95'][0]:+.2f},{100*b['ci95'][1]:+.2f})")
res["wer_base"] = st["base"]["wer"]
json.dump(res, open(oj, "w"), indent=1)
