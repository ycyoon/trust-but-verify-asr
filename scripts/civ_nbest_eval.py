"""Baseline: CTC added to N-best rescoring instead of edit verification.
  rescore score = beam + w_lm * lm_norm - w_ilm * ilm_norm + gamma * ctc_norm   (ctc_norm = CTC log-lik / #labels)
Systems: fr_ctc (FcRp N-best), pool_ctc (Fc + FcRp N-best pooled), each with gamma chosen on dev.
Compared with h0 (= field fc of OUTPUTS) and with the CTC edit verifier (civ_ctc.jsonl).
  python scripts/civ_nbest_eval.py tune  DEVSPEC [DEVSPEC ...]             -> prints dev WER per gamma
  python scripts/civ_nbest_eval.py eval GAMMA_FR GAMMA_POOL GOLD OUTPUTS CFG [CFG ...]
DEVSPEC = GOLD:OUTPUTS:CFG,CFG,..   NORM env as elsewhere."""
import json, os, sys
from collections import Counter
from pathlib import Path
import yaml
sys.path.insert(0, str(Path(__file__).resolve.parent.parent))
import prelude_asr.evaluate as E  # noqa: E402
from prelude_asr.evaluate import normalize, paired_bootstrap, utt_stats  # noqa: E402
if os.environ.get("NORM") == "v3h":
    E.normalize = E.normalize_v3h
W = (0.1, 0.2)


def load(cfgs):
    D = {}
    for cp in cfgs:
        run = Path("runs") / yaml.safe_load(open(cp))["name"]
        ctc = {r["uid"]: r["ctc"] for r in map(json.loads, open(run / "ctc_nbest.jsonl"))}
        for src in ("Fc", "FcRp"):
            ilm = {r["uid"]: {normalize(c["text"]): c["ilm_norm"] for c in r["cands"]} for r in map(json.loads, open(run / f"ilm_{src}.jsonl"))}
            for r in map(json.loads, open(run / f"lmscore_{src}.jsonl")):
                u = r["uid"]
                D.setdefault(u, {})[src] = [(c["beam_score"] + W[0] * c["lm_norm"] - W[1] * ilm[u].get(normalize(c["text"]), 0.0),
                                             ctc[u][c["text"]][0] / max(ctc[u][c["text"]][1], 1), c["text"]) for c in r["cands"]]
    return D


def ctc_verify(cfgs):
    out = {}
    for cp in cfgs:
        run = Path("runs") / yaml.safe_load(open(cp))["name"]
        for r in map(json.loads, open(run / "civ_ctc.jsonl")):
            a0, a1, o, pos = r["h0"].split, r["h1"].split, [], 0
            for s in sorted(r["spans"], key=lambda s: s["i1"]):
                o += a0[pos:s["i1"]] + (a1[s["j1"]:s["j2"]] if s["d_ctc"] >= 0 else a0[s["i1"]:s["i2"]]); pos = s["i2"]
            out[r["uid"]] = " ".join(o + a0[pos:])
    return out


def pick(c, g):
    return max(c, key=lambda x: x[0] + g * x[1])[2] if c else ""


def systems(D, g_fr, g_pool):
    return ({u: pick(d.get("FcRp", []), g_fr) for u, d in D.items},
            {u: pick(d.get("FcRp", []) + d.get("Fc", []), g_pool) for u, d in D.items},
            {u: pick(d.get("Fc", []), g_pool) for u, d in D.items})


def stats(gold, out):
    E_ = N = 0; pd = {}; c = Counter
    for u, t in out.items:
        if u not in gold:
            continue
        s = utt_stats(gold[u]["ref"], t, gold[u]["state"]); E_ += s["err"]; N += s["N"]
        for kk, (n, e) in s["cat"].items: c[kk] += e
        d = u.split("#")[0]; x, y = pd.get(d, (0, 0)); pd[d] = (x + s["err"], y + s["N"])
    return E_ / N, pd, c


GRID = [0, 0.1, 0.2, 0.5, 1, 2, 5, 10]
if sys.argv[1] == "tune":
    for spec in sys.argv[2:]:
        g, o, cf = spec.split(":"); gold = {r["uid"]: r for r in map(json.loads, open(g))}
        D = load(cf.split(","))
        for gm in GRID:
            fr, pool, fco = systems(D, gm, gm)
            print(f"{Path(o).parts[1]:14s} gamma {gm:5} fr_ctc {100*stats(gold, fr)[0]:.2f}  pool_ctc {100*stats(gold, pool)[0]:.2f}  fc_ctc {100*stats(gold, fco)[0]:.2f}", flush=True)
    sys.exit
g_fr, g_pool, gp, op, cfgs = float(sys.argv[2]), float(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6:]
gold = {r["uid"]: r for r in map(json.loads, open(gp))}
outs = {r["uid"]: r for r in map(json.loads, open(op))}
D = load(cfgs); fr, pool, fco = systems(D, g_fr, g_pool); cv = ctc_verify(cfgs)
S = {"h0": {u: outs[u]["fc"] for u in D if u in outs}, "fc_ctc": fco, "fr_ctc": fr, "pool_ctc": pool, "ctc_verify": cv}
st = {k: stats(gold, v) for k, v in S.items}; R = {"wer_h0": st["h0"][0]}
for k in S:
    w, pd, c = st[k]; line = f"  {k:10s} WER {100*w:.2f}% neg {c.get('negation',0)} num {c.get('number',0)} dir {c.get('direction',0)}"
    if k != "h0":
        b = paired_bootstrap(st["h0"][1], pd, n=2000, seed=0)
        R[k] = dict(wer=w, delta=b["delta"], ci95=b["ci95"])
        line += f" | vs h0 {100*b['delta']:+.2f}pt CI({100*b['ci95'][0]:+.2f},{100*b['ci95'][1]:+.2f}) rel {100*(w-st['h0'][0])/st['h0'][0]:+.2f}%"
    print(line)
for a in ("fr_ctc", "pool_ctc"):
    b = paired_bootstrap(st[a][1], st["ctc_verify"][1], n=2000, seed=0)
    print(f"  ctc_verify - {a}: {100*b['delta']:+.2f}pt CI({100*b['ci95'][0]:+.2f},{100*b['ci95'][1]:+.2f})"); R[f"ctc_verify-{a}"] = dict(delta=b["delta"], ci95=b["ci95"])
if os.environ.get("DUMP"):  # h0 vs pooled CTC rescoring, for span verification with civ_ctc_pair.py (PAIR_TAG=pool)
    with open(os.environ["DUMP"], "w") as f:
        for u in S["h0"]:
            f.write(json.dumps(dict(uid=u, base=S["h0"][u], fc=pool[u])) + "\n")
if os.environ.get("OUT"):
    json.dump(R, open(os.environ["OUT"], "w"), indent=1)
