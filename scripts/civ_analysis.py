"""Edit-level analyses of CTC verification over the eleven settings (CPU only).
  python3 scripts/civ_analysis.py build      -> runs/civ/edits_<set>.jsonl   (one row per candidate edit, with error change)
  python3 scripts/civ_analysis.py report     -> runs/civ/analysis.json + docs/civ_analysis.md
Analyses: decision threshold sweep (exact WER), edit types, decision accuracy by |score| and by turn duration,
edit-level AUC of all verification scores, AppTek accents."""
import json, os, re, sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve.parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
import prelude_asr.evaluate as E  # noqa: E402
NORM_V2 = E.normalize

# set key -> (ASR, corpus label, gold/inference manifest, normalisation, run prefix, trackB outputs, dev?)
SETS = {
    "B": ("large-v3", "SpokenWOZ test", "swoz_test", "v2", "swozB", "trackB_outputs.jsonl", False),
    "P": ("large-v3", "AppTek A", "apptek", "v2", "apC", "trackB_outputs.jsonl", False),
    "R": ("large-v3", "AppTek B", "apptek_res", "v2", "apR", "trackB_outputs.jsonl", False),
    "H": ("large-v3", "HVB", "hvb", "v3h", "hvbL", "trackB_outputs.jsonl", False),
    "D": ("large-v3", "SpokenWOZ dev", "swoz_dev", "v2", "swozD", "trackB_outputs.jsonl", True),
    "MD": ("medium.en", "SpokenWOZ dev", "swoz_dev", "v2", "swozDm", "trackB_outputs.jsonl", True),
    "MH": ("medium.en", "HVB", "hvb", "v3h", "hvbM", "trackB_outputs.jsonl", False),
    "TD": ("turbo", "SpokenWOZ dev", "swoz_dev", "v2", "tvD", "trackB_outputs.jsonl", True),
    "TH": ("turbo", "HVB", "hvb", "v3h", "tvH", "trackB_outputs_v3h.jsonl", False),
    "OD": ("OWSM v3.1", "SpokenWOZ dev", "swoz_dev", "v2", "owD2", "trackB_outputs.jsonl", True),
    "OH": ("OWSM v3.1", "HVB", "hvb", "v3h", "owH2", "trackB_outputs_v3h.jsonl", False),
}
TAUS = [-8, -4, -2, -1, -0.5, 0, 0.5, 1, 2, 4, 8]
FUNC = set("a an the to of in on at for and or but is are was were be been am i you he she it we they me my your "
           "this that these those uh um oh so do does did have has had will would can could just yeah yes okay ok "
           "like with from by as if then there here what".split)
canon = lambda t: re.sub("[^a-z0-9]", "", E.normalize_v3h(t).lower)


def nwords(t):
    return NORM_V2(t).split


def etype(s):
    old, new = nwords(s["old"]), nwords(s["new"])
    if canon(s["old"]) == canon(s["new"]):
        return "format only"
    if any(E.is_num(w) for w in old + new) or re.search(r"\d", s["old"] + s["new"]):
        return "number"
    if any(w in E.NEG for w in old + new):
        return "negation"
    if not new:
        return "deletion"
    if not old:
        return "insertion"
    if all(w in FUNC for w in old + new):
        return "function-word substitution"
    return "content-word substitution"


def build_one(k):
    asr, corp, man, norm, pre, outs, dev = SETS[k]
    sc = E.normalize_v3h if norm == "v3h" else NORM_V2
    E.normalize = sc
    gold = {r["uid"]: r for r in map(json.loads, open(f"manifests/{man}.gold.jsonl"))}
    meta = {r["uid"]: r for r in map(json.loads, open(f"manifests/{man}.inference.jsonl")) if r.get("role") == "user"}
    mms = {}
    for c in range(4):
        p = Path(f"runs/{pre}_c{c}/civ_ctc_mms.jsonl")
        if p.exists:
            for r in map(json.loads, open(p)):
                mms[r["uid"]] = [s.get("d_ctc") for s in r["spans"]]
    utts, rows = [], []
    for c in range(4):
        for r in map(json.loads, open(f"runs/{pre}_c{c}/civ_ctc.jsonl")):
            u = r["uid"]
            if u not in gold:
                continue
            ref = gold[u]["ref"]
            e0 = E.utt_stats(ref, r["h0"])["err"]
            m = meta.get(u, {}); a = m.get("audio", {})
            dur = (a.get("end_s", 0) - a.get("start_s", 0)) if a else None
            ed = []
            for i, s in enumerate(r["spans"]):
                de = E.utt_stats(ref, s["mix"])["err"] - e0
                row = dict(set=k, uid=u, old=s["old"], new=s["new"], type=etype(s), de=de, d_ctc=s.get("d_ctc"),
                           d_mms=(mms.get(u) or [None] * 99)[i], d_ac=s["d_nc"] - s["d_ilm"], d_lm=s["d_lm"],
                           new_in_pred=s["new_in_pred"], new_in_hist=s["new_in_hist"], n_old=s["n_old"], n_new=s["n_new"],
                           dur=dur, accent=m.get("accent"))
                rows.append(row); ed.append(i)
            utts.append(dict(uid=u, ref=ref, h0=r["h0"], h1=r["h1"], spans=r["spans"], e0=e0, N=len(sc(ref).split),
                             accent=m.get("accent"), dur=dur))
    with open(f"runs/civ/edits_{k}.jsonl", "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    # exact WER per threshold (and per accent at tau=0 for the AppTek sets)
    def apply(r, keep):
        a0, a1 = r["h0"].split, r["h1"].split; out, pos = [], 0
        for s, kk in sorted(zip(r["spans"], keep), key=lambda x: x[0]["i1"]):
            out += a0[pos:s["i1"]]; out += a1[s["j1"]:s["j2"]] if kk else a0[s["i1"]:s["i2"]]; pos = s["i2"]
        return " ".join(out + a0[pos:])
    N = sum(x["N"] for x in utts); E0 = sum(x["e0"] for x in utts)
    sweep = {}
    for tau in TAUS + ["all", "none"]:
        Et = 0
        for x in utts:
            if not x["spans"]:
                Et += x["e0"]; continue
            keep = [True] * len(x["spans"]) if tau == "all" else [False] * len(x["spans"]) if tau == "none" else \
                [s.get("d_ctc", -1e9) >= tau for s in x["spans"]]
            Et += x["e0"] if not any(keep) else E.utt_stats(x["ref"], apply(x, keep))["err"]
        sweep[str(tau)] = Et / N
    acc = {}
    if k in ("P", "R"):
        by = defaultdict(lambda: [0, 0, 0, 0])
        for x in utts:
            b = by[x["accent"]]; b[0] += x["e0"]; b[1] += x["N"]
            b[2] += x["e0"] if not x["spans"] else E.utt_stats(x["ref"], apply(x, [s.get("d_ctc", -1e9) >= 0 for s in x["spans"]]))["err"]
            b[3] += 1
        acc = {a: dict(h0=v[0] / v[1], ctc=v[2] / v[1], words=v[1], turns=v[3]) for a, v in by.items}
    return k, dict(N=N, h0=E0 / N, sweep=sweep, accents=acc, n_utts=len(utts), n_edited=sum(1 for x in utts if x["spans"]))


def auc(pos, neg):
    s = np.r_[pos, neg]; r = s.argsort.argsort.astype(float) + 1
    # average ranks for ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r); r = (sums / cnt)[inv]
    return (r[:len(pos)].sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def report:
    S = json.load(open("runs/civ/analysis_sweep.json"))
    rows = [json.loads(l) for k in SETS for l in open(f"runs/civ/edits_{k}.jsonl")]
    out = dict(sweep=S)
    # AUC per setting
    out["auc"] = {}
    for k in SETS:
        R = [r for r in rows if r["set"] == k and r["de"] != 0]
        a = {}
        for f in ("d_ctc", "d_mms", "d_ac", "d_lm"):
            V = [r for r in R if r[f] is not None]
            if V:
                a[f] = auc(np.array([r[f] for r in V if r["de"] < 0]), np.array([r[f] for r in V if r["de"] > 0]))
        a["n"] = len(R); a["helpful"] = sum(r["de"] < 0 for r in R)
        out["auc"][k] = a
    # edit types per corpus group
    grp = {"SpokenWOZ (all ASR)": ("B", "D", "MD", "TD", "OD"), "AppTek (A+B)": ("P", "R"), "HVB (all ASR)": ("H", "MH", "TH", "OH")}
    out["types"] = {}
    for g, ks in grp.items:
        T = defaultdict(list)
        for r in rows:
            if r["set"] in ks:
                T[r["type"]].append(r); T["all"].append(r)
        out["types"][g] = {t: dict(n=len(v), helpful=sum(r["de"] < 0 for r in v), harmful=sum(r["de"] > 0 for r in v),
                                   keep=sum(r["d_ctc"] >= 0 for r in v),
                                   keep_help=sum(r["d_ctc"] >= 0 and r["de"] < 0 for r in v),
                                   keep_harm=sum(r["d_ctc"] >= 0 and r["de"] > 0 for r in v),
                                   gain_all=sum(r["de"] for r in v), gain_ctc=sum(r["de"] for r in v if r["d_ctc"] >= 0),
                                   gain_oracle=sum(r["de"] for r in v if r["de"] < 0),
                                   pred=sum(bool(r["new_in_pred"]) for r in v)) for t, v in T.items}
    # decision accuracy by |d_ctc| bins and by duration (non-tied edits, all settings)
    R = [r for r in rows if r["de"] != 0]
    bins = [0, 0.5, 1, 2, 4, 8, 1e9]
    out["by_margin"] = []
    for lo, hi in zip(bins, bins[1:]):
        V = [r for r in R if lo <= abs(r["d_ctc"]) < hi]
        out["by_margin"].append(dict(lo=lo, hi=hi, n=len(V), acc=float(np.mean([(r["d_ctc"] >= 0) == (r["de"] < 0) for r in V])) if V else None))
    dbins = [0, 1, 2, 4, 8, 1e9]
    out["by_dur"] = []
    for lo, hi in zip(dbins, dbins[1:]):
        V = [r for r in R if r["dur"] is not None and lo <= r["dur"] < hi]
        out["by_dur"].append(dict(lo=lo, hi=hi, n=len(V), acc=float(np.mean([(r["d_ctc"] >= 0) == (r["de"] < 0) for r in V])) if V else None,
                                  acc_self=float(np.mean([(r["d_ac"] >= 0) == (r["de"] < 0) for r in V])) if V else None))
    # copied-from-prediction vs not
    out["pred"] = {}
    for g, ks in grp.items:
        for flag in (True, False):
            V = [r for r in R if r["set"] in ks and bool(r["new_in_pred"]) == flag]
            out["pred"][f"{g}|{flag}"] = dict(n=len(V), harmful=float(np.mean([r["de"] > 0 for r in V])),
                                              acc=float(np.mean([(r["d_ctc"] >= 0) == (r["de"] < 0) for r in V])))
    json.dump(out, open("runs/civ/analysis.json", "w"), indent=1)
    print(json.dumps(out, indent=1)[:6000])


if __name__ == "__main__":
    if sys.argv[1] == "build":
        with Pool(6) as p:
            res = dict(p.map(build_one, list(SETS)))
        json.dump(res, open("runs/civ/analysis_sweep.json", "w"), indent=1)
        for k, v in res.items:
            print(k, f"h0 {100*v['h0']:.2f}", {t: round(100 * w, 2) for t, w in v["sweep"].items})
    else:
        report
