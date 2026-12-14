"""Per-edit evidence vs label (edit helps / hurts the word error count) for Figure 3.
  NORM=v2 python scripts/fig_edit_scores.py GOLD OUT_JSONL CFG [CFG ...]"""
import json, os, sys
from pathlib import Path
import yaml
sys.path.insert(0, str(Path(__file__).resolve.parent.parent))
import prelude_asr.evaluate as E  # noqa: E402
if os.environ.get("NORM") == "v3h":
    E.normalize = E.normalize_v3h
gold = {r["uid"]: r for r in map(json.loads, open(sys.argv[1]))}
with open(sys.argv[2], "w") as f:
    for cp in sys.argv[3:]:
        run = Path("runs") / yaml.safe_load(open(cp))["name"]
        mms = {r["uid"]: r for r in map(json.loads, open(run / "civ_ctc_mms.jsonl"))}
        for r in map(json.loads, open(run / "civ_ctc.jsonl")):
            u = r["uid"]
            if u not in gold or not r["spans"]:
                continue
            e0 = E.utt_stats(gold[u]["ref"], r["h0"])["err"]
            for s, m in zip(r["spans"], mms[u]["spans"]):
                e = E.utt_stats(gold[u]["ref"], s["mix"])["err"]
                if e != e0:
                    f.write(json.dumps(dict(uid=u, good=e < e0, d_ctc=s["d_ctc"], d_mms=m["d_ctc"], d_self=s["d_nc"] - s["d_ilm"],
                                            d_lm=s["d_lm"])) + "\n")
