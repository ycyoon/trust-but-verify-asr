"""Predictor R: retrieve next-USER-utterance candidates from MultiWOZ train for every user turn
of a run (inference-side; reads only the inference manifest and the train mapping).
  python scripts/build_retrieval.py configs/pilot_v1.yaml [k]"""
import json, sys, time
from pathlib import Path
import yaml
sys.path.insert(0, str(Path(__file__).resolve.parent.parent))
from prelude_asr.data import load_inference  # noqa: E402
from prelude_asr.retrieval import NextUtteranceRetriever  # noqa: E402

cfg = yaml.safe_load(open(sys.argv[1])); k = int(sys.argv[2]) if len(sys.argv) > 2 else 12
index = sys.argv[3] if len(sys.argv) > 3 else "multiwoz"   # multiwoz | spokenwoz (train+dev text) | hvb (index split) | hvbcf (conf+fmt) | spokenwoz_train | hvbsyn
out_name = "retrieval.jsonl" if index == "multiwoz" else f"retrieval_{index}.jsonl"
d = cfg["data"]
dialogs = load_inference(d["inference_manifest"], split=d["split"])
ids = sorted(dialogs)[d["dialog_offset"]:d["dialog_offset"] + d["n_dialogs"]]
t0 = time.time
if index == "apptek":  # AppTek index-split (agent turn, next customer turn) pairs
    R = NextUtteranceRetriever(pairs=[tuple(x) for x in json.load(open("manifests/apptek_index_pairs.json"))])
elif index == "spokenwoz_trsel":  # SpokenWOZ train minus the 200 selection dialogs
    from prelude_asr.retrieval import spokenwoz_pairs
    R = NextUtteranceRetriever(pairs=spokenwoz_pairs("manifests/swoz_train_minus_sel.json"))
elif index == "hvbsyn":  # LLM-generated synthetic HVB-style calls
    R = NextUtteranceRetriever(pairs=[tuple(x) for x in json.load(open("manifests/hvb_synth_pairs.json"))])
elif index == "spokenwoz_train":  # SpokenWOZ TRAIN only (dev dialogs removed; for the dev test set)
    from prelude_asr.retrieval import spokenwoz_pairs
    R = NextUtteranceRetriever(pairs=spokenwoz_pairs("manifests/swoz_train_only.json"))
elif index == "hvbcf":  # HVB conf+fmt calls as an in-domain index for the HVB index-split test set
    R = NextUtteranceRetriever(pairs=[tuple(x) for x in json.load(open("manifests/hvb_confmt_pairs.json"))])
elif index == "hvb":  # HVB index-split (agent turn, delexicalized next caller turn) pairs
    R = NextUtteranceRetriever(pairs=[tuple(x) for x in json.load(open("manifests/hvb_index_pairs.json"))])
elif index == "spokenwoz":
    from prelude_asr.retrieval import spokenwoz_pairs
    R = NextUtteranceRetriever(pairs=spokenwoz_pairs("data/raw/spokenwoz/train/data.json"))
else:
    R = NextUtteranceRetriever("data/raw/dstc11/train.tts-verbatim.2022-07-27.txt")
print("index", R.N, "docs", f"{time.time - t0:.1f}s")
out = Path("runs") / cfg["name"]; out.mkdir(parents=True, exist_ok=True)
with open(out / out_name, "w") as f:
    for did in ids:
        rows = dialogs[did]
        for i, r in enumerate(rows):
            if r["role"] != "user":
                continue
            prev = rows[i - 1] if i > 0 and rows[i - 1]["role"] == "agent" else None
            q = prev["text"] if prev else ""
            t1 = time.perf_counter
            cands = R.search(q, k=k)
            f.write(json.dumps(dict(uid=r["uid"], query=q, cands=cands, latency_s=time.perf_counter - t1)) + "\n")
print("wrote", out / out_name)
