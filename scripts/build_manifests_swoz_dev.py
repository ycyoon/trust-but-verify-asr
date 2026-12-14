"""SpokenWOZ DEV (valListFile, 500 dialogs) -> inference/gold manifests + a TRAIN-ONLY text file for the retrieval
index . Conversion rules identical to build_manifests_spokenwoz.py
(test): user turn audio = channel 0 [first word begin - 0.2 s, last word end + 0.2 s]; agent turns are text."""
import json, sys
from pathlib import Path
sys.path.insert(0, ".")
TXT = Path("data/raw/spokenwoz/train")
AUD = Path("data/raw/spokenwoz/train_dev_audio")
d = json.load(open(TXT / "data.json"))
dev = sorted(l.strip for l in open(TXT / "valListFile.json") if l.strip)
wav = {p.stem: p for p in AUD.rglob("*.wav")}
PAD = 0.2


def flat_state(meta):
    out = []
    if isinstance(meta, dict):
        for dom, v in meta.items:
            for part in ("semi", "book"):
                for slot, val in (v.get(part) or {}).items:
                    if isinstance(val, str) and val.strip:
                        out.append(f"{dom}-{slot}={val.strip}")
    return "; ".join(out)


inf, gold, miss = [], [], []
for did in dev:
    if did not in wav:
        miss.append(did)
        continue
    log = d[did]["log"]
    for i, t in enumerate(log):
        tid = i + 1
        uid = f"{did}#{tid}"
        role = "user" if t["tag"] == "user" else "agent"
        row = dict(uid=uid, dialog_id=did, turn_id=tid, role=role, split="dev", variant="swoz_dev")
        if role == "agent":
            row["text"] = t["text"].strip
        else:
            w = t["words"]
            row["audio"] = dict(wav=str(wav[did]), channel=0,
                                start_s=max(0.0, w[0]["BeginTime"] / 1000 - PAD), end_s=w[-1]["EndTime"] / 1000 + PAD)
            nxt = log[i + 1]["metadata"] if i + 1 < len(log) else {}
            gold.append(dict(uid=uid, dialog_id=did, turn_id=tid, ref=t["text"].strip, state=flat_state(nxt)))
        inf.append(row)
for name, rows in (("swoz_dev.inference.jsonl", inf), ("swoz_dev.gold.jsonl", gold)):
    with open(Path("manifests") / name, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
devset = set(dev)
json.dump({k: v for k, v in d.items if k not in devset}, open("manifests/swoz_train_only.json", "w"))
print(dict(dev_dialogs=len(dev), missing_audio=len(miss), turns=len(inf), user_turns=len(gold),
           train_only_dialogs=len(d) - len(devset)))
