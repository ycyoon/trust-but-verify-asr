"""SpokenWOZ test -> inference/gold manifests ."""
import json, random, sys
from pathlib import Path
sys.path.insert(0, ".")
ROOT = Path("data/raw/spokenwoz/test")
d = json.load(open(ROOT / "data.json"))
ids = sorted(d)
sel = set(random.Random("prelude-spokenwoz-v1").sample(ids, 300))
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


inf, gold = [], []
for did in ids:
    log = d[did]["log"]
    split = "sel300" if did in sel else "rest"
    for i, t in enumerate(log):
        tid = i + 1
        uid = f"{did}#{tid}"
        role = "user" if t["tag"] == "user" else "agent"
        row = dict(uid=uid, dialog_id=did, turn_id=tid, role=role, split=split, variant="swoz_test")
        if role == "agent":
            row["text"] = t["text"].strip
        else:
            w = t["words"]
            row["audio"] = dict(wav=str(ROOT / "audio_5700_test" / f"{did}.wav"), channel=0,
                                start_s=max(0.0, w[0]["BeginTime"] / 1000 - PAD), end_s=w[-1]["EndTime"] / 1000 + PAD)
            nxt = log[i + 1]["metadata"] if i + 1 < len(log) else {}
            gold.append(dict(uid=uid, dialog_id=did, turn_id=tid, ref=t["text"].strip, state=flat_state(nxt)))
        inf.append(row)
with open("manifests/swoz_test.inference.jsonl", "w") as f:
    for r in inf:
        f.write(json.dumps(r) + "\n")
with open("manifests/swoz_test.gold.jsonl", "w") as f:
    for r in gold:
        f.write(json.dumps(r) + "\n")
nsel = sum(1 for r in inf if r["split"] == "sel300" and r["role"] == "user")
print(dict(dialogs=len(ids), selected=len(sel), turns=len(inf), user_turns=len(gold), selected_user_turns=nsel))
