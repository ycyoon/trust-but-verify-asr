"""SpokenWOZ TRAIN held-out 200 dialogs (first 200 by sha256("prelude-dst-v1:<id>"), same list as the DST
validation) -> manifests/swoz_trsel.{inference,gold}.jsonl for weight selection, and the remaining train dialogs
-> manifests/swoz_train_minus_sel.json (retrieval index for the selection decode and LM training text).
Conversion rules identical to build_manifests_swoz_dev.py."""
import hashlib, json, sys
from pathlib import Path
sys.path.insert(0, ".")
from prelude_asr.dst import flat_state  # noqa: E402

AUD = Path("data/raw/spokenwoz/train_dev_audio/audio_5700_train_dev")
d = json.load(open("manifests/swoz_train_only.json"))
ids = sorted(d, key=lambda k: hashlib.sha256(f"prelude-dst-v1:{k}".encode).hexdigest)
sel = sorted(ids[:200])
PAD = 0.2
inf, gold = [], []
for did in sel:
    log = d[did]["log"]
    for i, t in enumerate(log):
        tid = i + 1; uid = f"{did}#{tid}"
        role = "user" if t["tag"] == "user" else "agent"
        row = dict(uid=uid, dialog_id=did, turn_id=tid, role=role, split="trsel", variant="swoz_trsel")
        if role == "agent":
            row["text"] = t["text"].strip
        else:
            w = t["words"]
            row["audio"] = dict(wav=str(AUD / f"{did}.wav"), channel=0,
                                start_s=max(0.0, w[0]["BeginTime"] / 1000 - PAD), end_s=w[-1]["EndTime"] / 1000 + PAD)
            nxt = log[i + 1]["metadata"] if i + 1 < len(log) else {}
            gold.append(dict(uid=uid, dialog_id=did, turn_id=tid, ref=t["text"].strip, state="; ".join(flat_state(nxt))))
        inf.append(row)
for name, rows in (("swoz_trsel.inference.jsonl", inf), ("swoz_trsel.gold.jsonl", gold)):
    with open(Path("manifests") / name, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
s = set(sel)
json.dump({k: v for k, v in d.items if k not in s}, open("manifests/swoz_train_minus_sel.json", "w"))
print(dict(sel_dialogs=len(sel), user_turns=len(gold), rest_dialogs=len(d) - len(sel)))
