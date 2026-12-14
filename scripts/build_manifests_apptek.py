"""AppTek Call-Center Dialogues (CC BY-SA 4.0, revision 0d0d507b) -> manifests .
- Segments (diarization/*/metadata.jsonl, call timeline) sorted by start. Consecutive same-role segments are merged
  into one turn when the gap < 1.0 s and the merged span <= 25 s (Whisper 30 s window); otherwise a new turn starts.
- Text: parenthesised hesitations "(um)" removed, partial words ending in "~" removed, stray accents removed.
- Customer turns = user turns; audio = the customer channel file (test/<accent>/audio/<call>_channelN.wav, role from
  test metadata) cut at [first start - 0.2 s, last end + 0.2 s]. Agent turns = system text.
- Split by sha256("prelude-apptek-v1:<call>"): fmt 20 (format check), index 400 (retrieval pairs only), conf 250
  (evaluation), rest = reserve (unused). User turns with an empty cleaned reference are decoded but not scored."""
import glob, hashlib, json, os, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path("data/raw/apptek")
PAD, GAP, SPAN = 0.2, 1.0, 25.0
RES = os.environ.get("RESERVE") == "1"  # write the reserve split only (apptek_res.*)
EVAL = ("reserve",) if RES else ("fmt", "conf")


def clean(t):
    t = re.sub(r"\([^)]*\)", " ", t)
    t = " ".join(w for w in t.split if "~" not in w)
    t = t.replace("´", "").replace("`", "")
    return re.sub(r"\s+", " ", t).strip


chan = {}  # call id -> {role: wav path}
for f in glob.glob(str(ROOT / "test/*/metadata.jsonl")):
    for r in map(json.loads, open(f)):
        p = Path(f).parent / r["file_name"]
        call = re.sub(r"_channel\d+$", "", p.stem)
        chan.setdefault(call, {})[r["role"]] = str(p)
calls = {}
for f in glob.glob(str(ROOT / "diarization/*/metadata.jsonl")):
    for r in map(json.loads, open(f)):
        calls[Path(r["file_name"]).stem] = r
ids = sorted(calls)
order = sorted(ids, key=lambda c: hashlib.sha256(f"prelude-apptek-v1:{c}".encode).hexdigest)
split = {c: ("fmt" if k < 20 else "index" if k < 420 else "conf" if k < 670 else "reserve") for k, c in enumerate(order)}
inf, gold, pairs, st, durs = [], [], [], Counter, []
for c in ids:
    r = calls[c]
    if "customer" not in chan.get(c, {}):
        st["no_customer_channel"] += 1
        continue
    turns = []
    for s in sorted(r["segments"], key=lambda s: s["start"]):
        role = "user" if s["role"] == "customer" else "agent"
        if turns and turns[-1]["role"] == role and s["start"] - turns[-1]["end"] < GAP and s["end"] - turns[-1]["start"] <= SPAN:
            turns[-1]["end"] = max(turns[-1]["end"], s["end"]); turns[-1]["raw"].append(s["text"])
        else:
            turns.append(dict(role=role, start=s["start"], end=s["end"], raw=[s["text"]]))
    for tid, t in enumerate(turns, 1):
        text = clean(" ".join(t["raw"])); t["text"] = text
        uid = f"{c}#{tid}"
        row = dict(uid=uid, dialog_id=c, turn_id=tid, role=t["role"], split=split[c], variant="apptek",
                   accent=r["accent"], domain=r["domain"])
        if t["role"] == "agent":
            row["text"] = text
        else:
            row["audio"] = dict(wav=chan[c]["customer"], channel=0, start_s=max(0.0, t["start"] - PAD), end_s=t["end"] + PAD)
            if split[c] in EVAL:
                durs.append(t["end"] - t["start"] + 2 * PAD)
                if text:
                    gold.append(dict(uid=uid, dialog_id=c, turn_id=tid, ref=text, state=""))
                    st[f"{split[c]}_user_scored"] += 1; st[f"{split[c]}_ref_words"] += len(text.split)
                else:
                    st[f"{split[c]}_user_unscored_empty"] += 1
        if split[c] == "index":
            if tid > 1 and t["role"] == "user" and turns[tid - 2]["role"] == "agent" and text and turns[tid - 2]["text"]:
                pairs.append((turns[tid - 2]["text"], text))
        elif split[c] in EVAL:
            inf.append(row)
pre = "apptek_res" if RES else "apptek"
for name, rows in ((f"{pre}.inference.jsonl", inf), (f"{pre}.gold.jsonl", gold)):
    with open(Path("manifests") / name, "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
if not RES:
    json.dump(pairs, open("manifests/apptek_index_pairs.json", "w"))
durs.sort
print(dict(calls=Counter(split.values), index_pairs=len(pairs), **st, user_dur_median=round(durs[len(durs) // 2], 2),
           user_dur_p99=round(durs[int(.99 * len(durs))], 2), user_over_30s=sum(d > 30 for d in durs)))
