"""Harper Valley Bank (HVB) -> inference/gold manifests + retrieval pairs
(conversion rules: , "외부 일반화: HVB").

- Turn = maximal run of consecutive same-role segments (segments sorted by start_ms) after dropping
  marker-only segments ([noise], <unk>, ...). Caller turn audio = caller channel
  [first start - PAD, last end + PAD].
- Text = joined human_transcript with [..] markers and <unk> removed.
- Caller turns are decoded (and become history) but are SCORED only if the reference is non-empty and
  had no <unk> / [unintelligible] (gold file holds scored turns only).
- Split by sha256("prelude-hvb-v1:<sid>"): first 40 = fmt (format check), next 700 = index
  (retrieval pairs; from 2026-11-10 also a test set hvb_idx.*), rest = conf. conf+fmt pairs -> hvb_confmt_pairs.json.
"""
import hashlib, json, re, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, ".")
from prelude_asr.retrieval import delex  # noqa: E402

ROOT = Path("data/raw/hvb/repo/data")
PAD = 0.2
MARK = re.compile(r"\[[^\]]*\]|<unk>")
BAD = re.compile(r"<unk>|\[unintelligible\]")


def clean(t):
    return re.sub(r"\s+", " ", MARK.sub(" ", t)).strip


sids = sorted(p.stem for p in (ROOT / "transcript").glob("*.json"))
order = sorted(sids, key=lambda s: hashlib.sha256(f"prelude-hvb-v1:{s}".encode).hexdigest)
split = {s: ("fmt" if k < 40 else "index" if k < 740 else "conf") for k, s in enumerate(order)}

inf, gold, pairs = [], [], []
inf_idx, gold_idx, pairs_cf = [], [], []  # index-split calls as a TEST set; conf+fmt pairs as an index
st = Counter
durs = []
for sid in sids:
    segs = sorted(json.load(open(ROOT / "transcript" / f"{sid}.json")), key=lambda s: s["start_ms"])
    meta = json.load(open(ROOT / "metadata" / f"{sid}.json"))
    turns = []
    for s in segs:
        if not clean(s["human_transcript"]):
            st["marker_only_segments"] += 1
            continue
        role = "user" if s["speaker_role"] == "caller" else "agent"
        if turns and turns[-1]["role"] == role:
            turns[-1]["segs"].append(s)
        else:
            turns.append(dict(role=role, segs=[s]))
    # gold-only state: names in this call (for proper-noun error category) + task values (index delex)
    cname = meta["caller"]["metadata"].get("first and last name", "")
    aname = meta["agent"]["metadata"].get("agent_name", "")
    names = [x for x in [cname, *cname.split, aname] if x]
    state = "; ".join([f"caller-name={x}" for x in names] +
                      [f"task-{k}={v}" for t in meta.get("tasks", []) for k, v in t.items
                       if k != "task_type" and isinstance(v, str)])
    for tid, t in enumerate(turns, 1):
        raw = " ".join(s["human_transcript"] for s in t["segs"])
        text = clean(raw)
        t["text"] = text
        uid = f"{sid}#{tid}"
        row = dict(uid=uid, dialog_id=sid, turn_id=tid, role=t["role"], split=split[sid], variant="hvb")
        if t["role"] == "agent":
            row["text"] = text
        else:
            a = t["segs"][0]["start_ms"] / 1000
            b = max((s["start_ms"] + s["duration_ms"]) / 1000 for s in t["segs"])
            row["audio"] = dict(wav=str(ROOT / "audio" / "caller" / f"{sid}.wav"), channel=0,
                                start_s=max(0.0, a - PAD), end_s=b + PAD)
            if split[sid] != "index":
                durs.append(b - a + 2 * PAD)
                if BAD.search(raw):
                    st[f"{split[sid]}_user_unscored_unk"] += 1
                else:
                    gold.append(dict(uid=uid, dialog_id=sid, turn_id=tid, ref=text,
                                     state="; ".join(f"name={x}" for x in names)))
                    st[f"{split[sid]}_user_scored"] += 1
                    st[f"{split[sid]}_ref_words"] += len(text.split)
        is_pair = tid > 1 and t["role"] == "user" and turns[tid - 2]["role"] == "agent" and not BAD.search(raw)
        if split[sid] == "index":
            inf_idx.append(row)
            if t["role"] == "user":
                if BAD.search(raw):
                    st["index_user_unscored_unk"] += 1
                else:
                    gold_idx.append(dict(uid=uid, dialog_id=sid, turn_id=tid, ref=text,
                                         state="; ".join(f"name={x}" for x in names)))
                    st["index_user_scored"] += 1
                    st["index_ref_words"] += len(text.split)
        elif is_pair:
            pairs_cf.append((turns[tid - 2]["text"], delex(text, state)))
        if split[sid] == "index":
            if tid > 1 and t["role"] == "user" and turns[tid - 2]["role"] == "agent" and not BAD.search(raw):
                pairs.append((turns[tid - 2]["text"], delex(text, state)))
        else:
            inf.append(row)

Path("manifests").mkdir(exist_ok=True)
for name, rows in (("hvb.inference.jsonl", inf), ("hvb.gold.jsonl", gold)):
    with open(Path("manifests") / name, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
json.dump(pairs, open("manifests/hvb_index_pairs.json", "w"))
for name, rows in (("hvb_idx.inference.jsonl", inf_idx), ("hvb_idx.gold.jsonl", gold_idx)):
    with open(Path("manifests") / name, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
json.dump(pairs_cf, open("manifests/hvb_confmt_pairs.json", "w"))
st["confmt_pairs"] = len(pairs_cf)
durs.sort
print(dict(calls=Counter(split.values), index_pairs=len(pairs), **st,
           user_dur_median=round(durs[len(durs) // 2], 2), user_dur_p99=round(durs[int(.99 * len(durs))], 2),
           user_over_30s=sum(d > 30 for d in durs)))
