"""DSTC11 speech-aware MultiWOZ loader.

Builds two physically separate files from the official mapping text:
  * an *inference* manifest: dialog order, agent texts (known to the system),
    pointers to user audio. No user reference text, no dialog state.
  * a *gold* file: user reference transcripts + dialog state, read only by
    evaluation code.
"""
import hashlib
import json
import re
from pathlib import Path

import h5py
import numpy as np

LINE_RE = re.compile(
    r"^line_nr: (\d+) dialog_id: (\S+) turn_id: (\d+) text: (user|agent): (.*?) state:(.*)$"
)


def parse_mapping(path):
    """Return {dialog_id: [turn dicts in turn order]} from the official mapping file."""
    dialogs = {}
    with open(path) as f:
        for ln in f:
            ln = ln.rstrip("\n")
            if ln == "END_OF_DIALOG":  # separator used in the train mapping file
                continue
            m = LINE_RE.match(ln)
            if not m:
                raise ValueError(f"unparsed mapping line: {ln[:120]}")
            line_nr, did, tid, role, text, state = m.groups
            dialogs.setdefault(did, []).append(dict(
                line_nr=int(line_nr), dialog_id=did, turn_id=int(tid), role=role,
                text=text.strip, state=state.strip))
    for turns in dialogs.values:
        turns.sort(key=lambda t: t["turn_id"])
    return dialogs


def split_of(dialog_id, salt, fractions):
    """Deterministic dialog-level split; all audio variants of a dialog share a split."""
    h = int(hashlib.sha256(f"{salt}:{dialog_id}".encode).hexdigest, 16) % 10000 / 10000
    acc = 0.0
    for name, frac in fractions.items:
        acc += frac
        if h < acc:
            return name
    return list(fractions)[-1]


def h5_key(t):
    return f"line_nr: {t['line_nr']} dialog_id: {t['dialog_id']} turn_id: {t['turn_id']}"


def build_manifests(mapping_path, audio_dir, variant, out_dir, salt, fractions):
    dialogs = parse_mapping(mapping_path)
    audio_dir = Path(audio_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    inf_rows, gold_rows, missing = [], [], []
    for did, turns in sorted(dialogs.items):
        h5p = audio_dir / did.replace(".json", ".hd5")
        keys = set
        if h5p.exists:
            with h5py.File(h5p, "r") as f:
                keys = set(f.keys)
        split = split_of(did, salt, fractions)
        for t in turns:
            uid = f"{did}#{t['turn_id']}"
            row = dict(uid=uid, dialog_id=did, turn_id=t["turn_id"], role=t["role"],
                       split=split, variant=variant)
            if t["role"] == "agent":
                row["text"] = t["text"]  # system's own output: known before the user speaks
            else:
                k = h5_key(t)
                row["audio"] = dict(h5=str(h5p), key=k) if k in keys else None
                if row["audio"] is None:
                    missing.append(uid)
                gold_rows.append(dict(uid=uid, dialog_id=did, turn_id=t["turn_id"],
                                      ref=t["text"], state=t["state"]))
            inf_rows.append(row)
    with open(out_dir / f"{variant}.inference.jsonl", "w") as f:
        for r in inf_rows:
            f.write(json.dumps(r) + "\n")
    with open(out_dir / f"{variant}.gold.jsonl", "w") as f:
        for r in gold_rows:
            f.write(json.dumps(r) + "\n")
    return dict(dialogs=len(dialogs), turns=len(inf_rows), user_turns=len(gold_rows),
                missing_audio=missing)


def load_inference(path, split=None, dialog_ids=None):
    """Load inference manifest grouped by dialog. Never touches gold files."""
    assert "gold" not in Path(path).name, "inference code must not read gold files"
    dialogs = {}
    with open(path) as f:
        for ln in f:
            r = json.loads(ln)
            if split and r["split"] != split:
                continue
            if dialog_ids is not None and r["dialog_id"] not in dialog_ids:
                continue
            dialogs.setdefault(r["dialog_id"], []).append(r)
    for v in dialogs.values:
        v.sort(key=lambda r: r["turn_id"])
    return dialogs


def load_audio(ptr):
    """16 kHz float32 mono. DSTC11: h5 group. SpokenWOZ: {wav, channel, start_s, end_s} segment
    of a dialog-level 8 kHz stereo file, resampled x2."""
    if "wav" in ptr:
        import soundfile as sf
        from scipy.signal import resample_poly
        info = sf.info(ptr["wav"])
        a = max(0, int(ptr["start_s"] * info.samplerate))
        b = min(info.frames, int(ptr["end_s"] * info.samplerate))
        x, sr = sf.read(ptr["wav"], start=a, stop=b, dtype="float32", always_2d=True)
        x = x[:, ptr.get("channel", 0)]
        if sr != 16000:
            x = resample_poly(x, 16000 // np.gcd(16000, sr), sr // np.gcd(16000, sr)).astype(np.float32)
        return x
    with h5py.File(ptr["h5"], "r") as f:
        pcm = np.array(f[ptr["key"]]["audio"])
    return pcm.astype(np.float32) / 32768.0


def load_gold(path):
    with open(path) as f:
        return {r["uid"]: r for r in map(json.loads, f)}
