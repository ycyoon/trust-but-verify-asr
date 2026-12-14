"""Evaluation: fixed normalization, corpus WER, oracle WER, category errors,
flip rates and dialog-level paired bootstrap. Only this module reads gold files."""
import json
import re
from pathlib import Path

import jiwer
import numpy as np
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

_NORM = EnglishTextNormalizer(json.load(open(Path(__file__).with_name("english_spelling.json"))))
NORMALIZER_VERSION = "whisper-EnglishTextNormalizer(tf4.46.3)+pre[ampm,clock-times,0:MM->12:MM,cannot]-v2"


def normalize(s):
    """Fixed rule set. Numbers / negations are canonicalised (e.g. can't -> can not,
    'five fifteen' and '5:15' -> 515) but never removed, so their errors stay visible."""
    s = re.sub(r"\b([ap])\.\s?m\b\.?", r"\1m", s, flags=re.I)
    # clock times before am/pm: "2:18 am" == "2 18 am" == "2.18am" -> "218 am"; "0:41 am" -> "1241 am"
    s = re.sub(r"\b(\d{1,2})[\s.:](\d{2})\s?([ap]m)\b", r"\1:\2 \3", s, flags=re.I)
    s = re.sub(r"\b0:(\d{2}) ([ap]m)\b", r"12:\1 \2", s, flags=re.I)
    s = re.sub(r"\b(\d{1,2})([ap]m)\b", r"\1 \2", s, flags=re.I)
    s = re.sub(r"\b(\d{1,2}):(\d{2})\b", r"\1\2", s)
    s = re.sub(r"\bcannot\b", "can not", s, flags=re.I)
    return _NORM(s).strip


_normalize_v2 = normalize


def normalize_v3h(s):
    """HVB evaluation . References spell digits one by one
    ('oh one three ...'); Whisper writes grouped digits ('(013) 448-0787'). The base normalizer drops
    leading zeros of digit strings and the content of parentheses, so before it: unwrap '(digits)',
    split digit groups joined by '-', spell leading zeros; after it: split every digit run into single digits."""
    s = re.sub(r"\((\d+)\)", r" \1 ", s)
    s = re.sub(r"(?<=\d)-(?=\d)", " ", s)
    s = re.sub(r"\b(0+)(\d*)\b(?![:.]\d)", lambda m: " ".join(["zero"] * len(m.group(1)) + ([m.group(2)] if m.group(2) else [])), s)
    return " ".join(" ".join(w) if w.isdigit else w for w in _normalize_v2(s).split)


NEG = {"no", "not", "never", "nope", "nothing", "none", "nor", "neither", "nobody"}
CORR = {"actually", "instead", "rather", "change", "sorry", "wait", "mean", "correction"}
DIR = {"from", "to", "into", "towards", "north", "south", "east", "west", "centre", "center",
       "arrive", "arriving", "depart", "departing", "leave", "leaving", "before", "after", "by"}


def is_num(w):
    return bool(re.fullmatch(r"[£$]?\d+(st|nd|rd|th|s)?", w)) or w in {
        "one", "zero", "oh", "half", "once", "twice", "noon", "midnight"}


def slot_words(state):
    """Normalized words of slot values in the gold state (names, places, etc.)."""
    ws = set
    for kv in filter(None, (x.strip for x in state.split(";"))):
        if "=" not in kv:
            continue
        k, v = kv.split("=", 1)
        if any(t in k for t in ("name", "departure", "destination")):
            ws.update(normalize(v).split)
    return ws


def categories(word, propn):
    c = []
    if word in NEG:
        c.append("negation")
    if word in CORR:
        c.append("correction")
    if is_num(word):
        c.append("number")
    if word in DIR:
        c.append("direction")
    if word in propn:
        c.append("proper_noun")
    return c


def align(ref, hyp):
    """Return (S, D, I, N, ref-word hit flags) for normalized strings."""
    r, h = ref.split, hyp.split
    if not r:
        return 0, 0, len(h), 0, [], h
    if not h:
        return 0, len(r), 0, len(r), [False] * len(r), []
    o = jiwer.process_words(ref, hyp)
    hits = [False] * len(r)
    ins_words = []
    for a in o.alignments[0]:
        if a.type == "equal":
            for k in range(a.ref_start_idx, a.ref_end_idx):
                hits[k] = True
        elif a.type == "insert":
            ins_words += h[a.hyp_start_idx:a.hyp_end_idx]
    return o.substitutions, o.deletions, o.insertions, len(r), hits, ins_words


def utt_stats(ref_raw, hyp_raw, state=""):
    ref, hyp = normalize(ref_raw), normalize(hyp_raw)
    S, D, I, N, hits, ins = align(ref, hyp)
    propn = slot_words(state)
    cat = {}
    for w, ok in zip(ref.split, hits):
        for c in categories(w, propn):
            d = cat.setdefault(c, [0, 0])
            d[0] += 1
            d[1] += (not ok)
    for w in ins:
        for c in categories(w, propn):
            cat.setdefault(c, [0, 0])
            cat[c][1] += 1
    return dict(ref_norm=ref, hyp_norm=hyp, S=S, D=D, I=I, N=N, err=S + D + I, cat=cat)


def corpus(stats):
    E = sum(s["err"] for s in stats)
    N = sum(s["N"] for s in stats)
    return E / max(N, 1)


def oracle_err(ref_raw, cand_texts, state=""):
    best = min((utt_stats(ref_raw, c, state)["err"] for c in cand_texts), default=None)
    return best


def paired_bootstrap(per_dialog_a, per_dialog_b, n=2000, seed=0):
    """per_dialog_x: {dialog_id: (errors, ref_words)}. Returns delta WER (b - a) and 95% CI,
    resampling dialogs with replacement."""
    ids = sorted(per_dialog_a)
    ea = np.array([per_dialog_a[i][0] for i in ids], float)
    eb = np.array([per_dialog_b[i][0] for i in ids], float)
    nw = np.array([per_dialog_a[i][1] for i in ids], float)
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n):
        k = rng.integers(0, len(ids), len(ids))
        deltas.append(eb[k].sum / nw[k].sum - ea[k].sum / nw[k].sum)
    deltas = np.array(deltas)
    return dict(delta=eb.sum / nw.sum - ea.sum / nw.sum,
                ci95=(float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))),
                p_b_worse_or_equal=float((deltas >= 0).mean), n_dialogs=len(ids), n_boot=n)
