"""Retrieval-based next-user-utterance candidates (predictor R).

Index: MultiWOZ TRAIN dialogs (DSTC11 train mapping text; disjoint from dev/test dialogs).
Each document is a SYSTEM turn; its payload is the USER turn that followed it in the
training dialog, delexicalized with that turn's dialog-state values (slot values of the
training dialog do not belong to the current dialog, so they are replaced by placeholders).
Query: the current dialog's last SYSTEM turn (known text). BM25 over lowercased word tokens.
No current-turn audio, reference or state is used.
"""
import math
import re
from collections import Counter, defaultdict

from .data import parse_mapping

_TOK = re.compile(r"[a-z0-9']+")


def toks(s):
    return _TOK.findall(s.lower)


def delex(text, state):
    """Replace this turn's dialog-state values in a training utterance by [slot] placeholders."""
    vals = []
    for kv in filter(None, (x.strip for x in state.split(";"))):
        if "=" in kv:
            slot, v = kv.split("=", 1)
            v = v.strip
            if v and v not in ("yes", "no", "dontcare", "none") and (len(v) >= 3 or any(c.isdigit for c in v)):
                vals.append((v, slot.split("-")[-1]))
    out = text
    for v, slot in sorted(vals, key=lambda x: -len(x[0])):
        out = re.sub(rf"(?<![\w]){re.escape(v)}(?![\w])", f"[{slot}]", out, flags=re.I)
    return out


def spokenwoz_pairs(path):
    """(system text, delexicalized next user text) pairs from a SpokenWOZ data.json (train/dev only)."""
    import json
    d = json.load(open(path))
    pairs = []
    for v in d.values:
        log = v["log"]
        for i in range(1, len(log)):
            if log[i - 1]["tag"] == "system" and log[i]["tag"] == "user":
                meta = log[i + 1]["metadata"] if i + 1 < len(log) else {}
                state = []
                if isinstance(meta, dict):
                    for dom, x in meta.items:
                        for part in ("semi", "book"):
                            for slot, val in (x.get(part) or {}).items:
                                if isinstance(val, str) and val.strip:
                                    state.append(f"{dom}-{slot}={val.strip}")
                pairs.append((log[i - 1]["text"], delex(log[i]["text"], "; ".join(state))))
    return pairs


class NextUtteranceRetriever:
    def __init__(self, train_mapping=None, k1=1.2, b=0.75, pairs=None):
        self.docs, self.payload = [], []
        if pairs is None:
            dialogs = parse_mapping(train_mapping)
            pairs = []
            for turns in dialogs.values:
                for prev, cur in zip(turns, turns[1:]):
                    if prev["role"] == "agent" and cur["role"] == "user":
                        pairs.append((prev["text"], delex(cur["text"], cur["state"])))
        for q, a in pairs:
            self.docs.append(Counter(toks(q)))
            self.payload.append(a)
        self.N = len(self.docs)
        self.len = [sum(d.values) for d in self.docs]
        self.avg = sum(self.len) / self.N
        self.inv = defaultdict(list)
        for i, d in enumerate(self.docs):
            for t in d:
                self.inv[t].append(i)
        self.idf = {t: math.log(1 + (self.N - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.inv.items}
        self.k1, self.b = k1, b

    def search(self, query, k=12, pool=200):
        q = Counter(toks(query))
        if not q:
            return []
        score = defaultdict(float)
        for t in q:
            for i in self.inv.get(t, ):
                tf = self.docs[i][t]
                score[i] += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        out, seen = [], set
        for i, _ in sorted(score.items, key=lambda x: -x[1])[:pool]:
            u = re.sub(r"\s+", " ", self.payload[i]).strip
            key = re.sub(r"[^a-z\[\] ]", "", u.lower)
            if key and key not in seen:
                seen.add(key)
                out.append(u)
            if len(out) >= k:
                break
        return out


class SlotFiller:
    """Fill [slot] placeholders of retrieved reply templates with values of the same type found in the
    VISIBLE dialogue history (system texts + past ASR outputs). Gazetteer from SpokenWOZ train value_set
    (no test state). Missing types -> placeholder dropped."""
    NUMW = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
    REGEX = {
        "day": r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
        "time": r"\b(\d{1,2}(?::\d{2})?\s?(?:am|pm|a\.m\.|p\.m\.)|\d{1,2}:\d{2})\b",
        "people": rf"\b({NUMW})\s+(?:people|persons|person|guests)\b",
        "stay": rf"\b({NUMW})\s+(?:nights?|days?)\b",
        "stars": rf"\b({NUMW})\s*-?\s*stars?\b",
        "pricerange": r"\b(cheap|moderate|moderately priced|expensive)\b",
        "area": r"\b(north|south|east|west|centre|center)\b",
    }
    GAZ_SLOTS = {"name": ("restaurant", "hotel", "attraction"), "food": ("restaurant",),
                 "type": ("hotel", "attraction"), "departure": ("train", "taxi"), "destination": ("train", "taxi")}

    def __init__(self, value_set_path):
        import json
        vs = json.load(open(value_set_path))
        self.gaz = {}
        for slot, doms in self.GAZ_SLOTS.items:
            vals = set
            for d in doms:
                for k in ([slot] if slot not in ("departure", "destination") else ["departure", "destination", "name"]):
                    for v in vs.get(d, {}).get(k, []):
                        if isinstance(v, str) and 2 < len(v) < 40 and not v.startswith("^"):
                            vals.add(v.lower)
            if slot in ("departure", "destination"):  # places can be any named venue too
                for d in ("restaurant", "hotel", "attraction"):
                    vals.update(v.lower for v in vs.get(d, {}).get("name", []) if isinstance(v, str) and 2 < len(v) < 40)
            self.gaz[slot] = sorted(vals, key=len, reverse=True)

    def values(self, history_text):
        """slot -> list of values in order of last occurrence (most recent first)."""
        h = history_text.lower
        out = {}
        for slot, rx in self.REGEX.items:
            hits = [(m.start, m.group(1)) for m in re.finditer(rx, h)]
            out[slot] = [v for _, v in sorted(hits, reverse=True)]
        for slot, vals in self.gaz.items:
            hits = []
            for v in vals:
                for m in re.finditer(rf"(?<![\w]){re.escape(v)}(?![\w])", h):
                    hits.append((m.start, v))
            out[slot] = [v for _, v in sorted(hits, reverse=True)]
        return out

    def fill(self, template, vals):
        def rep(m):
            cand = vals.get(m.group(1)) or []
            return cand[0] if cand else " "
        return re.sub(r"\s+", " ", re.sub(r"\[([^\]]+)\]", rep, template)).strip(" ,.")
