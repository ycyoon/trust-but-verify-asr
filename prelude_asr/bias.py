"""Decoder-score contextual biasing for Whisper beam search (alternative to the text prompt).

Two phrase groups, tokenized with the Whisper tokenizer (case/space variants):
  * values    (known names/times/numbers, keywords): bonus can START at any step (trie root)
              and continues along the phrase;
  * sentences (predicted utterances/phrases): bonus only for CONTINUATIONS - the next token
              gets a bonus if the last k (1..max_order) generated tokens occur in a predicted
              sentence followed by it (longest match wins). No root entry, so generic first
              words of predicted sentences are not boosted on their own.
A constant bonus `lam` is added to the log-probs of the boosted tokens (shallow-fusion style).
No bonus revocation on failed partial matches (simplification). lam = 0 -> baseline path.
The bonus enters the beam scores; recovery/rescoring uses separately computed no-context scores.
"""
import torch
from transformers import LogitsProcessor


def _variants(text, title=False):
    t = " ".join(str(text).split)
    if not t:
        return []
    vs = {t, t.lower, t[:1].upper + t[1:]}
    if title:
        vs.add(t.title)
    return sorted(vs)


class PhraseBias(LogitsProcessor):
    def __init__(self, tok, values=, sentences=, lam=1.0, max_order=3, prefix_len=0, exclude=):
        self.lam, self.N, self.prefix_len = lam, max_order, prefix_len
        self.cont = {k: {} for k in range(1, max_order + 1)}
        self.root = set
        excl = set(exclude)

        def add(ids, root):
            if not ids:
                return
            if root:
                self.root.add(ids[0])
            for j in range(1, len(ids)):
                for k in range(1, min(self.N, j) + 1):
                    self.cont[k].setdefault(tuple(ids[j - k:j]), set).add(ids[j])

        for v in values:
            for var in _variants(v, title=True):
                add([i for i in tok.encode(" " + var, add_special_tokens=False) if i not in excl], True)
        for s in sentences:
            for var in _variants(s):
                add([i for i in tok.encode(" " + var, add_special_tokens=False) if i not in excl], False)
        self.n_entries = sum(len(d) for d in self.cont.values) + len(self.root)

    def boosted(self, gen):
        toks = set(self.root)
        for k in range(min(self.N, len(gen)), 0, -1):
            nxt = self.cont[k].get(tuple(gen[-k:]))
            if nxt:
                toks |= nxt
                break
        return toks

    def __call__(self, input_ids, scores):
        if self.lam == 0:
            return scores
        for row in range(input_ids.shape[0]):
            gen = input_ids[row, self.prefix_len:].tolist
            toks = self.boosted(gen)
            if toks:
                idx = torch.tensor(sorted(toks), device=scores.device)
                scores[row, idx] += self.lam
        return scores


def phrases_from_structured(pred, cfg):
    """D prediction -> (values, sentences). Placeholders like [time] are dropped."""
    import re
    clean = lambda s: re.sub(r"\s+", " ", re.sub(r"\[[^\]]*\]", " ", str(s))).strip(" ,.")
    if not pred:
        return [], []
    known = pred.get("known") or []
    if isinstance(known, dict):
        known = list(known.values)
    values = [clean(k) for k in known if isinstance(k, (str, int, float)) and clean(k)]
    sents = []
    for a in pred.get("acts", []):
        if isinstance(a, dict):
            sents += [clean(x) for x in (a.get("examples") or [])[:cfg["max_examples_per_act"]]]
            sents += [clean(x) for x in (a.get("phrases") or [])[:cfg["max_phrases_per_act"]]]
    return values, [s for s in sents if s]
