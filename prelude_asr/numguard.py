"""Number-preserving combination of a context system's output with the no-context pipeline's output.
Inference-side only (no gold). Rationale: context priors (dialogue history, predicted replies) pull
numbers/times toward previously mentioned values; numbers are taken from the no-context path.
  span merge: align the two word sequences; in every differing span where either side contains a
  number word, use the no-context span; elsewhere keep the context system's words."""
import difflib

from .evaluate import is_num, normalize


def _norm_tok(w):
    return normalize(w)


def _has_num(toks):
    return any(is_num(x) for t in toks for x in _norm_tok(t).split)


def numbers(text):
    return [w for w in normalize(text).split if is_num(w)]


def fallback(ctx_text, base_text):
    """Whole-utterance fallback when the normalized number sequences differ."""
    return (base_text, "fallback") if numbers(ctx_text) != numbers(base_text) else (ctx_text, "keep")


def span_merge(ctx_text, base_text):
    if numbers(ctx_text) == numbers(base_text):
        return ctx_text, "keep"
    a, b = ctx_text.split, base_text.split
    sm = difflib.SequenceMatcher(a=[_norm_tok(x) for x in a], b=[_norm_tok(x) for x in b], autojunk=False)
    out = []
    for op, i1, i2, j1, j2 in sm.get_opcodes:
        if op == "equal":
            out += a[i1:i2]
        elif _has_num(a[i1:i2]) or _has_num(b[j1:j2]):
            out += b[j1:j2]
        else:
            out += a[i1:i2]
    merged = " ".join(out)
    if numbers(merged) != numbers(base_text):  # alignment failed to isolate numbers -> whole fallback
        return base_text, "fallback"
    return merged, "merge"
