"""History construction, front-end (C keywords / D structured / F raw) and back-end LM.

Information boundary for user turn t of a dialog:
  * agent turns with turn_id < t: their known text (the system produced it);
  * user turns with turn_id < t: an ASR transcript taken from `past_asr`
    (frozen baseline pass, or the system's own previous output in sequential mode);
  * never: the current audio, current/future references, or dialog state.
"""
import re
from pathlib import Path

from .lm import parse_json


def load_prompt(name):
    t = Path(__file__).resolve.parent.parent.joinpath("prompts", name + ".txt").read_text
    sys_part, user_part = t.split("### USER\n")
    return sys_part.replace("### SYSTEM\n", "").strip, user_part.strip


def history_turns(dialog_rows, t_index, past_asr, max_turns):
    """dialog_rows: inference rows of one dialog sorted by turn_id; t_index: index of current
    user row. Returns [(role, text)] of at most max_turns most recent PAST turns."""
    cur = dialog_rows[t_index]
    hist = []
    for r in dialog_rows[:t_index]:
        assert r["turn_id"] < cur["turn_id"]
        if r["role"] == "agent":
            hist.append(("SYSTEM", r["text"]))
        else:
            hist.append(("USER", past_asr[r["uid"]]))
    return hist[-max_turns:] if max_turns else hist


def fmt_history(hist):
    return "\n".join(f"{role}: {text}" for role, text in hist) if hist else "(start of conversation)"


# ---------------- Front-end ----------------

def run_keywords(lm, hist, cfg):
    sys_p, usr_p = load_prompt(cfg["prompt"])
    out = lm.chat(sys_p.format(max_words=cfg["max_words"]), usr_p.format(history=fmt_history(hist)),
                  max_new_tokens=cfg["max_new_tokens"])
    words = [w.strip(" .\"'") for w in re.split(r"[,\n]", out["text"])]
    words = [w for w in words if w][:cfg["max_words"]]
    return dict(raw=out["text"], keywords=words, lm=out, parse_ok=bool(words))


def run_structured(lm, hist, cfg):
    if cfg.get("mode") == "actcond":
        return run_structured_actcond(lm, hist, cfg)
    sys_p, usr_p = load_prompt(cfg["prompt"])
    out = lm.chat(sys_p.format(max_acts=cfg["max_acts"]), usr_p.format(history=fmt_history(hist)),
                  max_new_tokens=cfg["max_new_tokens"])
    pred = parse_json(out["text"])
    if isinstance(pred, dict) and isinstance(pred.get("acts"), dict):  # v5: fixed act inventory
        pred["acts"] = [dict(act=k, **v) for k, v in pred["acts"].items if isinstance(v, dict)]
    ok = isinstance(pred, dict) and isinstance(pred.get("acts"), list)
    return dict(raw=out["text"], pred=pred if ok else None, lm=out, parse_ok=ok)


ACT_DESC = {
    "confirm": "confirm - agreeing or saying yes to what the system said or proposed",
    "deny_or_correct": "deny or correct - saying no, or correcting something the system got wrong",
    "answer": "answer - giving information the system asked for",
    "ask": "ask - a follow-up question about the current topic",
    "topic_shift": "topic shift - a new request on a different topic or domain",
    "close": "close - thanking and/or saying goodbye",
}


def run_structured_actcond(lm, hist, cfg):
    """Act-conditioned structured prediction: one prompt per act of a FIXED inventory plus one
    prompt for already-known values, decoded together in a single batch (greedy).
    The structure (act -> slots/phrases/examples) is guaranteed by construction; no act ranking
    or LLM-stated probability is used (acts are treated uniformly)."""
    sys_p, usr_p = load_prompt(cfg["prompt"])
    ksys, kusr = load_prompt(cfg["known_prompt"])
    h = fmt_history(hist)
    acts = cfg["acts"]
    pairs = [(sys_p.format(act_desc=ACT_DESC[a], max_phrases=cfg["max_phrases_per_act"],
                           max_examples=cfg["max_examples_per_act"]), usr_p.format(history=h, act=a)) for a in acts]
    pairs.append((ksys.format, kusr.format(history=h)))
    out = lm.chat_batch(pairs, max_new_tokens=cfg["max_new_tokens"])
    parsed = [parse_json(t) for t in out["texts"]]
    pred_acts, n_ok = [], 0
    for a, js in zip(acts, parsed[:-1]):
        if isinstance(js, dict):
            n_ok += 1
            pred_acts.append(dict(act=a, slots=js.get("slots") or [], phrases=js.get("phrases") or [],
                                  examples=js.get("examples") or []))
        else:
            pred_acts.append(dict(act=a, slots=[], phrases=[], examples=[], parse_failed=True))
    known = parsed[-1].get("known") if isinstance(parsed[-1], dict) else None
    known = known if isinstance(known, (dict, list)) else []
    n_dropped = 0
    if cfg.get("filter_unseen_numbers", False):
        # enforce "never invent concrete values" for numbers: drop example/phrase/known strings
        # whose digit groups do not occur in the visible history (names cannot be checked this way)
        seen = set(re.findall(r"\d+", h))
        def keep(x):
            return set(re.findall(r"\d+", str(x))) <= seen
        for a in pred_acts:
            for f in ("examples", "phrases"):
                kept = [x for x in a[f] if keep(x)]
                n_dropped += len(a[f]) - len(kept)
                a[f] = kept
        if isinstance(known, dict):
            known = list(known.values)
        kept = [k for k in known if keep(k) and str(k).strip.lower not in ("value", "...", "")
                and "<" not in str(k)]
        n_dropped += len(known) - len(kept)
        known = kept
    pred = dict(known=known, acts=pred_acts, other_possible=True, n_filtered=n_dropped)
    lm_info = dict(latency_s=out["latency_s"], in_tokens=out["in_tokens"], out_tokens=out["out_tokens"],
                   batch_size=out["batch_size"])
    return dict(raw=out["texts"], pred=pred, lm=lm_info, parse_ok=n_ok == len(acts) and isinstance(parsed[-1], dict),
                n_acts_ok=n_ok, known_ok=isinstance(parsed[-1], dict))


# ---------------- Flattening into a Whisper text prompt ----------------
# Whisper only accepts a text prompt, so structured predictions are FLATTENED to text.
# This is "candidate generation using structured prediction", not a structured
# probability distribution inside the decoder.

_PLACEHOLDER = re.compile(r"\[[^\]]*\]")


def _clean(s):
    s = _PLACEHOLDER.sub(" ", str(s))
    return re.sub(r"\s+", " ", s).strip(" ,.")


def _fit(items, sep, count_tokens, budget):
    out = []
    for it in items:
        trial = sep.join(out + [it])
        if count_tokens(trial) > budget:
            break
        out.append(it)
    return sep.join(out)


def flatten_keywords(kw, count_tokens, budget):
    return _fit([k for k in kw if k], ", ", count_tokens, budget)


def flatten_structured(pred, count_tokens, budget, cfg):
    """Flatten a structured prediction into Whisper prompt text, then cut at the token budget.
    order="act_major" (v1-v5): per act examples then phrases, then known values.
    order="round_robin_known" (actcond): 1st example of every act, known values, remaining
    examples round-robin, phrases round-robin. Acts are treated uniformly in both cases
    (LLM-stated weights are never used)."""
    if not pred:
        return ""
    acts = [a for a in pred.get("acts", []) if isinstance(a, dict)][:cfg["max_acts"]]
    ex = [[_clean(e) + "." for e in (a.get("examples") or [])[:cfg["max_examples_per_act"]]] for a in acts]
    ph = [[_clean(p) + "." for p in (a.get("phrases") or [])[:cfg["max_phrases_per_act"]]] for a in acts]
    known = pred.get("known") or [] if cfg.get("include_known", True) else []
    if isinstance(known, dict):  # {slot: value}; only the values are spoken words
        known = [v for v in known.values if isinstance(v, (str, int, float))]
    known = [_clean(k) + "." for k in known if isinstance(k, (str, int, float))]

    def rr(cols, start=0):
        out = []
        for k in range(start, max([len(c) for c in cols] + [0])):
            out += [c[k] for c in cols if k < len(c)]
        return out

    order = cfg.get("order", "round_robin" if cfg.get("interleave") else "act_major")
    if order == "round_robin_known":
        items = rr(ex)[:len([c for c in ex if c])] + known + rr(ex, 1) + rr(ph)
    elif order == "round_robin":
        items = rr(ex) + rr(ph) + known
    else:
        items = [x for e, p in zip(ex, ph) for x in e + p] + known
    seen, uniq = set, []
    for it in items:
        if len(it) > 1 and it.lower not in seen:
            seen.add(it.lower)
            uniq.append(it)
    return _fit(uniq, " ", count_tokens, budget)


def flatten_raw(hist, count_tokens, budget):
    """F: unprocessed previous turns, most recent kept (left truncation)."""
    texts = [t for _, t in hist]
    out = []
    for t in reversed(texts):
        trial = " ".join([t] + out)
        if count_tokens(trial) > budget:
            break
        out.insert(0, t)
    return " ".join(out)


# ---------------- Back-end ----------------

def dedup_nbest(cands, norm):
    """Merge candidates with identical normalized text, keep the first (best-scored)."""
    seen, out = set, []
    for c in cands:
        k = norm(c["text"])
        if k in seen:
            continue
        seen.add(k)
        out.append(c)
    return out


def run_backend(lm, hist, cands, cfg):
    """cands: list of dicts with text and score (avg log-prob per token)."""
    if cfg.get("mode") == "select_only":
        return run_backend_select(lm, hist, cands, cfg)
    sys_p, usr_p = load_prompt(cfg["prompt"])
    nb = "\n".join(f"{i + 1}. [{c['score']:.3f}] {c['text']}" for i, c in enumerate(cands))
    out = lm.chat(sys_p.format, usr_p.format(history=fmt_history(hist), nbest=nb), max_new_tokens=cfg["max_new_tokens"])
    js = parse_json(out["text"])
    decision, text = "fallback_1best", cands[0]["text"] if cands else ""
    choice = None
    if isinstance(js, dict) and "text" in js:
        try:
            choice = int(js.get("choice", 0))
        except (TypeError, ValueError):
            choice = 0
        if 1 <= choice <= len(cands):
            decision, text = "select", cands[choice - 1]["text"]
        elif str(js["text"]).strip:
            decision, text = "generate", str(js["text"]).strip
    return dict(raw=out["text"], decision=decision, choice=choice, text=text, lm=out,
                generated_matches_candidate=(decision == "generate" and any(c["text"] == text for c in cands)))


def run_backend_select(lm, hist, cands, cfg):
    """Selection only: the output is always one of the ASR candidates (no free generation).
    With a single (deduplicated) candidate no LM call is made."""
    if len(cands) <= 1:
        return dict(raw="", decision="single_candidate", choice=1, text=cands[0]["text"] if cands else "",
                    lm=dict(latency_s=0.0, in_tokens=0, out_tokens=0), generated_matches_candidate=False)
    sys_p, usr_p = load_prompt(cfg["prompt"])
    nb = "\n".join(f"{i + 1}. [{c['score']:.3f}] {c['text']}" for i, c in enumerate(cands))
    out = lm.chat(sys_p.format, usr_p.format(history=fmt_history(hist), nbest=nb), max_new_tokens=8)
    m = re.search(r"\d+", out["text"])
    choice = int(m.group) if m else None
    if choice is not None and 1 <= choice <= len(cands):
        return dict(raw=out["text"], decision="select", choice=choice, text=cands[choice - 1]["text"], lm=out,
                    generated_matches_candidate=False)
    return dict(raw=out["text"], decision="fallback_1best", choice=choice, text=cands[0]["text"], lm=out,
                generated_matches_candidate=False)


def clean_spoken(text):
    """Make a spoken-style transcript (e.g. SpokenWOZ agent text: 'hello , how can i help .', '0 1 2 2 3')
    look like Whisper output before using it as a prompt: no space before punctuation, sentence-initial
    capitals and 'I', single-digit runs joined into one number."""
    t = re.sub(r"\s+([,.?!])", r"\1", " ".join(str(text).split))
    t = re.sub(r"([.?!])(\s*[.?!])+", r"\1", t)
    t = re.sub(r"\b(\d)(?:[ ,]+(?=\d\b)\d?)+", lambda m: re.sub(r"[ ,]", "", m.group(0)), t)
    t = re.sub(r"\bi\b", "I", t)
    t = re.sub(r"(^|[.?!]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper, t)
    return t
