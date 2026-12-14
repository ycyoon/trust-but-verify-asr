"""Minimal recovery (RQ3). Inference-only: uses ASR logs, never gold.

1. keep the context-conditioned candidates and the no-context (A) candidates;
2. merge and deduplicate (normalized text);
3. every candidate already carries a teacher-forced score under the SAME no-context
   Whisper condition (nc_logprob_norm, computed in the asr stages) - scores obtained under
   different prompts are never compared directly;
4. keep the context system's output unless its no-context score falls more than tau below
   the no-context 1-best's; otherwise revert to the no-context 1-best;
5. log the decision and its evidence.

These are end-to-end Whisper scores (include its internal LM), not acoustic likelihoods.
"""


def nc_score_of(text, pools, norm):
    """No-context avg log-prob of `text` looked up among logged candidates (None if absent)."""
    k = norm(text)
    for pool in pools:
        for c in pool:
            if norm(c["text"]) == k:
                return c["nc_logprob_norm"]
    return None


def recover(ctx_text, ctx_pool, base_pool, tau, norm):
    base1 = base_pool[0]
    merged, seen = [], set
    for src, pool in (("ctx", ctx_pool), ("base", base_pool)):
        for c in pool:
            k = norm(c["text"])
            if k not in seen:
                seen.add(k)
                merged.append(dict(text=c["text"], src=src, nc=c["nc_logprob_norm"]))
    s_ctx = nc_score_of(ctx_text, [ctx_pool, base_pool], norm)
    s_base = base1["nc_logprob_norm"]
    if s_ctx is None:
        decision = "keep_unscored"  # e.g. back-end text not among ASR candidates
        out = ctx_text
    elif norm(ctx_text) == norm(base1["text"]):
        decision, out = "agree", ctx_text
    elif s_ctx < s_base - tau:
        decision, out = "revert_to_base", base1["text"]
    else:
        decision, out = "keep_ctx", ctx_text
    return dict(text=out, decision=decision, nc_ctx=s_ctx, nc_base=s_base, tau=tau, n_merged=len(merged))
