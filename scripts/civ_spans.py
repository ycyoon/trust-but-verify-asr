"""CIV (Context-Induced edit Verification), step 1: spans and evidence features.
For every user turn, the comparator output h0 (Fc+LM+ILM+NF) and the prediction-prompt output h1 (FcRp+LM+ILM)
are aligned word by word (normalized tokens). Every differing span is one candidate edit; h_mix = h0 with only that
span replaced by h1's words. For h0 and each h_mix the script computes, WITHOUT any prompt:
  nc   Whisper teacher-forced log-prob (audio, no context)          -> acoustic(+internal LM) evidence
  ilm  Whisper internal-LM log-prob (zero encoder output, no prompt) -> language-only part of nc
  lm   causal LM log-prob given the dialogue history                -> contextual plausibility
and span features (length, numbers, negation, words seen in the history prompt / only in the prediction prompt).
Gold is NOT read here. Output: runs/<cfg name>/civ_spans.jsonl
  CUDA_VISIBLE_DEVICES=k python scripts/civ_spans.py OUTPUTS_JSONL CFG [CFG ...]
OUTPUTS_JSONL = eval_trackB.py outputs of these configs (fields uid, fc, fr)."""
import difflib, json, os, sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve.parent.parent))
from prelude_asr import modules as M  # noqa: E402
from prelude_asr.asr import WhisperAdapter  # noqa: E402
from prelude_asr.data import load_audio, load_inference  # noqa: E402
from prelude_asr.evaluate import NEG, is_num, normalize  # noqa: E402
from prelude_asr.lm import ChatLM  # noqa: E402

HEADER = "A conversation between a USER and a SYSTEM (a booking assistant).\n"
outs = {r["uid"]: r for r in map(json.loads, open(sys.argv[1]))}
cfgs = [yaml.safe_load(open(c)) for c in sys.argv[2:]]
a, l = cfgs[0]["asr"], cfgs[0]["lm"]
asr = WhisperAdapter(a["model_id"], revision=a["revision"], dtype=a["dtype"], max_new_tokens=a["max_new_tokens"])
lm = ChatLM(os.environ.get("LM_MODEL", l["model_id"]), revision=None if os.environ.get("LM_MODEL") else l["revision"],
            dtype=l["dtype"], seed=0, device="cuda")


def nw(w):
    return normalize(w).split


def spans(h0, h1):
    """word-level opcodes between h0 and h1 (normalized comparison, raw words kept)."""
    a0, a1 = h0.split, h1.split
    sm = difflib.SequenceMatcher(a=[" ".join(nw(x)) for x in a0], b=[" ".join(nw(x)) for x in a1], autojunk=False)
    res = []
    for op, i1, i2, j1, j2 in sm.get_opcodes:
        if op == "equal":
            continue
        mix = " ".join(a0[:i1] + a1[j1:j2] + a0[i2:])
        if normalize(mix) == normalize(h0):
            continue
        res.append(dict(i1=i1, i2=i2, j1=j1, j2=j2, old=" ".join(a0[i1:i2]), new=" ".join(a1[j1:j2]), mix=mix))
    return res


for cfg in cfgs:
    run = Path("runs") / cfg["name"]; d = cfg["data"]
    dialogs = load_inference(d["inference_manifest"], split=d["split"])
    ids = sorted(dialogs)[d["dialog_offset"]:d["dialog_offset"] + d["n_dialogs"]]
    pA = {r["uid"]: r["cands"][0]["text"] for r in map(json.loads, open(run / "asr_A.jsonl"))}
    pFc = {r["uid"]: r["prompt"] for r in map(json.loads, open(run / "asr_Fc.jsonl"))}
    pFr = {r["uid"]: r["prompt"] for r in map(json.loads, open(run / "asr_FcRp.jsonl"))}
    rows = []
    for k in ids:
        for i, r in enumerate(dialogs[k]):
            u = r["uid"]
            if r["role"] != "user" or u not in outs:
                continue
            h0, h1 = outs[u]["fc"], outs[u]["fr"]
            sp = spans(h0, h1) if normalize(h0) != normalize(h1) else []
            if not sp:
                rows.append(dict(uid=u, h0=h0, h1=h1, spans=[]))
                continue
            audio = load_audio(r["audio"])
            texts = [h0] + [s["mix"] for s in sp]
            nc = asr.rescore(audio, texts=texts)
            il = asr.rescore(audio, texts=texts, ilm=True)
            hh = M.history_turns(dialogs[k], i, pA, cfg["history"]["max_turns"])
            ctx = HEADER + "".join(f"{ro}: {t}\n" for ro, t in hh) + "USER:"
            ls = lm.score_continuations(ctx, texts)
            hist_w = set(normalize(pFc.get(u, "")).split); pred_w = set(normalize(pFr.get(u, "")).split) - hist_w
            for j, s in enumerate(sp, 1):
                new_w = nw(s["new"]); old_w = nw(s["old"])
                s.update(d_nc=nc[j]["logprob_sum"] - nc[0]["logprob_sum"], d_ilm=il[j]["logprob_sum"] - il[0]["logprob_sum"],
                         d_lm=ls[j]["lm_sum"] - ls[0]["lm_sum"], n_new=len(new_w), n_old=len(old_w),
                         num=any(is_num(w) for w in new_w + old_w), neg=any(w in NEG for w in new_w + old_w),
                         new_in_hist=sum(w in hist_w for w in new_w), new_in_pred=sum(w in pred_w for w in new_w))
            rows.append(dict(uid=u, h0=h0, h1=h1, spans=sp))
    with open(run / "civ_spans.jsonl", "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    print(cfg["name"], "turns", len(rows), "spans", sum(len(x["spans"]) for x in rows), flush=True)
