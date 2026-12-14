"""CIV with an external LM-free acoustic judge: CTC log-likelihood (wav2vec2-large-960h-lv60-self) of h0 and of every
h_mix in runs/<cfg>/civ_spans.jsonl. Adds d_ctc (and n-token normalised d_ctc_tok) to each span; writes civ_ctc.jsonl.
CTC has no autoregressive language model, so the score difference reflects the audio, not a text prior.
  CUDA_VISIBLE_DEVICES=k [CTC_VERB=1] python scripts/civ_ctc.py CFG [CFG ...]
CTC_VERB=1: digit strings are scored under several spoken forms (default rule, digit by digit with zero/oh, cardinal,
pairs) and the best CTC likelihood is kept -> civ_ctcv.jsonl."""
import json, re, sys
from pathlib import Path
import torch, yaml
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
sys.path.insert(0, str(Path(__file__).resolve.parent.parent))
from prelude_asr.data import load_audio, load_inference  # noqa: E402

import os
VERB = os.environ.get("CTC_VERB") == "1"  # score several verbalisations of digit strings, keep the best
MID = os.environ.get("CTC_MODEL", "facebook/wav2vec2-large-960h-lv60-self")  # second judge: facebook/mms-1b-all
TAG = os.environ.get("CTC_TAG", "")
OUT = ("civ_ctcv" if VERB else "civ_ctc") + (f"_{TAG}" if TAG else "") + ".jsonl"
proc = Wav2Vec2Processor.from_pretrained(MID)
if "mms" in MID:  # multilingual MMS: English adapter + tokenizer
    proc.tokenizer.set_target_lang("eng")
    model = Wav2Vec2ForCTC.from_pretrained(MID, target_lang="eng", ignore_mismatched_sizes=True)
else:
    model = Wav2Vec2ForCTC.from_pretrained(MID)
DEV = "cuda" if torch.cuda.is_available else "cpu"
model = (model.cuda.half if DEV == "cuda" else model).eval
vocab = proc.tokenizer.get_vocab; BLANK = proc.tokenizer.pad_token_id
LOWER = not any(k in vocab for k in "ABCDEFG")  # MMS vocab is lower case
ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split
ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}


def n2w(n):
    if n < 20: return ONES[n]
    if n < 100: return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000: return ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + n2w(n % 100))
    if n < 10000 and n % 1000 == 0: return ONES[n // 1000] + " thousand"
    if 1000 <= n < 10000:  # years / times read in pairs: 1601 -> sixteen oh one
        a, b = divmod(n, 100); return n2w(a) + (" hundred" if b == 0 else (" oh " + ONES[b] if b < 10 else " " + n2w(b)))
    return " ".join(ONES[int(c)] for c in str(n))


def num_words(m):
    s, suf = m.group(1), (m.group(2) or "").lower
    w = " ".join(ONES[int(c)] for c in s) if (s.startswith("0") or len(s) > 4) else n2w(int(s))
    if suf in ("st", "nd", "rd", "th"):
        last = w.split[-1]; w = w[: -len(last)] + ORD.get(last, last.rstrip("y") + ("ieth" if last.endswith("y") else "th"))
    return " " + w + " "


def digits(s, zero="zero"):
    return " ".join(zero if c == "0" else ONES[int(c)] for c in s)


def pairs(s):  # 5563 -> fifty five sixty three
    out = []
    while s:
        k = 2 if len(s) % 2 == 0 else 1
        out.append(n2w(int(s[:k])) if not s[:k].startswith("0") or k == 1 else digits(s[:k], "oh")); s = s[k:]
    return " ".join(out)


SCHEMES = {
    "default": None,
    "digit": lambda s: digits(s),
    "digit_oh": lambda s: digits(s, "oh"),
    "cardinal": lambda s: n2w(int(s)) if len(s) <= 4 and not s.startswith("0") else digits(s),
    "pairs": lambda s: pairs(s),
}


def to_ctc(t, scheme="default"):
    if scheme != "default":
        f = SCHEMES[scheme]
        t = re.sub(r"(\d+)[.:](\d+)", lambda m: m.group(1) + " " + m.group(2), t)
        t = re.sub(r"(\d+)(st|nd|rd|th)?\b", lambda m: " " + f(m.group(1)) + " ", t, flags=re.I)
    t = t.replace("&", " and ").replace("%", " percent ").replace("$", " dollars ")
    t = re.sub(r"(\d+):(\d\d)", lambda m: f"{m.group(1)} {m.group(2)}", t)
    t = re.sub(r"(\d+)(st|nd|rd|th)?\b", num_words, t, flags=re.I)
    t = re.sub(r"[^A-Z' ]", " ", t.upper)
    return "|".join(t.split)


@torch.no_grad
def ctc_scores(audio, texts):
    if len(audio) < 1600:  # empty / very short segment: pad to 0.1 s so the conv front-end runs
        import numpy as np
        audio = np.pad(audio, (0, 1600 - len(audio)))
    x = proc(audio, sampling_rate=16000, return_tensors="pt").input_values.to(DEV, model.dtype)
    lp = model(x).logits.float.log_softmax(-1)[0]  # (T, V)
    out = []
    for t in texts:
        best = (-1e4, 1)
        for sch in (SCHEMES if VERB and re.search(r"\d", t) else ["default"]):  # marginalise the spoken form of numbers (max)
            ids = [vocab[c] for c in (to_ctc(t, sch).lower if LOWER else to_ctc(t, sch)) if c in vocab]
            if not ids:
                continue
            tgt = torch.tensor(ids, device=DEV)
            nll = torch.nn.functional.ctc_loss(lp[:, None], tgt[None], torch.tensor([lp.size(0)]), torch.tensor([len(ids)]),
                                               blank=BLANK, reduction="sum", zero_infinity=True)
            if -nll.item > best[0]:
                best = (-nll.item, len(ids))
        out.append(best)
    return out


for cp in sys.argv[1:]:
    cfg = yaml.safe_load(open(cp)); run = Path("runs") / cfg["name"]; d = cfg["data"]
    rows = [json.loads(l) for l in open(run / "civ_spans.jsonl")]
    need = {r["uid"] for r in rows if r["spans"]}
    dialogs = load_inference(d["inference_manifest"], split=d["split"])
    audio = {r["uid"]: r["audio"] for k in dialogs for r in dialogs[k] if r["uid"] in need}
    with open(run / OUT, "w") as f:
        for r in rows:
            if r["spans"]:
                sc = ctc_scores(load_audio(audio[r["uid"]]), [r["h0"]] + [s["mix"] for s in r["spans"]])
                for j, s in enumerate(r["spans"], 1):
                    s["d_ctc"] = sc[j][0] - sc[0][0]
                    s["d_ctc_tok"] = sc[j][0] / sc[j][1] - sc[0][0] / sc[0][1]
            f.write(json.dumps(r) + "\n")
    print(cfg["name"], len(need), flush=True)
