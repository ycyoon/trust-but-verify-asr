"""OWSM v3.1 decoding with the track B context material . Runs in the ESPnet env
(.venv_owsm_*). Writes runs/<name>/asr_{A,Fc,FcRp}.jsonl in the same format as run_pipeline.py (cands: text,
tokens, beam_score = hypothesis score / tokens) plus ilm_{src}.jsonl with ilm_norm 0 (no ILM correction, mu = 0).
  CUDA_VISIBLE_DEVICES=k python scripts/owsm_decode.py CFG A      (pass 1: no prompt; its 1-best = frozen history)
  CUDA_VISIBLE_DEVICES=k python scripts/owsm_decode.py CFG ctx    (pass 2: Fc, FcRp; needs asr_A.jsonl + retrieval file)"""
import json, os, re, socket, sys, time
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve.parent.parent))
from prelude_asr import modules as M  # noqa: E402
from prelude_asr.data import load_audio, load_inference  # noqa: E402
from prelude_asr.retrieval import SlotFiller  # noqa: E402

MODEL, BEAM, NBEST, BUDGET = "espnet/owsm_v3.1_ebf", 5, 5, 96
cfg = yaml.safe_load(open(sys.argv[1])); stage = sys.argv[2]
run = Path("runs") / cfg["name"]; run.mkdir(parents=True, exist_ok=True)
d = cfg["data"]
dialogs = load_inference(d["inference_manifest"], split=d["split"])
ids = sorted(dialogs)[d["dialog_offset"]:d["dialog_offset"] + d["n_dialogs"]]
items = [(k, i) for k in ids for i, r in enumerate(dialogs[k]) if r["role"] == "user"]
if os.environ.get("OWSM_SMOKE"):  # API smoke test: first N turns, outputs to runs/<name>/smoke/
    items = items[:int(os.environ["OWSM_SMOKE"])]; run = run / "smoke"; run.mkdir(exist_ok=True)

from espnet2.bin.s2t_inference import Speech2Text  # noqa: E402
DEV = os.environ.get("OWSM_DEVICE", "cuda")  # cpu only for the API smoke test
MAXLEN = float(os.environ.get("OWSM_MAXLEN_RATIO", "0.0"))  # rerun: 0.3 (~7.5 tokens/s of audio)
REP_GUARD = os.environ.get("OWSM_REP_GUARD") == "1"           # rerun: drop / collapse degenerate repetitions
s2t = Speech2Text.from_pretrained(MODEL, device=DEV, beam_size=BEAM, nbest=NBEST, lang_sym="<eng>", task_sym="<asr>",
                                  maxlenratio=MAXLEN)
_REP = re.compile(r"(\b[\w']+\b)(?:[\s,.\-]+\1\b){5,}", re.I)


def degenerate(t):
    return bool(_REP.search(t))


def collapse(t):
    return re.sub(r"\s+", " ", _REP.sub(lambda m: m.group(1), t)).strip
count = lambda t: len(s2t.tokenizer.text2tokens(t))


def fit_left(text, budget):
    """keep the most recent words so that the prompt is at most `budget` subword tokens"""
    w = text.split
    while w and count(" ".join(w)) > budget:
        w = w[1:]
    return " ".join(w)


def decode(audio, prompt):
    t0 = time.perf_counter
    res = s2t(audio, text_prev=prompt if prompt else "<na>")
    if DEV == "cuda":
        torch.cuda.synchronize
    cands = []
    for r in res[:NBEST]:
        text, hyp = r[0], r[-1]
        toks = [int(x) for x in r[2]]
        sc = float(hyp.score)
        cands.append(dict(text=re.sub(r"\s+", " ", re.sub(r"<[^>]*>", " ", text)).strip, tokens=toks, beam_score=sc / max(len(toks), 1)))
    if REP_GUARD and cands:
        good = [c for c in cands if not degenerate(c["text"])]
        cands = good if good else [dict(cands[0], text=collapse(cands[0]["text"]))]
    return cands, time.perf_counter - t0


def dump(name, rows):
    with open(run / name, "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")


def fake_ilm(src, rows):
    dump(f"ilm_{src}.jsonl", [dict(uid=x["uid"], source=src, cands=[dict(text=c["text"], ilm_sum=0.0, ilm_norm=0.0)
                                                                   for c in x["cands"]]) for x in rows])


env = dict(host=socket.gethostname, gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), torch=torch.__version__,
           gpu_name=torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu", model=MODEL, maxlenratio=MAXLEN, rep_guard=REP_GUARD, stage=stage, time=time.strftime("%F %T"))
if stage == "A":
    rows = []
    for k, i in items:
        r = dialogs[k][i]; audio = load_audio(r["audio"])
        cands, dt = decode(audio, "")
        rows.append(dict(uid=r["uid"], system="A", prompt="", audio_s=len(audio) / 16000, cands=cands, latency_s=dt))
    dump("asr_A.jsonl", rows); fake_ilm("A", rows)
else:
    past = {r["uid"]: (r["cands"][0]["text"] if r["cands"] else "") for r in map(json.loads, open(run / "asr_A.jsonl"))}
    rf = cfg["bias"].get("retrieval_file", "retrieval_spokenwoz.jsonl")
    retr = {r["uid"]: r for r in map(json.loads, open(run / rf))}
    filler = SlotFiller("data/raw/spokenwoz/train/db/value_set.json")
    out = {"Fc": [], "FcRp": []}
    for k, i in items:
        r = dialogs[k][i]; audio = load_audio(r["audio"])
        hh = M.history_turns(dialogs[k], i, past, cfg["history"]["max_turns"])
        h = [(ro, M.clean_spoken(t) if ro == "SYSTEM" else t) for ro, t in hh]
        p_fc = fit_left(" ".join(t for _, t in h), BUDGET)
        ph = fit_left(" ".join(t for _, t in h), BUDGET // 2)
        vals = filler.values(" ".join(t for _, t in hh))
        rs = [M.clean_spoken(filler.fill(x, vals)) for x in retr.get(r["uid"], {}).get("cands", [])[:12]]
        rs = [x if x.endswith((".", "?", "!")) else x + "." for x in rs if x]
        p_fr = ph
        for x in rs:  # same recipe as FcRp: append retrieved replies while the total stays within the budget
            if count((p_fr + " " + x).strip) > BUDGET:
                break
            p_fr = (p_fr + " " + x).strip
        for s, p in (("Fc", p_fc), ("FcRp", p_fr)):
            cands, dt = decode(audio, p)
            out[s].append(dict(uid=r["uid"], system=s, prompt=p, audio_s=len(audio) / 16000, cands=cands, latency_s=dt))
    for s, rows in out.items:
        dump(f"asr_{s}.jsonl", rows); fake_ilm(s, rows)
with open(run / "env_log_owsm.jsonl", "a") as f:
    f.write(json.dumps(env) + "\n")
print("done", stage, len(items))
