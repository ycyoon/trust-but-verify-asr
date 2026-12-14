"""CIV cost: added latency of the verification step (CIV-ac: no-prompt teacher-forced Whisper log-prob of h0 and every
h_mix, with and without encoder output). Measured on the first N user turns of a config (all turns, edited or not).
  full    : features + encoder + 2 decoder passes (what scripts/civ_spans.py does, minus the LM)
  cached  : encoder output reused from the no-prompt decode (A) -> 2 decoder passes only
Alignment/span extraction (CPU, difflib) is timed too.
  CUDA_VISIBLE_DEVICES=k python scripts/measure_latency_civ.py CFG N OUT_JSON"""
import difflib, json, sys, time
from pathlib import Path
import numpy as np, torch, yaml
sys.path.insert(0, str(Path(__file__).resolve.parent.parent))
from prelude_asr.asr import WhisperAdapter  # noqa: E402
from prelude_asr.data import load_audio, load_inference  # noqa: E402

cfg = yaml.safe_load(open(sys.argv[1])); N = int(sys.argv[2]); run = Path("runs") / cfg["name"]
a = cfg["asr"]; asr = WhisperAdapter(a["model_id"], revision=a["revision"], dtype=a["dtype"], max_new_tokens=a["max_new_tokens"])
sp = {r["uid"]: r for r in map(json.loads, open(run / "civ_spans.jsonl"))}
d = cfg["data"]; dialogs = load_inference(d["inference_manifest"], split=d["split"])
ids = sorted(dialogs)[d["dialog_offset"]:d["dialog_offset"] + d["n_dialogs"]]
turns = [r for k in ids for r in dialogs[k] if r["role"] == "user" and r["uid"] in sp][:N + 10]


def dec(enc, texts):
    tl = [asr.tok.encode(" " + t.strip, add_special_tokens=False) if t.strip else [] for t in texts]
    seqs = [asr.prefix + x + [asr.eot] for x in tl]; L = max(map(len, seqs))
    ids_ = torch.full((len(seqs), L), asr.eot, dtype=torch.long, device=asr.device)
    for j, s in enumerate(seqs):
        ids_[j, :len(s)] = torch.tensor(s)
    return asr.model(encoder_outputs=(enc.expand(len(seqs), -1, -1),), decoder_input_ids=ids_[:, :-1]).logits.float.log_softmax(-1)


res = dict(full=[], cached=[], align=[], edited=[])
with torch.no_grad:
    for i, r in enumerate(turns):
        x = sp[r["uid"]]; t0 = time.perf_counter
        sm = difflib.SequenceMatcher(a=x["h0"].split, b=x["h1"].split, autojunk=False).get_opcodes
        t_al = time.perf_counter - t0
        texts = [x["h0"]] + [s["mix"] for s in x["spans"]]
        audio = load_audio(r["audio"])
        torch.cuda.synchronize; t0 = time.perf_counter
        if x["spans"]:
            asr.rescore(audio, texts=texts); asr.rescore(audio, texts=texts, ilm=True)
        torch.cuda.synchronize; t_full = time.perf_counter - t0
        enc = asr.model.model.encoder(asr.features(audio)).last_hidden_state  # available from the A decode
        torch.cuda.synchronize; t0 = time.perf_counter
        if x["spans"]:
            dec(enc, texts); dec(torch.zeros_like(enc), texts)
        torch.cuda.synchronize; t_c = time.perf_counter - t0
        if i >= 10:
            res["full"].append(t_full); res["cached"].append(t_c); res["align"].append(t_al); res["edited"].append(bool(x["spans"]))
e = np.array(res["edited"]); out = dict(cfg=cfg["name"], gpu=torch.cuda.get_device_name(0), n=len(e), edited=float(e.mean))
for k in ("full", "cached", "align"):
    v = np.array(res[k]); out[k] = dict(median_all=float(np.median(v)), mean_all=float(v.mean),
                                        median_edited=float(np.median(v[e])) if e.any else 0, p90_edited=float(np.percentile(v[e], 90)) if e.any else 0)
print(json.dumps(out, indent=1)); json.dump(out, open(sys.argv[3], "w"), indent=1)
