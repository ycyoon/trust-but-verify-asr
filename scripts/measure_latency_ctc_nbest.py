"""Added latency of CTC N-best rescoring (all Fc + FcRp candidates of every user turn) and of rescoring + span verification
of the rescored output's edits (one wav2vec2 forward shared), next to span verification alone, on the first N user turns
of a config (warm-up 10 turns dropped; each variant 3 times per turn in rotating order, median).
  CUDA_VISIBLE_DEVICES=k python scripts/measure_latency_ctc_nbest.py CFG N OUT_JSON"""
import json, sys, time
from pathlib import Path
import numpy as np, torch, yaml
sys.path.insert(0, str(Path(__file__).resolve.parent.parent))
sys.argv, ARGS = sys.argv[:1], sys.argv[1:]
import importlib.util as iu  # noqa: E402
spec = iu.spec_from_file_location("civ_ctc", str(Path(__file__).resolve.parent / "civ_ctc.py"))
C = iu.module_from_spec(spec); spec.loader.exec_module(C)
from prelude_asr.data import load_audio, load_inference  # noqa: E402
F = torch.nn.functional


@torch.no_grad
def emis(audio):
    if len(audio) < 1600:
        audio = np.pad(audio, (0, 1600 - len(audio)))
    x = C.proc(audio, sampling_rate=16000, return_tensors="pt").input_values.to(C.DEV, C.model.dtype)
    return C.model(x).logits.float.log_softmax(-1)[0]


@torch.no_grad
def losses(lp, texts):
    out = []
    for t in texts:
        ids = [C.vocab[c] for c in C.to_ctc(t) if c in C.vocab] or [C.BLANK + 1]
        out.append(-F.ctc_loss(lp[:, None], torch.tensor(ids, device=C.DEV)[None], torch.tensor([lp.size(0)]),
                               torch.tensor([len(ids)]), blank=C.BLANK, reduction="sum", zero_infinity=True).item)
    return out


cfg = yaml.safe_load(open(ARGS[0])); N = int(ARGS[1]); run = Path("runs") / cfg["name"]; d = cfg["data"]
cands = {}
for src in ("Fc", "FcRp"):
    for r in map(json.loads, open(run / f"lmscore_{src}.jsonl")):
        cands.setdefault(r["uid"], set).update(c["text"] for c in r["cands"])
sp = {r["uid"]: r for r in map(json.loads, open(run / "civ_spans.jsonl"))}
pool = {r["uid"]: r for r in map(json.loads, open(run / "ctcpair_pool.jsonl"))}
dialogs = load_inference(d["inference_manifest"], split=d["split"])
ids = sorted(dialogs)[d["dialog_offset"]:d["dialog_offset"] + d["n_dialogs"]]
turns = [r for k in ids for r in dialogs[k] if r["role"] == "user" and r["uid"] in cands and r["uid"] in sp and r["uid"] in pool][:N + 10]
T = {"verify": [], "rescore": [], "rescore+verify": []}; nc, npe, ne = [], [], []


def tick(f):
    torch.cuda.synchronize; t0 = time.perf_counter; f; torch.cuda.synchronize; return time.perf_counter - t0


for i, r in enumerate(turns):
    u = r["uid"]; audio = load_audio(r["audio"]); cs = sorted(cands[u]); s, p = sp[u], pool[u]
    def rv(verify):
        lp = emis(audio); losses(lp, cs)
        if verify and p["spans"]:
            losses(lp, [p["h0"]] + [x["mix"] for x in p["spans"]])
    fs = [lambda: s["spans"] and losses(emis(audio), [s["h0"]] + [x["mix"] for x in s["spans"]]), lambda: rv(False), lambda: rv(True)]
    rec = [[], [], []]
    for rep in range(3):  # 3 repetitions in rotating order; per-turn median
        for j in range(3):
            k = (j + rep + i) % 3; rec[k].append(tick(fs[k]))
    v, a, b = (float(np.median(x)) for x in rec)
    if i >= 10:
        T["verify"].append(v); T["rescore"].append(a); T["rescore+verify"].append(b)
        nc.append(len(cs)); npe.append(bool(p["spans"])); ne.append(bool(s["spans"]))
out = dict(cfg=cfg["name"], gpu=torch.cuda.get_device_name(0), n=len(nc), cands_mean=float(np.mean(nc)),
           edited_verify=float(np.mean(ne)), edited_pool=float(np.mean(npe)), mem_gb=torch.cuda.max_memory_allocated / 2**30)
for k, x in T.items:
    x = np.array(x); m = np.array(ne) if k == "verify" else np.ones(len(x), bool)
    out[k] = dict(mean_all=float(x.mean), median_paid=float(np.median(x[m])), p90_paid=float(np.percentile(x[m], 90)))
print(json.dumps(out, indent=1)); json.dump(out, open(ARGS[2], "w"), indent=1)
