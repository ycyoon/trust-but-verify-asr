"""Added latency of the external CTC verifier (wav2vec2-large forward + one CTC loss per candidate) on the first N user
turns of a config (warm-up 10 turns dropped). Only turns with at least one context-induced edit pay the cost.
  CUDA_VISIBLE_DEVICES=k python scripts/measure_latency_ctc.py CFG N OUT_JSON"""
import json, sys, time
from pathlib import Path
import numpy as np, torch, yaml
sys.path.insert(0, str(Path(__file__).resolve.parent.parent))
sys.argv, ARGS = sys.argv[:1], sys.argv[1:]
import importlib.util as iu  # noqa: E402
spec = iu.spec_from_file_location("civ_ctc", str(Path(__file__).resolve.parent / "civ_ctc.py"))
C = iu.module_from_spec(spec); spec.loader.exec_module(C)  # loads the CTC model; its main loop sees no configs
from prelude_asr.data import load_audio, load_inference  # noqa: E402

cfg = yaml.safe_load(open(ARGS[0])); N = int(ARGS[1]); run = Path("runs") / cfg["name"]; d = cfg["data"]
sp = {r["uid"]: r for r in map(json.loads, open(run / "civ_spans.jsonl"))}
dialogs = load_inference(d["inference_manifest"], split=d["split"])
ids = sorted(dialogs)[d["dialog_offset"]:d["dialog_offset"] + d["n_dialogs"]]
turns = [r for k in ids for r in dialogs[k] if r["role"] == "user" and r["uid"] in sp][:N + 10]
t_all, ed = [], []
for i, r in enumerate(turns):
    x = sp[r["uid"]]; audio = load_audio(r["audio"])
    torch.cuda.synchronize; t0 = time.perf_counter
    if x["spans"]:
        C.ctc_scores(audio, [x["h0"]] + [s["mix"] for s in x["spans"]])
    torch.cuda.synchronize; dt = time.perf_counter - t0
    if i >= 10:
        t_all.append(dt); ed.append(bool(x["spans"]))
v, e = np.array(t_all), np.array(ed)
out = dict(cfg=cfg["name"], gpu=torch.cuda.get_device_name(0), n=len(v), edited=float(e.mean), mean_all=float(v.mean),
           median_edited=float(np.median(v[e])), p90_edited=float(np.percentile(v[e], 90)),
           mem_gb=torch.cuda.max_memory_allocated / 2**30)
print(json.dumps(out, indent=1)); json.dump(out, open(ARGS[2], "w"), indent=1)
