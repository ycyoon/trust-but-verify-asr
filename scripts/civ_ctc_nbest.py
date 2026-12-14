"""CTC log-likelihood of every N-best candidate (A, Fc, FcRp) of every user turn, for the CTC-rescoring baseline
(add gamma * CTC to the N-best selection score instead of verifying edits). Writes runs/<cfg>/ctc_nbest.jsonl rows
{uid, ctc: {candidate text: [loglik, n_labels]}}.
  CUDA_VISIBLE_DEVICES=k python scripts/civ_ctc_nbest.py CFG [CFG ...]"""
import json, sys
from pathlib import Path
import importlib.util as iu
sys.path.insert(0, str(Path(__file__).resolve.parent.parent))
CFGS, sys.argv = sys.argv[1:], sys.argv[:1]
spec = iu.spec_from_file_location("civ_ctc", str(Path(__file__).resolve.parent / "civ_ctc.py"))
C = iu.module_from_spec(spec); spec.loader.exec_module(C)  # loads the CTC model only
import yaml  # noqa: E402
from prelude_asr.data import load_audio, load_inference  # noqa: E402

for cp in CFGS:
    cfg = yaml.safe_load(open(cp)); run = Path("runs") / cfg["name"]; d = cfg["data"]
    texts = {}
    for src in ("A", "Fc", "FcRp"):
        for r in map(json.loads, open(run / f"lmscore_{src}.jsonl")):
            texts.setdefault(r["uid"], set).update(c["text"] for c in r["cands"])
    dialogs = load_inference(d["inference_manifest"], split=d["split"])
    audio = {r["uid"]: r["audio"] for k in dialogs for r in dialogs[k] if r["uid"] in texts}
    with open(run / "ctc_nbest.jsonl", "w") as f:
        for u, ts in texts.items:
            ts = sorted(ts); sc = C.ctc_scores(load_audio(audio[u]), ts)
            f.write(json.dumps(dict(uid=u, ctc={t: list(s) for t, s in zip(ts, sc)})) + "\n")
    print(cfg["name"], len(texts), flush=True)
