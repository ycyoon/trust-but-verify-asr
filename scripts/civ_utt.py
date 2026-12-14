"""CIV ablation (utterance level): the same evidence, but for the whole h1 vs h0 instead of each span.
For every user turn with at least one CIV span: no-prompt Whisper log-prob and ILM log-prob of h0 and h1.
Output runs/<cfg>/civ_utt.jsonl rows {uid, d_nc, d_ilm} (h1 - h0). Gold is not read.
  CUDA_VISIBLE_DEVICES=k python scripts/civ_utt.py CFG [CFG ...]"""
import json, sys
from pathlib import Path
import yaml
sys.path.insert(0, str(Path(__file__).resolve.parent.parent))
from prelude_asr.asr import WhisperAdapter  # noqa: E402
from prelude_asr.data import load_audio, load_inference  # noqa: E402

cfgs = [yaml.safe_load(open(c)) for c in sys.argv[1:]]
a = cfgs[0]["asr"]
asr = WhisperAdapter(a["model_id"], revision=a["revision"], dtype=a["dtype"], max_new_tokens=a["max_new_tokens"])
for cfg in cfgs:
    run = Path("runs") / cfg["name"]; d = cfg["data"]
    sp = {r["uid"]: r for r in map(json.loads, open(run / "civ_spans.jsonl")) if r["spans"]}
    dialogs = load_inference(d["inference_manifest"], split=d["split"])
    audio = {r["uid"]: r["audio"] for k in dialogs for r in dialogs[k] if r["uid"] in sp}
    with open(run / "civ_utt.jsonl", "w") as f:
        for u, r in sp.items:
            au = load_audio(audio[u]); t = [r["h0"], r["h1"]]
            nc = asr.rescore(au, texts=t); il = asr.rescore(au, texts=t, ilm=True)
            f.write(json.dumps(dict(uid=u, d_nc=nc[1]["logprob_sum"] - nc[0]["logprob_sum"],
                                    d_ilm=il[1]["logprob_sum"] - il[0]["logprob_sum"])) + "\n")
    print(cfg["name"], len(sp), flush=True)
