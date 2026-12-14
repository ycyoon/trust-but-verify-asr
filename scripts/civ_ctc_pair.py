"""CTC verification for another kind of context: edits that the history prompt (Fc+LM+ILM+NF, field 'fc') makes to the
context-free output (A+LM+ILM, field 'base'). Same span extraction and CTC judge as civ_spans.py / civ_ctc.py.
Writes runs/<cfg>/ctcpair_base_fc.jsonl rows {uid, h0, h1, spans:[{i1,i2,j1,j2,old,new,mix,d_ctc}]}.
  CUDA_VISIBLE_DEVICES=k python scripts/civ_ctc_pair.py OUTPUTS_JSONL CFG [CFG ...]"""
import difflib, json, os, sys
from pathlib import Path
import importlib.util as iu
sys.path.insert(0, str(Path(__file__).resolve.parent.parent))
OUTS, CFGS, sys.argv = sys.argv[1], sys.argv[2:], sys.argv[:1]
spec = iu.spec_from_file_location("civ_ctc", str(Path(__file__).resolve.parent / "civ_ctc.py"))
C = iu.module_from_spec(spec); spec.loader.exec_module(C)
import yaml  # noqa: E402
from prelude_asr.data import load_audio, load_inference  # noqa: E402
from prelude_asr.evaluate import normalize  # noqa: E402

nw = lambda w: normalize(w).split


def spans(h0, h1):
    a0, a1 = h0.split, h1.split
    sm = difflib.SequenceMatcher(a=[" ".join(nw(x)) for x in a0], b=[" ".join(nw(x)) for x in a1], autojunk=False)
    res = []
    for op, i1, i2, j1, j2 in sm.get_opcodes:
        if op == "equal":
            continue
        mix = " ".join(a0[:i1] + a1[j1:j2] + a0[i2:])
        if normalize(mix) != normalize(h0):
            res.append(dict(i1=i1, i2=i2, j1=j1, j2=j2, old=" ".join(a0[i1:i2]), new=" ".join(a1[j1:j2]), mix=mix))
    return res


outs = {r["uid"]: r for r in map(json.loads, open(OUTS))}
for cp in CFGS:
    cfg = yaml.safe_load(open(cp)); run = Path("runs") / cfg["name"]; d = cfg["data"]
    dialogs = load_inference(d["inference_manifest"], split=d["split"])
    ids = sorted(dialogs)[d["dialog_offset"]:d["dialog_offset"] + d["n_dialogs"]]
    with open(run / f"ctcpair_{os.environ.get('PAIR_TAG', 'base_fc')}.jsonl", "w") as f:
        for k in ids:
            for r in dialogs[k]:
                u = r["uid"]
                if r["role"] != "user" or u not in outs:
                    continue
                h0, h1 = outs[u]["base"], outs[u]["fc"]
                sp = spans(h0, h1) if normalize(h0) != normalize(h1) else []
                if sp:
                    sc = C.ctc_scores(load_audio(r["audio"]), [h0] + [s["mix"] for s in sp])
                    for j, s in enumerate(sp, 1):
                        s["d_ctc"] = sc[j][0] - sc[0][0]
                f.write(json.dumps(dict(uid=u, h0=h0, h1=h1, spans=sp)) + "\n")
    print(cfg["name"], flush=True)
