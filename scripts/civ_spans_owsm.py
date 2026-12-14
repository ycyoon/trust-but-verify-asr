"""CIV step 1 for OWSM v3.1 (ESPnet env): same spans as scripts/civ_spans.py, evidence from OWSM itself.
  nc   teacher-forced log P(text + <eos> | audio, no prompt), primer <sos> <eng> <asr> <notimestamps>
  ilm  same with the encoder output replaced by zeros
d_lm is not computed (set to 0): only CIV-nc / CIV-ac / CIV-acf are meaningful for these runs.
  CUDA_VISIBLE_DEVICES=k python scripts/civ_spans_owsm.py OUTPUTS_JSONL CFG [CFG ...]"""
import difflib, json, sys
from pathlib import Path
import torch, yaml
sys.path.insert(0, str(Path(__file__).resolve.parent.parent))
from prelude_asr.data import load_audio, load_inference  # noqa: E402
from prelude_asr.evaluate import NEG, is_num, normalize  # noqa: E402
from espnet2.bin.s2t_inference import Speech2Text  # noqa: E402
import os
DEV = os.environ.get("OWSM_DEVICE", "cuda")

s2t = Speech2Text.from_pretrained("espnet/owsm_v3.1_ebf", device=DEV, beam_size=1, lang_sym="<eng>", task_sym="<asr>")
M_ = s2t.s2t_model; t2i = s2t.converter.token2id
PRIMER = [M_.sos, t2i["<eng>"], t2i["<asr>"], t2i[s2t.preprocessor_conf["notime_symbol"]]]
outs = {r["uid"]: r for r in map(json.loads, open(sys.argv[1]))}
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


@torch.no_grad
def score(enc, texts):
    seqs = [PRIMER + s2t.converter.tokens2ids(s2t.tokenizer.text2tokens(t)) + [M_.eos] for t in texts]
    L = max(map(len, seqs)) - 1; B = len(seqs)
    ys = torch.full((B, L), M_.eos, dtype=torch.long, device=DEV)
    for j, s in enumerate(seqs):
        ys[j, :len(s) - 1] = torch.tensor(s[:-1])
    lens = torch.tensor([len(s) - 1 for s in seqs], device=DEV)
    e = enc.expand(B, -1, -1); el = torch.full((B,), e.size(1), dtype=torch.long, device=DEV)
    lp = M_.decoder(e, el, ys, lens)[0].float.log_softmax(-1)
    res = []
    for j, s in enumerate(seqs):
        st = len(PRIMER); tgt = torch.tensor(s[st:], device=DEV)
        res.append(lp[j, st - 1:len(s) - 1].gather(-1, tgt[:, None]).sum.item)
    return res


for cp in sys.argv[2:]:
    cfg = yaml.safe_load(open(cp)); run = Path("runs") / cfg["name"]; d = cfg["data"]
    dialogs = load_inference(d["inference_manifest"], split=d["split"])
    ids = sorted(dialogs)[d["dialog_offset"]:d["dialog_offset"] + d["n_dialogs"]]
    pFc = {r["uid"]: r["prompt"] for r in map(json.loads, open(run / "asr_Fc.jsonl"))}
    pFr = {r["uid"]: r["prompt"] for r in map(json.loads, open(run / "asr_FcRp.jsonl"))}
    rows = []
    for k in ids:
        for r in dialogs[k]:
            u = r["uid"]
            if r["role"] != "user" or u not in outs:
                continue
            h0, h1 = outs[u]["fc"], outs[u]["fr"]
            sp = spans(h0, h1) if normalize(h0) != normalize(h1) else []
            if sp:
                sp_t = torch.tensor(load_audio(r["audio"])).unsqueeze(0).to(getattr(torch, s2t.dtype))
                enc, _ = s2t._encode(sp_t, None, "<eng>", "<asr>")
                texts = [h0] + [s["mix"] for s in sp]
                nc = score(enc, texts); il = score(torch.zeros_like(enc), texts)
                hist_w = set(normalize(pFc.get(u, "")).split); pred_w = set(normalize(pFr.get(u, "")).split) - hist_w
                for j, s in enumerate(sp, 1):
                    new_w, old_w = nw(s["new"]), nw(s["old"])
                    s.update(d_nc=nc[j] - nc[0], d_ilm=il[j] - il[0], d_lm=0.0, n_new=len(new_w), n_old=len(old_w),
                             num=any(is_num(w) for w in new_w + old_w), neg=any(w in NEG for w in new_w + old_w),
                             new_in_hist=sum(w in hist_w for w in new_w), new_in_pred=sum(w in pred_w for w in new_w))
            rows.append(dict(uid=u, h0=h0, h1=h1, spans=sp))
    with open(run / "civ_spans.jsonl", "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    print(cfg["name"], len(rows), sum(len(x["spans"]) for x in rows), flush=True)
