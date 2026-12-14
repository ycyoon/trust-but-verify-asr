"""Stage-wise inference runner (frozen-history mode). Never reads gold files.

  python scripts/run_pipeline.py configs/smoke_v1.yaml asr_base   # A: no-context N-best
  python scripts/run_pipeline.py configs/smoke_v1.yaml front      # C/D front-end LM (+ F prompts)
  python scripts/run_pipeline.py configs/smoke_v1.yaml asr_ctx    # C/D/F prompted N-best + no-context rescoring
  python scripts/run_pipeline.py configs/smoke_v1.yaml back       # back-end LM for *+post systems
Each stage loads one model, so stages can run on a shared GPU one after another.
"""
import json
import os
import re
import platform
import subprocess
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve.parent.parent))
from prelude_asr.gpu import pick_gpu  # noqa: E402

cfg = yaml.safe_load(open(sys.argv[1]))
stage = sys.argv[2]
if "CUDA_VISIBLE_DEVICES" in os.environ:  # explicit placement (e.g. sharded jobs, multi-GPU LM)
    gpu, free = os.environ["CUDA_VISIBLE_DEVICES"], None
else:
    gpu, free = pick_gpu(9000 if stage in ("front", "back") else 6000)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

import torch  # noqa: E402
from prelude_asr import modules as M  # noqa: E402
from prelude_asr.data import load_audio, load_inference  # noqa: E402
from prelude_asr.evaluate import normalize  # noqa: E402

out_dir = Path("runs") / cfg["name"]
out_dir.mkdir(parents=True, exist_ok=True)
dcfg = cfg["data"]
dialogs = load_inference(dcfg["inference_manifest"], split=dcfg["split"])
ids = sorted(dialogs)[dcfg["dialog_offset"]:dcfg["dialog_offset"] + dcfg["n_dialogs"]]
dialogs = {d: dialogs[d] for d in ids}
user_items = [(d, i) for d in ids for i, r in enumerate(dialogs[d]) if r["role"] == "user"]
ALL_USER_ITEMS = list(user_items)
SHARD = os.environ.get("SHARD")  # "k/n": front stage only, processes user_items[k::n]
if SHARD:
    assert stage == "front", "sharding is only supported for the front stage"
    _k, _n = map(int, SHARD.split("/"))
    user_items = user_items[_k::_n]


def dump(name, rows):
    with open(out_dir / name, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def load(name):
    with open(out_dir / name) as f:
        return {r["uid"]: r for r in map(json.loads, f)}


def log_env:
    info = dict(stage=stage, time=time.strftime("%Y-%m-%d %H:%M:%S"), host=platform.node, gpu_index=gpu,
                gpu_free_mib_at_start=free, torch=torch.__version__, cuda=torch.version.cuda,
                gpu_name=torch.cuda.get_device_name(0), config=cfg, dialogs=ids, n_user_utts=len(user_items),
                peak_gpu_mem_gb=round(torch.cuda.max_memory_allocated / 1e9, 3))
    try:
        info["nvidia_driver"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]).decode.split[0]
    except Exception:
        pass
    with open(out_dir / "env_log.jsonl", "a") as f:
        f.write(json.dumps(info) + "\n")


def make_asr:
    from prelude_asr.asr import WhisperAdapter
    a = cfg["asr"]
    return WhisperAdapter(a["model_id"], revision=a["revision"], dtype=a["dtype"], max_new_tokens=a["max_new_tokens"])


def make_lm:
    from prelude_asr.lm import ChatLM
    l = cfg["lm"]
    if os.environ.get("LM_MODEL"):  # rescoring LM override (local fine-tuned model directory)
        return ChatLM(os.environ["LM_MODEL"], revision=None, dtype=l["dtype"], seed=cfg["seed"],
                      device=os.environ.get("LM_DEVICE", l.get("device", "cuda")))
    return ChatLM(l["model_id"], revision=l["revision"], dtype=l["dtype"], seed=cfg["seed"],
                  device=os.environ.get("LM_DEVICE", l.get("device", "cuda")))


def past_asr_map:
    """Frozen history: baseline (A) 1-best for every user turn.
    history.source == oracle_gold_DIAGNOSTIC replaces PAST user turns by their reference
    transcripts (diagnostic upper bound only; the current turn's reference is never used
    because history_turns only reads turns with a smaller turn_id)."""
    if cfg["history"]["source"] == "oracle_gold_DIAGNOSTIC":
        from prelude_asr.data import load_gold
        return {u: g["ref"] for u, g in load_gold(cfg["data"]["gold"]).items}
    assert cfg["history"]["source"] == "frozen_A_1best"
    base = load("asr_A.jsonl")
    return {u: r["cands"][0]["text"] for u, r in base.items}


def hist_for(d, i):
    return M.history_turns(dialogs[d], i, past_asr_map_cache, cfg["history"]["max_turns"])


if stage == "asr_base":
    asr = make_asr
    a = cfg["asr"]
    asr.transcribe(load_audio(dialogs[user_items[0][0]][user_items[0][1]]["audio"]))  # warm-up
    rows = []
    for d, i in user_items:
        r = dialogs[d][i]
        audio = load_audio(r["audio"])
        o = asr.transcribe(audio, None, a["num_beams"], a["nbest"])
        rs = asr.rescore(audio, token_lists=[c["tokens"] for c in o["cands"]])
        for c, s in zip(o["cands"], rs):
            c["nc_logprob_sum"], c["nc_logprob_norm"] = s["logprob_sum"], s["logprob_norm"]
        rows.append(dict(uid=r["uid"], system="A", prompt="", audio_s=len(audio) / 16000, **o))
    dump("asr_A.jsonl", rows)
    log_env

elif stage == "asr_base10":
    # equal total search budget comparator for recovery (G decodes twice with beam 5)
    asr = make_asr
    a = cfg["asr"]
    asr.transcribe(load_audio(dialogs[user_items[0][0]][user_items[0][1]]["audio"]))  # warm-up
    rows = []
    for d, i in user_items:
        r = dialogs[d][i]
        audio = load_audio(r["audio"])
        o = asr.transcribe(audio, None, 2 * a["num_beams"], 2 * a["nbest"])
        rs = asr.rescore(audio, token_lists=[c["tokens"] for c in o["cands"]])
        for c, s in zip(o["cands"], rs):
            c["nc_logprob_sum"], c["nc_logprob_norm"] = s["logprob_sum"], s["logprob_norm"]
        rows.append(dict(uid=r["uid"], system="A10", prompt="", audio_s=len(audio) / 16000, **o))
    dump("asr_A10.jsonl", rows)
    log_env

elif stage == "front":
    past_asr_map_cache = past_asr_map
    lm = make_lm
    lm.chat("You are helpful.", "Say ok.", max_new_tokens=4)  # warm-up
    rows = []
    for d, i in user_items:
        r = dialogs[d][i]
        h = hist_for(d, i)
        kw = M.run_keywords(lm, h, cfg["front"]["keywords"])
        st = M.run_structured(lm, h, cfg["front"]["structured"])
        rows.append(dict(uid=r["uid"], history=h, keywords=kw, structured=st))
        print(r["uid"], "kw_ok", kw["parse_ok"], "struct_ok", st["parse_ok"],
              f"{kw['lm']['latency_s']:.2f}s {st['lm']['latency_s']:.2f}s", flush=True)
    dump(f"front.shard{_k}of{_n}.jsonl" if SHARD else "front.jsonl", rows)
    log_env

elif stage == "merge_front":
    shards = sorted(out_dir.glob("front.shard*of*.jsonl"))
    merged = {}
    for p in shards:
        merged.update({r["uid"]: r for r in map(json.loads, open(p))})
    order = [dialogs[d][i]["uid"] for d, i in ALL_USER_ITEMS]
    missing = [u for u in order if u not in merged]
    assert not missing, f"{len(missing)} utterances missing from shards"
    dump("front.jsonl", [merged[u] for u in order])
    print("merged", len(order), "from", [p.name for p in shards])

elif stage == "asr_ctx":
    past_asr_map_cache = past_asr_map
    front = load("front.jsonl")
    asr = make_asr
    a = cfg["asr"]
    budget = a["prompt_budget"]

    def count(t):
        return len(asr.tok.encode(" " + t, add_special_tokens=False))

    asr.transcribe(load_audio(dialogs[user_items[0][0]][user_items[0][1]]["audio"]))  # warm-up
    out = {s: [] for s in ("C", "D", "F")}
    checks = []
    for d, i in user_items:
        r = dialogs[d][i]
        h = hist_for(d, i)
        fr = front[r["uid"]]
        prompts = dict(C=M.flatten_keywords(fr["keywords"]["keywords"], count, budget),
                       D=M.flatten_structured(fr["structured"]["pred"], count, budget, cfg["front"]["structured"]),
                       F=M.flatten_raw(h, count, budget))
        audio = load_audio(r["audio"])
        for s, p in prompts.items:
            o = asr.transcribe(audio, p, a["num_beams"], a["nbest"], prompt_budget=budget)
            # rescore every candidate under the shared NO-CONTEXT condition (for recovery / analysis)
            rs = asr.rescore(audio, token_lists=[c["tokens"] for c in o["cands"]])
            for c, sc in zip(o["cands"], rs):
                c["nc_logprob_sum"], c["nc_logprob_norm"] = sc["logprob_sum"], sc["logprob_norm"]
            out[s].append(dict(uid=r["uid"], system=s, prompt=p, audio_s=len(audio) / 16000, **o))
        if len(out["C"]) % 50 == 0:
            print(f"asr_ctx progress {len(out['C'])}/{len(user_items)} {time.strftime('%H:%M:%S')}", flush=True)
        # sanity: an empty prompt must reproduce the baseline path exactly
        if len(checks) < 5:
            e = asr.transcribe(audio, "", a["num_beams"], a["nbest"])
            checks.append(dict(uid=r["uid"], cands=[c["text"] for c in e["cands"]]))
    for s, rows in out.items:
        dump(f"asr_{s}.jsonl", rows)
    base = load("asr_A.jsonl")
    same = [c["cands"] == [x["text"] for x in base[c["uid"]]["cands"]] for c in checks]
    json.dump(dict(empty_prompt_equals_A=same), open(out_dir / "check_empty_prompt.json", "w"))
    print("empty prompt == A:", same)
    log_env

elif stage == "asr_ablate":
    # Ablations of the D prompt, all within the same Whisper prompt budget:
    #  Dbag  - same WORDS as D, word order shuffled (destroys fluency; smoke/pilot showed it breaks Whisper)
    #  Dsent - same SENTENCES as D, sentence order shuffled (keeps fluency, removes act/order structure)
    #  FD    - most recent raw history (<= half budget) followed by the D prompt (rest of budget)
    import random
    import re as _re
    past_asr_map_cache = past_asr_map
    asr_D = load("asr_D.jsonl")
    asr = make_asr
    a = cfg["asr"]
    budget = a["prompt_budget"]

    def count(t):
        return len(asr.tok.encode(" " + t, add_special_tokens=False))

    abl = cfg.get("ablations", ["Dbag"])
    rows = {k: [] for k in abl}
    for d, i in user_items:
        r = dialogs[d][i]
        pD = asr_D[r["uid"]]["prompt"]
        rng = random.Random(f"{cfg['seed']}:{r['uid']}")
        prompts = {}
        if "Dbag" in abl:
            w = _re.sub(r"[.,!?;]", " ", pD).split
            rng.shuffle(w)
            prompts["Dbag"] = " ".join(w)
        if "Dsent" in abl:
            sents = [x.strip for x in _re.split(r"(?<=[.!?])\s+", pD) if x.strip]
            rng.shuffle(sents)
            prompts["Dsent"] = " ".join(sents)
        if "FD" in abl:
            pF = M.flatten_raw(hist_for(d, i), count, budget // 2)
            rest = budget - (count(pF) if pF else 0)
            sents = [x.strip for x in _re.split(r"(?<=[.!?])\s+", pD) if x.strip]
            pd = M._fit(sents, " ", count, rest)
            prompts["FD"] = (pF + " " + pd).strip
        audio = load_audio(r["audio"])
        for k, p in prompts.items:
            o = asr.transcribe(audio, p, a["num_beams"], a["nbest"], prompt_budget=budget)
            rs = asr.rescore(audio, token_lists=[c["tokens"] for c in o["cands"]])
            for c, sc in zip(o["cands"], rs):
                c["nc_logprob_sum"], c["nc_logprob_norm"] = sc["logprob_sum"], sc["logprob_norm"]
            rows[k].append(dict(uid=r["uid"], system=k, prompt=p, audio_s=len(audio) / 16000, **o))
    for k, v in rows.items:
        dump(f"asr_{k}.jsonl", v)
    log_env

elif stage == "asr_oracle_DIAGNOSTIC":
    # CEILING DIAGNOSTIC ONLY - uses the CURRENT reference transcript, which no real system has.
    #  ORef - prompt = current reference (perfect single prediction)
    #  DRef - D's prompt sentences with the reference inserted at a seeded random position
    #         (a candidate-set predictor that contains the right utterance), same budget
    import random
    import re as _re
    from prelude_asr.data import load_gold
    gold_diag = load_gold(cfg["data"]["gold"])
    asr_D = load("asr_D.jsonl")
    asr = make_asr
    a = cfg["asr"]
    budget = a["prompt_budget"]

    def count(t):
        return len(asr.tok.encode(" " + t, add_special_tokens=False))

    rows = {"ORef": [], "DRef": []}
    for d, i in user_items:
        r = dialogs[d][i]
        ref = gold_diag[r["uid"]]["ref"]
        sents = [x.strip for x in _re.split(r"(?<=[.!?])\s+", asr_D[r["uid"]]["prompt"]) if x.strip]
        rest = M._fit(sents, " ", count, max(budget - count(ref) - 1, 0)).split(" ") if sents else []
        rest_s = [x.strip for x in _re.split(r"(?<=[.!?])\s+", " ".join(rest)) if x.strip]
        rng = random.Random(f"{cfg['seed']}:{r['uid']}")
        rest_s.insert(rng.randint(0, len(rest_s)), ref)
        prompts = {"ORef": ref, "DRef": " ".join(rest_s)}
        audio = load_audio(r["audio"])
        for k, p in prompts.items:
            o = asr.transcribe(audio, p, a["num_beams"], a["nbest"], prompt_budget=budget)
            rows[k].append(dict(uid=r["uid"], system=k, prompt=p, audio_s=len(audio) / 16000, **o))
    for k, v in rows.items:
        dump(f"asr_{k}.jsonl", v)
    log_env

elif stage in ("asr_bias", "asr_bias_grid"):
    # Decoder-score biasing instead of (or on top of) the text prompt.
    #  CL  - C keywords as bias values (no prompt)
    #  DL  - D prediction: known values (root entry) + predicted sentences (continuations), no prompt
    #  FDL - F raw-history PROMPT + D bias (prompt channel for history, score channel for prediction)
    #  ORefL / DRefL - CEILING DIAGNOSTICS with the CURRENT reference as a bias sentence (uses gold)
    from prelude_asr.bias import PhraseBias, phrases_from_structured
    past_asr_map_cache = past_asr_map
    front = load("front.jsonl") if (out_dir / "front.jsonl").exists else {}
    retr = load("retrieval.jsonl") if (out_dir / "retrieval.jsonl").exists else {}
    rf = cfg["bias"].get("retrieval_file", "retrieval_spokenwoz.jsonl")  # in-domain index output (HVB: retrieval_hvb.jsonl)
    retr_sw = load(rf) if (out_dir / rf).exists else {}
    rfi = cfg["bias"].get("retrieval_file_in")  # FcRpI: second (in-domain) index, same prompt recipe as FcRp
    retr_in = load(rfi) if rfi and (out_dir / rfi).exists else {}
    rfs = cfg["bias"].get("retrieval_file_syn")  # FcRpS: synthetic-call index 
    retr_syn = load(rfs) if rfs and (out_dir / rfs).exists else {}
    from prelude_asr.retrieval import SlotFiller
    filler = SlotFiller("data/raw/spokenwoz/train/db/value_set.json")
    bcfg = cfg["bias"]
    asr = make_asr
    a = cfg["asr"]
    budget = a["prompt_budget"]
    excl = [asr.eot] + sorted(asr.special_ids)

    def count(t):
        return len(asr.tok.encode(" " + t, add_special_tokens=False))

    if stage == "asr_bias_grid":
        gs = os.environ.get("BIAS_GRID_SYSTEMS", ",".join(bcfg["grid_systems"])).split(",")
        gl = [float(x) for x in os.environ["BIAS_GRID_LAMBDAS"].split(",")] if "BIAS_GRID_LAMBDAS" in os.environ else bcfg["grid_lambdas"]
        jobs = [(f"{sname}_l{lam}", sname, lam) for sname in gs for lam in gl]
    else:
        jobs = [(sname, sname, bcfg["lambda"][sname]) for sname in bcfg["systems"]]
    gold_diag = None
    if any(j[1] in ("ORefL", "DRefL") for j in jobs):
        from prelude_asr.data import load_gold
        gold_diag = load_gold(cfg["data"]["gold"])
    rows = {j[0]: [] for j in jobs}
    checks = []
    for d, i in user_items:
        r = dialogs[d][i]
        fr = front.get(r["uid"])
        audio = load_audio(r["audio"])
        vals_D, sents_D = phrases_from_structured(fr["structured"]["pred"], cfg["front"]["structured"]) if fr else ([], [])
        sents_R = [re.sub(r"\s+", " ", re.sub(r"\[[^\]]*\]", " ", x)).strip(" ,.")
                   for x in retr.get(r["uid"], {}).get("cands", [])]
        for out_name, sname, lam in jobs:
            prompt = ""
            if sname == "CL":
                values, sents = fr["keywords"]["keywords"], []
            elif sname == "DL":
                values, sents = vals_D, sents_D
            elif sname == "FDL":
                values, sents = vals_D, sents_D
                prompt = M.flatten_raw(hist_for(d, i), count, budget)
            elif sname == "FRL":   # F prompt + retrieval-predictor R sentences as bias
                values, sents = [], sents_R
                prompt = M.flatten_raw(hist_for(d, i), count, budget)
            elif sname == "FRDL":  # F prompt + R and D sentences + D known values as bias
                values, sents = vals_D, sents_R + sents_D
                prompt = M.flatten_raw(hist_for(d, i), count, budget)
            elif sname == "A0":  # no-context path decoded in the same process (same-GPU reference)
                values, sents = [], []
            elif sname in ("F", "Fc", "RLsw", "FcRLsw"):  # SpokenWOZ simulation systems
                h = hist_for(d, i)
                if sname.startswith("Fc"):
                    h = [(ro, M.clean_spoken(t) if ro == "SYSTEM" else t) for ro, t in h]
                prompt = M.flatten_raw(h, count, budget) if sname.startswith("F") else ""
                values = []
                sents = [re.sub(r"\s+", " ", re.sub(r"\[[^\]]*\]", " ", x)).strip(" ,.")
                         for x in retr_sw.get(r["uid"], {}).get("cands", [])] if sname.endswith("RLsw") else []
            elif sname in ("FcRp", "FcRpI", "FcRpS"):  # prompt channel: cleaned history (<= half budget) + filled, cleaned R sentences; no bias
                hh = hist_for(d, i)
                h = [(ro, M.clean_spoken(t) if ro == "SYSTEM" else t) for ro, t in hh]
                ph = M.flatten_raw(h, count, budget // 2)
                vals = filler.values(" ".join(t for _, t in hh))
                src_r = retr_in if sname == "FcRpI" else retr_syn if sname == "FcRpS" else retr_sw
                kr = int(os.environ.get("FCRP_K", 12))  # sensitivity: number of retrieved replies
                rs = [M.clean_spoken(filler.fill(x, vals)) for x in src_r.get(r["uid"], {}).get("cands", [])[:kr]]
                rs = [x if x.endswith((".", "?", "!")) else x + "." for x in rs if x]
                rest = budget - (count(ph) if ph else 0)
                prompt = (ph + " " + M._fit(rs, " ", count, rest)).strip
                values, sents = [], []
            elif sname == "FcRfL":  # Fc prompt + in-domain R templates with slots FILLED from the visible history
                hh = hist_for(d, i)
                h = [(ro, M.clean_spoken(t) if ro == "SYSTEM" else t) for ro, t in hh]
                prompt = M.flatten_raw(h, count, budget)
                vals = filler.values(" ".join(t for _, t in hh))
                values = []
                sents = [M.clean_spoken(filler.fill(x, vals)) for x in retr_sw.get(r["uid"], {}).get("cands", [])[:12]]
                sents = [x for x in sents if x]
            elif sname in ("FcRcL", "FcRc3L"):  # Fc prompt + style-cleaned in-domain R sentences (top-12 / top-3)
                h = [(ro, M.clean_spoken(t) if ro == "SYSTEM" else t) for ro, t in hist_for(d, i)]
                prompt = M.flatten_raw(h, count, budget)
                k_r = 3 if sname == "FcRc3L" else 12
                values = []
                sents = [M.clean_spoken(re.sub(r"\s+", " ", re.sub(r"\[[^\]]*\]", " ", x)).strip(" ,."))
                         for x in retr_sw.get(r["uid"], {}).get("cands", [])[:k_r]]
            elif sname == "ORefL":
                values, sents = [], [gold_diag[r["uid"]]["ref"]]
            elif sname == "DRefL":
                values, sents = vals_D, sents_D + [gold_diag[r["uid"]]["ref"]]
            b = PhraseBias(asr.tok, values, sents, lam=lam, max_order=bcfg["max_order"], exclude=excl)
            o = asr.transcribe(audio, prompt, a["num_beams"], a["nbest"], prompt_budget=budget, bias=b)
            rs = asr.rescore(audio, token_lists=[c["tokens"] for c in o["cands"]])
            for c, sc in zip(o["cands"], rs):
                c["nc_logprob_sum"], c["nc_logprob_norm"] = sc["logprob_sum"], sc["logprob_norm"]
            rows[out_name].append(dict(uid=r["uid"], system=out_name, prompt=prompt, bias_lambda=lam,
                                       bias_values=values, bias_sentences=sents, bias_entries=b.n_entries,
                                       audio_s=len(audio) / 16000, **o))
        if len(checks) < 5:  # lambda = 0 must reproduce the baseline path exactly
            z = asr.transcribe(audio, "", a["num_beams"], a["nbest"],
                               bias=PhraseBias(asr.tok, vals_D, sents_D, lam=0.0, exclude=excl))
            checks.append(dict(uid=r["uid"], cands=[c["text"] for c in z["cands"]]))
    for k, v in rows.items:
        dump(f"asr_{k}.jsonl", v)
    base = load("asr_A.jsonl")
    same = [c["cands"] == [x["text"] for x in base[c["uid"]]["cands"]] for c in checks]
    json.dump(dict(bias0_equals_A=same), open(out_dir / f"check_{stage}_bias0.json", "w"))
    print("bias lambda=0 == A:", same)
    log_env

elif stage == "ilm_score":
    # Whisper internal-LM estimate for the same deduplicated candidates that back_score scores,
    # under the SAME text prompt that produced them (zeroed encoder output).
    asr = make_asr
    budget = cfg["asr"]["prompt_budget"]
    for s in os.environ.get("SOURCES", "A,C,D,F,FD").split(","):
        if not (out_dir / f"asr_{s}.jsonl").exists:
            continue
        src = load(f"asr_{s}.jsonl")
        rows = []
        for d, i in user_items:
            r = dialogs[d][i]
            x = src[r["uid"]]
            cands = M.dedup_nbest(x["cands"], normalize)
            audio = load_audio(r["audio"])
            sc = asr.rescore(audio, token_lists=[c["tokens"] for c in cands], prompt_text=x["prompt"] or None,
                             prompt_budget=budget, ilm=True)
            rows.append(dict(uid=r["uid"], source=s, cands=[dict(text=c["text"], ilm_sum=v["logprob_sum"],
                                                                 ilm_norm=v["logprob_norm"]) for c, v in zip(cands, sc)]))
        dump(f"ilm_{s}.jsonl", rows)
        print(s, "ilm scored", len(rows), flush=True)
    log_env

elif stage == "back_score":
    # classical N-best rescoring baseline: external LM log-prob of each candidate given the
    # same history (no generation). Combination weight is chosen later by CV (eval_lmrescore.py).
    past_asr_map_cache = past_asr_map
    lm = make_lm
    for s in os.environ.get("SOURCES", "A,C,D,F,FD,Dsent").split(","):
        if not (out_dir / f"asr_{s}.jsonl").exists:
            continue
        src = load(f"asr_{s}.jsonl")
        rows = []
        for d, i in user_items:
            r = dialogs[d][i]
            h = hist_for(d, i)
            ctx = "A conversation between a USER and a SYSTEM (a booking assistant).\n" + \
                  "".join(f"{role}: {text}\n" for role, text in h) + "USER:"
            cands = M.dedup_nbest(src[r["uid"]]["cands"], normalize)
            t0 = time.perf_counter
            sc = lm.score_continuations(ctx, [c["text"] for c in cands])
            torch.cuda.synchronize
            rows.append(dict(uid=r["uid"], source=s, latency_s=time.perf_counter - t0,
                             cands=[dict(text=c["text"], beam_score=c["beam_score"], **x) for c, x in zip(cands, sc)]))
        dump(f"lmscore{os.environ.get('LM_TAG', '')}_{s}.jsonl", rows)  # LM_TAG: e.g. _ft15  keeps the 7B files
        print(s, "scored", len(rows), flush=True)
    log_env

elif stage == "back":
    past_asr_map_cache = past_asr_map
    lm = make_lm
    lm.chat("You are helpful.", "Say ok.", max_new_tokens=4)
    asr_out = {s: load(f"asr_{s}.jsonl") for s in ("A", "C", "D", "F")}
    src = {"B": "A", "E": "D", "C+post": "C", "F+post": "F"}
    for sysid, s in src.items:
        rows = []
        for d, i in user_items:
            r = dialogs[d][i]
            h = hist_for(d, i)  # identical history for every back-end system
            cands = M.dedup_nbest(asr_out[s][r["uid"]]["cands"], normalize)
            # score shown to the LM = model's own avg log-prob under the condition that produced it
            view = [dict(text=c["text"], score=c["beam_score"]) for c in cands]
            b = M.run_backend(lm, h, view, cfg["back"])
            rows.append(dict(uid=r["uid"], system=sysid, source=s, history=h, nbest=view, **b))
        dump(f"back_{sysid.replace('+', '_')}.jsonl", rows)
        dec = [x["decision"] for x in rows]
        print(sysid, {k: dec.count(k) for k in set(dec)}, flush=True)
    log_env
