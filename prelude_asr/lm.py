"""Small instruction LM wrapper (shared by front-end and back-end; different prompts)."""
import json
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class ChatLM:
    def __init__(self, model_id, revision=None, device="cuda", dtype="bfloat16", seed=0):
        self.model_id = model_id
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
        if device == "auto":  # shard a large model over all visible GPUs
            # leave headroom on every (shared) GPU for activations / KV cache
            import os
            head = float(os.environ.get("LM_HEADROOM_GB", "2.5"))
            max_memory = {i: max(int(torch.cuda.mem_get_info(i)[0] - head * 2**30), 0)
                          for i in range(torch.cuda.device_count)}
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, revision=revision, torch_dtype=getattr(torch, dtype), device_map="auto",
                max_memory=max_memory).eval
            offloaded = {k: v for k, v in getattr(self.model, "hf_device_map", {}).items if v in ("cpu", "disk")}
            if offloaded:  # CPU/disk offload is orders of magnitude slower - refuse instead of crawling
                raise RuntimeError(f"model does not fit on visible GPUs; offloaded modules: {list(offloaded)[:5]}")
            device = str(self.model.get_input_embeddings.weight.device)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, revision=revision, torch_dtype=getattr(torch, dtype)).to(device).eval
        self.device = device
        self.seed = seed

    @torch.no_grad
    def chat(self, system, user, max_new_tokens=256):
        """Greedy (deterministic) decoding. Returns text, token counts and latency."""
        torch.manual_seed(self.seed)
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(self.device)
        t0 = time.perf_counter
        out = self.model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                                  do_sample=False, temperature=None, top_p=None, top_k=None,
                                  pad_token_id=self.tok.eos_token_id)
        torch.cuda.synchronize
        dt = time.perf_counter - t0
        gen = out[0, ids.shape[1]:]
        return dict(text=self.tok.decode(gen, skip_special_tokens=True).strip,
                    in_tokens=ids.shape[1], out_tokens=int(gen.shape[0]), latency_s=dt)

    @torch.no_grad
    def chat_batch(self, pairs, max_new_tokens=128):
        """Greedy decoding of several (system, user) prompts in ONE left-padded batch.
        Returns per-item texts plus shared batch latency."""
        torch.manual_seed(self.seed)
        texts = [self.tok.apply_chat_template([{"role": "system", "content": s}, {"role": "user", "content": u}],
                                              add_generation_prompt=True, tokenize=False) for s, u in pairs]
        self.tok.padding_side = "left"
        enc = self.tok(texts, return_tensors="pt", padding=True).to(self.device)
        t0 = time.perf_counter
        out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                                  top_p=None, top_k=None, pad_token_id=self.tok.pad_token_id)
        torch.cuda.synchronize
        dt = time.perf_counter - t0
        gen = out[:, enc["input_ids"].shape[1]:]
        res = []
        for g in gen:
            res.append(self.tok.decode(g, skip_special_tokens=True).strip)
        return dict(texts=res, in_tokens=int(enc["attention_mask"].sum), out_tokens=int((gen != self.tok.pad_token_id).sum),
                    batch_size=len(pairs), latency_s=dt)

    @torch.no_grad
    def score_continuations(self, context, conts, batch_size=8):
        """Sum and mean log P(cont tokens | context) under the causal LM (plain text, no chat
        template). Used for classical N-best rescoring."""
        ctx_ids = self.tok(context, add_special_tokens=False)["input_ids"]
        res = []
        for i in range(0, len(conts), batch_size):
            chunk = conts[i:i + batch_size]
            seqs = [ctx_ids + self.tok(" " + c.strip, add_special_tokens=False)["input_ids"] for c in chunk]
            L = max(map(len, seqs))
            pad = self.tok.pad_token_id
            ids = torch.full((len(seqs), L), pad, dtype=torch.long)
            att = torch.zeros((len(seqs), L), dtype=torch.long)
            for j, sq in enumerate(seqs):
                ids[j, :len(sq)] = torch.tensor(sq)
                att[j, :len(sq)] = 1
            ids, att = ids.to(self.device), att.to(self.device)
            lp = torch.log_softmax(self.model(input_ids=ids, attention_mask=att).logits.float, -1)
            for j, sq in enumerate(seqs):
                n = len(sq) - len(ctx_ids)
                tgt = ids[j, len(ctx_ids):len(sq)]
                tl = lp[j, len(ctx_ids) - 1:len(sq) - 1].gather(-1, tgt[:, None]).squeeze(-1)
                res.append(dict(lm_sum=tl.sum.item, lm_n=n, lm_norm=tl.sum.item / max(n, 1)))
        return res


def parse_json(text):
    """Extract the first JSON object from model output; None if it fails."""
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    cand = m.group(1) if m else None
    if cand is None:
        i, j = text.find("{"), text.rfind("}")
        cand = text[i:j + 1] if i >= 0 and j > i else None
    if cand is None:
        return None
    try:
        return json.loads(cand)
    except json.JSONDecodeError:
        pass
    try:  # repair: keep the first complete JSON object (e.g. stray extra '}' from small LMs)
        return json.JSONDecoder.raw_decode(text[text.find("{"):])[0]
    except json.JSONDecodeError:
        return None
