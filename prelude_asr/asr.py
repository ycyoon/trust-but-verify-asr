"""Whisper adapter (HF transformers) exposing: context-prompted first-pass decoding,
real beam N-best with per-hypothesis scores, and teacher-forced rescoring of arbitrary
candidate texts under a fixed (e.g. no-context) condition.

Scores are end-to-end model log-probabilities (they include Whisper's internal LM
preference); they are NOT acoustic likelihoods.
"""
import copy
import time

import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.generation.utils import GenerationMixin


class WhisperAdapter:
    def __init__(self, model_id, revision=None, device="cuda", dtype="float16",
                 language="en", max_new_tokens=128):
        self.model_id = model_id
        self.device = device
        self.dtype = getattr(torch, dtype)
        self.processor = WhisperProcessor.from_pretrained(model_id, revision=revision)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_id, revision=revision, torch_dtype=self.dtype).to(device).eval
        self.tok = self.processor.tokenizer
        self.english_only = model_id.endswith(".en")
        self.language = None if self.english_only else language
        self.max_new_tokens = max_new_tokens
        self.revision = revision
        # decoder prefix used by generate for short-form, no-timestamp transcription
        sot = self.tok.convert_tokens_to_ids("<|startoftranscript|>")
        prefix = [sot]
        if not self.english_only:
            prefix += [self.tok.convert_tokens_to_ids(f"<|{language}|>"),
                       self.tok.convert_tokens_to_ids("<|transcribe|>")]
        prefix += [self.tok.convert_tokens_to_ids("<|notimestamps|>")]
        self.prefix = prefix
        self.eot = self.tok.eos_token_id
        self.sot_prev = self.tok.convert_tokens_to_ids("<|startofprev|>")
        self.max_prompt_tokens = self.model.config.max_target_positions // 2 - 1
        self.special_ids = set(self.tok.all_special_ids)

    def features(self, audio):
        f = self.processor(audio, sampling_rate=16000, return_tensors="pt").input_features
        return f.to(self.device, self.dtype)

    def prompt_ids(self, prompt_text, budget=None):
        """Token ids of a Whisper text prompt, truncated from the LEFT to the token budget
        (most recent context kept). Returns None for empty prompt (= baseline path)."""
        if not prompt_text or not prompt_text.strip:
            return None
        ids = self.tok.encode(" " + prompt_text.strip, add_special_tokens=False)
        budget = min(budget or self.max_prompt_tokens, self.max_prompt_tokens)
        ids = ids[-budget:]
        return [self.sot_prev] + ids

    def _gen_kwargs(self):
        kw = dict(max_new_tokens=self.max_new_tokens)
        if not self.english_only:
            kw.update(language=self.language, task="transcribe")
        return kw

    @torch.no_grad
    def transcribe(self, audio, prompt_text=None, num_beams=5, nbest=5, prompt_budget=None, bias=None):
        """First-pass beam search. NOTE: WhisperForConditionalGeneration.generate (4.46)
        replicates the input num_return_sequences times and returns duplicated 1-bests, so we
        call the generic GenerationMixin.generate with an explicit decoder prefix
        [<|startofprev|> prompt] + [sot, (lang, task), notimestamps] to get real beam N-best."""
        feats = self.features(audio)
        pids = self.prompt_ids(prompt_text, prompt_budget) or []
        dec = torch.tensor([pids + self.prefix], device=self.device)
        gc = copy.deepcopy(self.model.generation_config)
        gc.forced_decoder_ids = None
        gc.update(num_beams=num_beams, num_return_sequences=nbest, do_sample=False,
                  max_new_tokens=self.max_new_tokens, length_penalty=1.0, early_stopping=True,
                  return_dict_in_generate=True, output_scores=True)
        t0 = time.perf_counter
        kw = {}
        if bias is not None:  # decoder-score biasing (prelude_asr.bias.PhraseBias)
            from transformers import LogitsProcessorList
            bias.prefix_len = dec.shape[1]
            kw["logits_processor"] = LogitsProcessorList([bias])
        out = GenerationMixin.generate(self.model, input_features=feats, decoder_input_ids=dec,
                                       generation_config=gc, **kw)
        torch.cuda.synchronize
        dt = time.perf_counter - t0
        seqs = out.sequences[:, dec.shape[1]:].tolist
        scores = out.sequences_scores.tolist
        cands = []
        for s, sc in zip(seqs, scores):
            toks = [t for t in s if t not in self.special_ids]
            text = self.tok.decode(toks, skip_special_tokens=True).strip
            cands.append(dict(text=text, tokens=toks, beam_score=sc))
        return dict(cands=cands, latency_s=dt, prompt_tokens=len(pids))

    @torch.no_grad
    def transcribe_multi(self, audio, prompts, num_beams=5, nbest=5, prompt_budget=None):
        """Latency variant: ONE encoder pass and ONE batched beam search for several prompts of the same
        audio. Prompts are LEFT-padded; decoder_attention_mask makes Whisper recompute per-row positions
        (prepare_inputs_for_generation: cumsum - 1), so each row matches its unbatched decode up to fp16
        batch-shape effects. Returns (list of cand lists, encoder output, seconds)."""
        feats = self.features(audio)
        t0 = time.perf_counter
        enc = self.model.model.encoder(feats).last_hidden_state
        rows = [(self.prompt_ids(p, prompt_budget) or []) + self.prefix for p in prompts]
        L = max(map(len, rows))
        dec = torch.full((len(rows), L), self.eot, dtype=torch.long, device=self.device)
        att = torch.zeros((len(rows), L), dtype=torch.long, device=self.device)
        for j, r in enumerate(rows):
            dec[j, L - len(r):] = torch.tensor(r)
            att[j, L - len(r):] = 1
        gc = copy.deepcopy(self.model.generation_config)
        gc.forced_decoder_ids = None
        gc.update(num_beams=num_beams, num_return_sequences=nbest, do_sample=False,
                  max_new_tokens=self.max_new_tokens, length_penalty=1.0, early_stopping=True,
                  return_dict_in_generate=True, output_scores=True)
        from transformers.modeling_outputs import BaseModelOutput
        out = GenerationMixin.generate(self.model, encoder_outputs=BaseModelOutput(last_hidden_state=enc.expand(len(rows), -1, -1)),
                                       decoder_input_ids=dec, decoder_attention_mask=att, generation_config=gc)
        torch.cuda.synchronize
        dt = time.perf_counter - t0
        seqs, scores = out.sequences[:, L:].tolist, out.sequences_scores.tolist
        res = []
        for j in range(len(rows)):
            cands = []
            for s, sc in zip(seqs[j * nbest:(j + 1) * nbest], scores[j * nbest:(j + 1) * nbest]):
                toks = [t for t in s if t not in self.special_ids]
                cands.append(dict(text=self.tok.decode(toks, skip_special_tokens=True).strip, tokens=toks, beam_score=sc))
            res.append(cands)
        return res, enc, dt

    @torch.no_grad
    def ilm_multi(self, enc_like, items, prompt_budget=None):
        """ILM scores (zeroed encoder output, as rescore(..., ilm=True)) for [(prompt_text, token_lists)] of
        several branches in ONE right-padded batch; no encoder pass. Returns per-branch lists of logprob_norm."""
        flat, owner = [], []
        for b, (prompt, tls) in enumerate(items):
            pids = self.prompt_ids(prompt, prompt_budget) or []
            for tl in tls:
                flat.append((len(pids) + len(self.prefix), pids + self.prefix + tl + [self.eot]))
                owner.append(b)
        L = max(len(s) for _, s in flat)
        ids = torch.full((len(flat), L), self.eot, dtype=torch.long, device=self.device)
        for j, (_, s) in enumerate(flat):
            ids[j, :len(s)] = torch.tensor(s)
        enc = torch.zeros((len(flat),) + tuple(enc_like.shape[1:]), dtype=enc_like.dtype, device=self.device)
        lp = torch.log_softmax(self.model(encoder_outputs=(enc,), decoder_input_ids=ids[:, :-1]).logits.float, -1)
        res = [[] for _ in items]
        for j, (start, s) in enumerate(flat):
            tgt = torch.tensor(s[start:], device=self.device)
            v = lp[j, start - 1:len(s) - 1].gather(-1, tgt[:, None]).squeeze(-1).sum.item / len(tgt)
            res[owner[j]].append(v)
        return res

    @torch.no_grad
    def rescore(self, audio, texts=None, token_lists=None, prompt_text=None, prompt_budget=None,
                batch_size=16, ilm=False):
        """Teacher-forced log P(tokens + EOT | audio, prompt) for each candidate.
        Use prompt_text=None for the shared no-context condition.
        ilm=True: internal-LM estimate - the same decoder with the encoder output replaced by
        zeros (acoustic context removed; zero-context approximation of ILME, Meng et al. 2021)."""
        feats = self.features(audio)
        enc = self.model.model.encoder(feats).last_hidden_state
        if ilm:
            enc = torch.zeros_like(enc)
        pids = self.prompt_ids(prompt_text, prompt_budget) or []
        if token_lists is None:
            token_lists = [self.tok.encode(" " + t.strip, add_special_tokens=False) if t.strip else []
                           for t in texts]
        res = []
        for i in range(0, len(token_lists), batch_size):
            chunk = token_lists[i:i + batch_size]
            seqs = [pids + self.prefix + tl + [self.eot] for tl in chunk]
            L = max(map(len, seqs))
            ids = torch.full((len(seqs), L), self.eot, dtype=torch.long, device=self.device)
            for j, s in enumerate(seqs):
                ids[j, :len(s)] = torch.tensor(s)
            logits = self.model(encoder_outputs=(enc.expand(len(seqs), -1, -1),),
                                decoder_input_ids=ids[:, :-1]).logits.float
            lp = torch.log_softmax(logits, -1)
            for j, (s, tl) in enumerate(zip(seqs, chunk)):
                start = len(pids) + len(self.prefix)  # first target position
                tgt = torch.tensor(s[start:], device=self.device)
                tok_lp = lp[j, start - 1:len(s) - 1].gather(-1, tgt[:, None]).squeeze(-1)
                n = len(tgt)
                res.append(dict(logprob_sum=tok_lp.sum.item, n_tokens=n,
                                logprob_norm=tok_lp.sum.item / n))
        return res
