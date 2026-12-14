# Language-model-free acoustic verification of context-induced edits

Code and configurations for the paper *Trust but Verify: Language-Model-Free Acoustic Verification of
Context-Induced Edits in Dialogue-Aware Speech Recognition*.

A Whisper-style recognizer is prompted with dialogue history (`Fc`) and with history plus retrieved user replies (`FcRp`).
Each word span where the two rescored outputs differ is an edit; an external CTC model without a language model
(wav2vec 2.0 large, or MMS-1b-all) keeps the edit only if the CTC log-likelihood of the transcript does not drop.

## Layout
| Path | Content |
|---|---|
| `prelude_asr/` | data loading, Whisper adapter, LM scoring, normalisation, WER, bootstrap |
| `scripts/` | pipeline, verification, evaluation, statistics, figures, latency |
| `configs/` | one file per setting and chunk (`swozT/swozD/swozB` SpokenWOZ, `hvbL` HVB, `apC/apR` AppTek A/B; `Dm/M` medium.en, `tv` turbo, `ow*2` OWSM v3.1) |
| `prompts/` | prompt templates |
| `models/` | logistic-regression weights of the learned verifiers (`model.json`, `model2.json`, trained on development data) |

## Setup
Python 3.11, packages in `requirements.lock.txt` (OWSM decoding uses an ESPnet environment). Models: `openai/whisper-large-v3`,
`openai/whisper-medium.en`, `openai/whisper-large-v3-turbo`, `espnet/owsm_v3.1_ebf`, `Qwen/Qwen2.5-7B-Instruct`,
`facebook/wav2vec2-large-960h-lv60-self`, `facebook/mms-1b-all` (revisions in the configs).

## Data
References and audio are not redistributed. Download SpokenWOZ, Harper Valley Bank and AppTek Call-Center Dialogues from
their original sources into `data/raw/{spokenwoz,hvb,apptek}` and build the manifests:
```bash
python scripts/build_manifests_spokenwoz.py; python scripts/build_manifests_swoz_dev.py; python scripts/build_manifests_swoz_trsel.py
python scripts/build_manifests_hvb.py; python scripts/build_manifests_apptek.py
```

## Reproducing the tables
Run the pipeline below ("Running from audio") to create `runs/<cfg>/` and `runs/<set>_final/eval/`, then:
```bash
# Table 1 and Fig. 2 (all verifiers, criteria, CIs); NORM=v3h for HVB
CTC=1 MODEL2=models/model2.json NORM=v2 python scripts/civ_ablate.py eval models/model.json \
    manifests/swoz_test.gold.jsonl runs/swozB_final/eval/trackB_outputs.jsonl out_B.json configs/swozB_c{0..3}.yaml
CTC=mms ...                                     # second CTC judge
python scripts/civ_nbest_eval.py eval 0.5 0.5 manifests/swoz_test.gold.jsonl runs/swozB_final/eval/trackB_outputs.jsonl configs/swozB_c{0..3}.yaml   # Table 2
PAIR_TAG=pool NORM=v2 python scripts/civ_pair_eval.py manifests/swoz_test.gold.jsonl out.json configs/swozB_c{0..3}.yaml                         # rescoring + verification
NORM=v2 python scripts/civ_pair_eval.py manifests/swoz_test.gold.jsonl out.json configs/swozB_c{0..3}.yaml                                       # history-prompt edits
PD=pd_B.json ... python scripts/civ_ablate.py ...; python scripts/holm_tests.py holm.md                                                         # Appendix table
python scripts/fig_edit_scores.py manifests/swoz_test.gold.jsonl runs/civ/fig3_edits_B.jsonl configs/swozB_c{0..3}.yaml; python scripts/make_figures.py
python scripts/civ_analysis.py build; python scripts/civ_analysis.py report; python scripts/make_figures2.py              # threshold, edit types, accents, AUC (Tables III, V; Figs. 4, 5)
```
γ = 0.5 for CTC rescoring and the threshold 0 for verification were chosen on the SpokenWOZ development data
(`swozT`, `swozD`) and are fixed for all other settings.

## Running from audio
Models are downloaded from the Hugging Face Hub; no checkpoints are stored in this repository.
```bash
python scripts/build_retrieval.py configs/swozB_c0.yaml 12 swoz        # retrieved user replies (index from training text)
for st in asr_base asr_bias ilm_score back_score; do SOURCES=A,Fc,FcRp python scripts/run_pipeline.py configs/swozB_c0.yaml $st; done
python scripts/eval_trackB.py runs/swozB_final/eval A configs/swozB_c{0..3}.yaml
python scripts/civ_spans.py ...; python scripts/civ_ctc.py configs/swozB_c0.yaml          # edit spans, CTC verification scores
CTC_MODEL=facebook/mms-1b-all CTC_TAG=mms python scripts/civ_ctc.py configs/swozB_c0.yaml
python scripts/civ_ctc_nbest.py configs/swozB_c0.yaml; python scripts/civ_ctc_pair.py runs/swozB_final/eval/trackB_outputs.jsonl configs/swozB_c0.yaml
```
OWSM v3.1 decoding: `scripts/owsm_decode.py CFG A` then `CFG ctx`, followed by the `back_score` stage.

## Licences
See `DATA_LICENSES.md`. Code licence: to be added.
