# Indic-Mio vs IndicF5 Head-to-Head Shoot-Out

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AMG555/VoxForge-TTS-model/blob/main/eval_indic_mio/indic_mio_shootout.ipynb)

Apples-to-apples Colab Tesla T4 evaluation comparing **`SPRINGLab/Indic-Mio`**
(0.6B Qwen3 causal LM + `MioCodec-25Hz-24kHz`, 22 scheduled Indian languages + English)
against our already-measured **official `AI4Bharat/IndicF5` base** baseline on the
exact same **112 held-out Malayalam probes** (32 speaker/text-disjoint clone +
80 sentence-disjoint style) plus an optional **22-language + English spot-check**.

## Pre-Eval Audit (25 Dec 2026)

| Component | Revision (pinned) | Gated | Declared License | Notes |
| --- | --- | :---: | --- | --- |
| [`SPRINGLab/Indic-Mio`](https://huggingface.co/SPRINGLab/Indic-Mio) | `25feace00ca76c71c40b1e8d921fd3c2943c545e` | No | `apache-2.0` | `Qwen3ForCausalLM` (`hidden_size=1024`, `28` layers, `vocab_size=164480`). Standard `transformers`; no custom remote code. |
| [`Aratako/MioTTS-0.6B`](https://huggingface.co/Aratako/MioTTS-0.6B) | `901ee12c50efd68ea3db6a6780cd29da197cd0da` | No | `apache-2.0` | Base model (built on `Qwen/Qwen3-0.6B-Base`, Apache-2.0). |
| [`Aratako/MioCodec-25Hz-24kHz`](https://huggingface.co/Aratako/MioCodec-25Hz-24kHz) | `3a737f0de2c6324cb2fe40c1fbd1056c7add423d` | No | `mit` | 132M integrated `iSTFTHead` decoder (`sample_rate: 24000`, `12,800` FSQ codes). |

### Training-Data Provenance Flag
`Indic-Mio`'s model card cites:
- `Rasa`, `SYSPIN`, `SPICOR` — **CC-BY-4.0** (attribution required; commercial OK).
- `LibriTTS-R`, `Expresso` — check exact dataset card terms before shipping.
- **`IndicTTS` (IITM)** — non-CC-BY / IITM research terms; **verify commercial clearance before shipping derived weights**.

### Bugs Caught in `Indic-Mio` Model Card Snippet (Fixed Here)
1. **Sample rate mismatch:** `Indic-Mio`'s README calls `Aratako/MioCodec-25Hz-24kHz` (which outputs **`24000` Hz** per `config.yaml`) and writes `44100` Hz (1.84x chipmunk speed). Our runner reads `codec.config.sample_rate` directly.
2. **Code tensor shape mismatch:** `MioCodecModel.decode()` expects 1D `content_token_indices` `(seq_len,)` and 1D `global_embedding` `(dim,)` (not `[1, 1, T]`). Verified against `Aratako/MioCodec` source.
3. **Speech token IDs verified** from `added_tokens.json`: `<|s_0|>` = `151669` .. `<|s_12799|>` = `164468`, `<|im_end|>` = `151645`.

## One-Click Colab T4 Run (~15–25 min)

1. Open [`indic_mio_shootout.ipynb`](https://colab.research.google.com/github/AMG555/VoxForge-TTS-model/blob/main/eval_indic_mio/indic_mio_shootout.ipynb)
2. **Runtime → Change runtime type → T4 GPU**
3. Add **Notebook Secret** `HF_TOKEN` (read-only token with gated terms accepted for `ai4bharat/Rasa`, `ai4bharat/indicvoices_r`, and `smcproject/vegam-whisper-medium-ml-int8` if gated).
4. Run all cells. At the end it prints `SHOOTOUT_REPORT.md` and triggers download of `indic_mio_shootout_bundle.zip` (reports + JSON + 22-lang summary — no big weights).

## Files

| File | Purpose |
| --- | --- |
| `requirements-mio.txt` | Colab extra dependencies (keeps preinstalled CUDA PyTorch) |
| `fetch_probe_audio.py` | Fetches the 2 IV-R + 7 Rasa Malayalam test shards and matches the exact 112 probes from `train/stage_ab_expanded_evidence/current_run/eval/probes.json` |
| `run_indic_mio.py` | Pinned `Indic-Mio` + `MioCodec-25Hz-24kHz` zero-shot cloning synth + optional 22-language + English spot-check (`--include-22lang`) |
| `grade_shootout.py` | Exact same grader as `IndicF5` v2 (Vegam CUDA int8, Resemblyzer, librosa YIN F0 + RMS) + 5,000-resample paired bootstrap CI vs committed `IndicF5` base |
| `indic_mio_shootout.ipynb` | One-click Colab T4 notebook (`temp=0.8` baseline) |
| `indic_mio_sweep.ipynb` | One-click Colab T4 decoding/tag sweep (`t0.4` tagged, `t0.4` untagged Ekman, `greedy` Ekman + 22-lang Whisper `medium` ASR) |
| `grade_spot22.py` | Directional `faster-whisper` `medium` ASR check across Whisper-supported spot22 languages |
| `summarize_sweep.py` | Side-by-side comparison table across `IndicF5 base`, `Indic-Mio t0.8`, and sweep arms |
| `best_of_n_select.py` | Deployable Best-of-N rerank selector over candidate `shootout_results.json` arms (balanced/pareto policies use target-text CER, reference speaker cosine, audio health; optional `--include-base-in-pool` and `--guard-clone-base`) |
| `make_ab_sheet.py` | Generic blind A/B listening kit builder from probe WAVs (direct two-arm or selected-candidate modes; deterministic swap, separate answer key) |
| `analyze_ab_ratings.py` | Scores a completed listening CSV against the answer key (tag means, paired bootstrap CI, preference win/tie counts, per-kind breakdown) |

## Best-of-N rerank notes

- `best_of_n_select.py` reads already-graded candidate results plus the committed `IndicF5` base
  rows; selection never sees target-real audio. Example (4-candidate pool used in the LoRA report):

```bash
python eval_indic_mio/best_of_n_select.py \
  --probes train/stage_ab_expanded_evidence/current_run/eval/probes.json \
  --base-results train/stage_ab_expanded_evidence/current_run/eval/grade_results.json \
  --candidate-results t04_tagged=train/indic_mio_sweep/t04_tagged/shootout_results.json \
  --candidate-results t08_baseline=train/indic_mio_shootout/shootout_results.json \
  --candidate-results lora_r1=train/indic_mio_lora/run1/eval_best/shootout_results.json \
  --candidate-results lora_r2=train/indic_mio_lora/run2/eval_best/shootout_results.json \
  --out-dir train/indic_mio_lora/best_of_4
```

- Base-in-pool Pareto-guarded policy: add `--include-base-in-pool --policies balanced,min_cer,max_spk,pareto --deployed-policy pareto --guard-clone-base`. `pareto` keeps `base` unless a candidate has strictly lower ASR CER **and** strictly higher reference-speaker cosine than base, picking the best balanced score among dominators; `--guard-clone-base` forces base on all `clone` probes. Committed example:

```bash
python eval_indic_mio/best_of_n_select.py \
  --probes train/stage_ab_expanded_evidence/current_run/eval/probes.json \
  --base-results train/stage_ab_expanded_evidence/current_run/eval/grade_results.json \
  --include-base-in-pool --policies balanced,min_cer,max_spk,pareto \
  --deployed-policy pareto --guard-clone-base \
  --candidate-results t04_tagged=train/indic_mio_sweep/t04_tagged/shootout_results.json \
  --candidate-results t08_baseline=train/indic_mio_shootout/shootout_results.json \
  --candidate-results lora_r1=train/indic_mio_lora/run1/eval_best/shootout_results.json \
  --candidate-results lora_r2=train/indic_mio_lora/run2/eval_best/shootout_results.json \
  --out-dir train/indic_mio_lora/best_of_5_pareto_guarded
```

  It yields 16/112 style swaps, all CER `0.0804` vs base `0.0861`, ref Spk Cos `0.8743` vs
  `0.8709`, target-real speaker cosine n.s. (`−0.0023 [-0.0051, +0.0001]`), clone top-1 tied
  `14/32`, at 5-candidate cost. Policy was chosen after inspecting the 112 probes → exploratory.
- Serving integration is still manual: generate all candidate WAVs, grade them with
  `grade_shootout.py` (or equivalent target-CER + speaker-cos + health scorer), then apply the
  selected policy. Best-of-4 improved objective intelligibility (`0.0712` all-112 CER) at 4×
  generation cost; Pareto-guarded base-in-pool improves CER/ref-speaker cosine over base without
  significant clone degradation, but neither is packaged as a production service.
- Grading prerequisites on Colab T4: install `nvidia-cublas-cu12 nvidia-cudnn-cu12`, prepend all
  `nvidia/*/lib` dirs to `LD_LIBRARY_PATH`, and use a read-only HF token via Colab Secrets for
  gated ASR/probe data. Keep tokens out of notebook cells.
