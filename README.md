<p align="center">
  <img src="assets/banner.svg" alt="VoxForge × IndicF5 Fine-Tuning Pipeline for 11 Indian Languages" width="100%" />
</p>

<h1 align="center">VoxForge TTS Model — IndicF5 Fine-Tuning Pipeline</h1>

<p align="center">
  <strong>Fine-tune zero-shot Indian-language voice cloning (Malayalam, Hindi, Tamil, Telugu, Bengali, Kannada, Marathi, Gujarati, Odia, Punjabi, Assamese) on a single free Google Colab T4 GPU — without downloading terabytes of audio.</strong>
</p>

<p align="center">
  <a href="https://github.com/AMG555/VoxForge-TTS-model/actions/workflows/ci.yml"><img src="https://github.com/AMG555/VoxForge-TTS-model/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/Languages-11%20Indic-blue.svg" alt="11 Indic Languages" />
  <img src="https://img.shields.io/badge/GPU-Colab%20Tesla%20T4%20(bf16)-F9AB00?logo=googlecolab&logoColor=white" alt="Colab Tesla T4" />
  <img src="https://img.shields.io/badge/PyTorch-bf16%20%7C%20EMA%20%7C%20GradCkpt-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch" />
  <a href="https://github.com/AMG555/VoxForge"><img src="https://img.shields.io/badge/Companion-AMG555%2FVoxForge-0f172a.svg" alt="VoxForge App" /></a>
  <a href="https://github.com/AMG555/VoxForge-TTS-model/stargazers"><img src="https://img.shields.io/github/stars/AMG555/VoxForge-TTS-model?style=social" alt="GitHub Stars" /></a>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> •
  <a href="#measured-results">Measured Results</a> •
  <a href="#11-indian-languages-pilot">11-Language Pilot</a> •
  <a href="#pipeline-architecture">Architecture</a> •
  <a href="#troubleshooting--lessons-learned">Troubleshooting</a> •
  <a href="#licensing--ethics">Licensing</a>
</p>

---

> **Transparency note:** This repository ships **training, slicing, export, and evaluation code plus raw experiment evidence** — **not** model weights or gated audio clips. Every benchmark below is directly backed by committed logs, including underfit/negative findings.

## Why This Repository Exists

Most open-source **IndicF5 / F5-TTS** fine-tuning tutorials assume you have 80 GB GPUs and terabytes of disk space. Full speech corpora add up fast:
- `ai4bharat/Rasa` (~388 GB)
- `ai4bharat/indicvoices_r` (~1.05 TB)
- `ai4bharat/IndicVoices` (~745 GB)
- `ARTPARK-IISc/Vaani` (~3.62 TB)

**VoxForge-TTS-model** solves the practical engineering gap for indie researchers, open-source builders, and free-tier GPU users:

- **Zero terabyte downloads** — bounded Hugging Face rows-API and single-shard parquet slicing (`0.75 GB` for Malayalam Stage A+B; `14.88 GB` max across all 11 languages; rows-API-only smoke test).
- **Free Colab Tesla T4 proven (`bf16`)** — `7.6 GiB` peak allocated VRAM (`~7 GiB` headroom on a 14.56 GiB T4) with gradient checkpointing, EMA, and dynamic/fixed batching.
- **Catches the `fp16` NaN trap** — documents measured T4 `fp16` forward NaNs (`20/28` micro-batches dropped) vs clean `bf16` (`0` non-finite micro-batches across 3,000 micro-batches).
- **Exact micro-batch cursor resume** — saves model, EMA, optimizer, scheduler, torch RNG, scaler state, and micro-batch cursor so multi-session Colab runs continue seamlessly.
- **No silent random init** — loads all 364 transformer tensors directly from official `model.safetensors` (unlike upstream `finetune_cli.py --pretrain`, which is ignored) and exports back to 447-tensor VoxForge sidecar layout (364 transformer + 83 Vocos tensors).
- **Anti-leakage evaluation** — enforces sentence-disjoint style tests and speaker-disjoint clone tests, with script-aware CER, IAST phonetic scoring, Vegam Malayalam ASR, Resemblyzer speaker cosine, and librosa YIN F0/energy prosody tracking.
- **Honest open benchmarks** — raw JSON/JSONL logs committed under [`train/`](train/) and [`pilot/`](pilot/), including honest flat/negative deltas from underfit runs.

---

## Pipeline Architecture

```mermaid
flowchart TB
    subgraph Data["Bounded Data Sources (CC-BY-4.0, Gated)"]
        direction LR
        IVR["IndicVoices-R<br/>(Stage A: Clone Base)"]
        RASA["Rasa<br/>(Stage B: Styles)"]
        DIAL["IndicVoices / Vaani<br/>(Eval Dialect Only)"]
    end

    subgraph Pipe["Bounded Colab T4 Pipeline"]
        direction LR
        SLICER["fetch_slice.py<br/>slice_manifest.json"]
        PREP["prepare_dataset.py<br/>24 kHz + overlap gates"]
        TRAIN["indicf5_finetune.py<br/>bf16 · EMA · Resume"]
    end

    subgraph Out["Export & Honest Eval"]
        direction LR
        EXPORT["export_indicf5.py<br/>447-tensor safetensors"]
        SIDECAR["VoxForge Sidecar<br/>neural_sidecar.py"]
        EVAL["Vegam / Resemblyzer<br/>F0/RMS · Bootstrap CIs"]
    end

    IVR --> SLICER
    RASA --> SLICER
    DIAL -.->|"held-out only"| EVAL
    SLICER --> PREP --> TRAIN --> EXPORT --> SIDECAR --> EVAL
```

---

## Measured Results

All experiments ran on real hardware with raw logs committed directly in this repository.

| Run | Data Slice | Setup (T4 14.56 GiB) | Steps / Non-Finite | Peak VRAM | Step Time | Export / Status |
| --- | --- | :---: | :---: | :---: | :---: | --- |
| **Colab Smoke** ([report](train/colab_smoke_report.md)) | 12/4 Rasa `ml` (`0.017 h`) | `bf16` · EMA | 2+2 / **0** | `7.58 / 7.73 GiB` | `2.10–3.34 s` | Resume `4 → 4`; 447 tensors (`bdfcd61e`) |
| **Stage A+B v1** ([report](train/malayalam_stage_ab_report.md)) | 721 rows (`1.13 h`, 132 spk) | `bf16` · EMA | 150 / **0** | `7.61 / 9.02 GiB` | `2.674 s` | 447 tensors (`d36259f0`); 72/72 HTTP 200 |
| **Stage A+B v2** ([report](train/malayalam_stage_ab_expanded_report.md)) | 3,789 rows (`6.62 h`, 296 spk) | `bf16` · EMA | 1,500 / **0** | `7.62 / 9.85 GiB` | `2.702 s` | 447 tensors (`82f30642`); 224/224 HTTP 200 |

### Malayalam Stage A+B v2 — Honest Held-Out Evaluation (112 Probe Pairs)

Full report: [`train/malayalam_stage_ab_expanded_report.md`](train/malayalam_stage_ab_expanded_report.md) | Raw evidence: [`train/stage_ab_expanded_evidence/current_run/`](train/stage_ab_expanded_evidence/current_run/).
32 speaker- and text-disjoint IndicVoices-R clone pairs (16 speakers, 8 F / 8 M) + 80 sentence-disjoint Rasa style pairs (10 styles × 2 voices × 4 targets). Graded with `smcproject/vegam-whisper-medium-ml-int8` (CUDA int8), Resemblyzer `VoiceEncoder`, `librosa.yin` F0 + RMS energy, paired bootstrap (5,000 resamples, base → fine-tuned):

| Split | n | ASR CER | ASR Char-Sim | Speaker Cos (gen ↔ ref) | F0 SD Dev (st) | F0 Mean Dev (st) | Energy SD Dev (dB) |
| --- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All** | 112 | `0.0861 → 0.0970` (**Δ +0.0109**) | `0.9419 → 0.9368` | `0.8709 → 0.8705` | `0.671 → 0.671` | `1.047 → 0.980` | `0.677 → 0.599` (**Δ −0.0779**) |
| **Clone** | 32 | `0.1119 → 0.1306` (**Δ +0.0187**) | `0.9167 → 0.9050` | `0.8358 → 0.8326` | `0.767 → 0.974` (**Δ +0.2075**) | `0.817 → 0.755` | `0.854 → 0.822` |
| **Style** | 80 | `0.0758 → 0.0836` | `0.9520 → 0.9495` | `0.8849 → 0.8857` | `0.633 → 0.550` | `1.140 → 1.070` | `0.607 → 0.510` (**Δ −0.0961**) |

Clone top-1 speaker accuracy: `14/32 → 12/32` (margin Δ `+0.0009 [-0.0060, 0.0071]`). Blind 112-item A/B rating kit built (`ab_listen.html`, `ab_rating_sheet.csv`); native-listener ratings pending.

### Malayalam Stage A+B v1 — Prior Sanity Run (36 Probe Pairs)

16 speaker- and text-disjoint IndicVoices-R clone pairs + 20 sentence-disjoint Rasa style pairs (10 styles × 2 voices, base → fine-tuned):

| Split | n | ASR CER | ASR Char-Sim | Speaker Cos (gen ↔ ref) | F0 SD Dev (st) | F0 Mean Dev (st) | Energy SD Dev (dB) |
| --- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All** | 36 | `0.1484 → 0.1485` | `0.9020 → 0.9026` | `0.8794 → 0.8757` | `0.540 → 0.646` | `0.911 → 1.007` | `0.627 → 0.609` |
| **Clone** | 16 | `0.2375 → 0.2325` | `0.8417 → 0.8457` | `0.8809 → 0.8765` | `0.606 → 0.799` | `0.730 → 0.730` | `0.772 → 0.682` |
| **Style** | 20 | `0.0772 → 0.0812` | `0.9503 → 0.9481` | `0.8782 → 0.8751` | `0.487 → 0.524` | `1.057 → 1.229` | `0.511 → 0.551` |

> **Verdict:** Both runs prove the Colab T4 `bf16` pipeline end-to-end (`0` non-finite micro-batches, exact export, 224/224 HTTP 200 sidecar responses), **but neither beats the official base model overall**. At 1,500 steps (~1.6 epochs of clip views), energy-spread alignment improved on style probes (`−0.0961 dB`), while overall/clone CER and clone F0-spread regressed significantly. Keep the official base checkpoint as serving default until a fine-tune beats base on held-out CIs and blind listening.

### Architecture Shoot-Out: `SPRINGLab/Indic-Mio` vs `AI4Bharat/IndicF5` Base (112 Probes + 23-Lang Spot-Check)

Full report: [`train/indic_mio_shootout/SHOOTOUT_REPORT.md`](train/indic_mio_shootout/SHOOTOUT_REPORT.md) | Harness: [`eval_indic_mio/`](eval_indic_mio/).
Same 112 held-out Malayalam probes, Vegam CUDA int8 ASR, Resemblyzer speaker cosine, `librosa.yin` F0/RMS, and 5,000-resample paired bootstrap (`Δ = Indic-Mio − IndicF5 base`). `Indic-Mio` (`0.6B`, `Apache-2.0`, rev `25feace0`) + `MioCodec-25Hz-24kHz` (`mit`, rev `3a737f0d`, `24 kHz`) ran on Tesla T4 using **`2.09 / 2.50 GiB` peak VRAM**, **`1.28` mean RTF** (raw `transformers.generate`, no vLLM/GGUF), **`112/112` probes ok**, **`23/23` scheduled Indian languages + English ok** (generation check):

| Split | n | ASR CER ↓ | Char-Sim ↑ | Spk Cos gen↔ref ↑ | F0 SD dev (st) ↓ | F0 Mean dev (st) ↓ | Energy SD dev (dB) ↓ | Clipped |
| --- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **All** | 112 | `0.0861 → 0.1018` | `0.9419 → 0.9348` | `0.8709 → 0.8497` (**Δ −0.0212**) | `0.6712 → 0.4264` (**Δ −0.2448**) | `1.0474 → 0.2708` (**Δ −0.7766**) | `0.6772 → 0.5529` (**Δ −0.1244**) | 1 |
| **Clone** | 32 | `0.1119 → 0.0918` | `0.9167 → 0.9374` | `0.8358 → 0.7862` (**Δ −0.0496**) | `0.7666 → 0.6909` | `0.8166 → 0.3403` (**Δ −0.4763**) | `0.8541 → 0.7584` | 1 |
| **Style** | 80 | `0.0758 → 0.1057` (**Δ +0.0299**) | `0.9520 → 0.9337` | `0.8849 → 0.8751` (**Δ −0.0098**) | `0.6331 → 0.3206` (**Δ −0.3125**) | `1.1397 → 0.2430` (**Δ −0.8967**) | `0.6065 → 0.4706` (**Δ −0.1359**) | 0 |

Clone speaker top-1 accuracy: `14/32 → 14/32` (margin `0.0468 → 0.0312`).

**Decoding & emotion-tag sweep** ([report](train/indic_mio_sweep/SWEEP_REPORT.md) | [notebook](eval_indic_mio/indic_mio_sweep.ipynb)):
- **Best arm — `Indic-Mio t0.4 tagged` (All 112):** CER improved `0.1018 → 0.0923` (`Δ +0.0062 [-0.0090, +0.0213]` vs `IndicF5 base`, not significant), Char-Sim `0.9403`, Spk Cos `0.8521`, F0 SD dev `0.4585 st`, F0 Mean dev `0.2493 st`, Energy SD dev `0.5178 dB`.
- **Clone (`n=32`, `t0.4 tagged`):** CER **improved `0.1119 → 0.0792`** & Char-Sim `0.9167 → 0.9464` (significant!), **but** speaker cos dropped `0.8358 → 0.7885` (`−0.0473` significant) & top-1 `14/32 → 11/32`.
- **48 Ekman emotion probes (tag isolation):** `IndicF5 base` **`0.0897`** < `Indic-Mio t0.4 tagged` **`0.1115`** < `t0.8 tagged` `0.1267` < `t0.4 untagged` `0.1273` < `greedy tagged` `0.1458`. **Tags did not cause the spike** — lowering temperature to `0.4` with tags ON beat both untagged and greedy.
- **22-lang + EN directional Whisper `medium` ASR:** `ta` `0.000`, `en` `0.000`, `hi` `0.074`, `ur` `0.100`, `mr` `0.125`, `sa` `0.182`, `ne` `0.308`, `kn` `0.364` (`as`/`bn`/`gu`/`te` transcribed phonetically in Devanagari/Latin; `ml`/`pa`/`sd` noisy on Whisper `medium`; 8 unsupported: `brx, doi, ks, kok, mai, mni, or, sat`).
- **Takeaway:** dual-track architecture wins — **`IndicF5` base** stays default for 11-lang speaker-faithful cloning & Malayalam style CER, while **`Indic-Mio` (`temp=0.4`, tags ON)** is Track 2 for low VRAM (`2.5 GiB`), clone intelligibility, prosody tracking, and the 11 additional scheduled Indian languages + English.

**Deployable Best-of-2 rerank (no model change)** ([report](train/indic_mio_best_of_n/BEST_OF_N_REPORT.md) | [`eval_indic_mio/best_of_n_select.py`](eval_indic_mio/best_of_n_select.py)):
- Pool = `t04_tagged` + `t08_baseline`; deployable policy `balanced = speaker_cos_gen_ref − 0.5·asr_cer − 0.02·clipped − 0.05·non_ml_script` uses only target text/reference audio/audio health (never target real audio). Selection split: `57` `t04_tagged`, `55` `t08_baseline`; mean candidate-pool synthesis cost `13.37 s/probe`.
- **All 112:** CER **`0.0818`** (beats base `0.0861`; `Δ −0.0043 [-0.0181, +0.0074]`, not significant), Char-Sim `0.9462`, Spk Cos `0.8570` (still below base `0.8709`, `Δ −0.0139 [-0.0229, −0.0051]`), F0 SD `0.4713 st`, F0 Mean `0.2643 st`, Energy SD `0.5259 dB`, 1 clipped. Against single `t04_tagged`: CER **`−0.0105 [-0.0205, −0.0037]`** and Spk Cos **`+0.0049 [+0.0029, +0.0070]`** both significant, prosody deviations neutral.
- **Clone (`n=32`):** CER **`0.0752`** vs base `0.1119` (`Δ −0.0367 [-0.0763, +0.0002]`), Char-Sim `0.9483`, Spk Cos `0.7950` (below base, `Δ −0.0407 [-0.0620, −0.0209]`), top-1 `12/32` vs base `14/32`. **Style (`n=80`):** CER `0.0844` vs base `0.0758` (still worse), Spk Cos `0.8818` vs `0.8849`.
- **Takeaway:** Best-of-2 recovers full-set CER past `IndicF5` base and strengthens clone intelligibility at 2× generation cost, but speaker cosine/top-1 and style CER remain below base; it does not replace a native-listener pass.

**`Indic-Mio` LoRA SFT on Malayalam Rasa — run1 + run2 graded** ([report](train/indic_mio_lora/REPORT.md) | [prep](train/indic_mio_prepare_data.py) | [trainer](train/indic_mio_lora_sft.py)):
- Prep rerun cleanly on cached Rasa test shards: **2,881 rows / 4.025 h** after excluding 160 probe source clips, 5 probe-text overlaps, and 339 out-of-range durations; IndicVoices-R rejected (`397/397` rows overlap clone-probe speakers). Features SHA-256 `4d6e8ac4…3eeda2`.
- Two T4 LoRA runs (`r=32`, `alpha=64`, `bf16`, `bs=4×2`, `lr=2e-4`, emotion repeat 2×): **run1** cap `320`, 1 epoch, 287 steps, dev loss `5.464906`, 645 s, peak `8.076/9.115 GiB`, adapter SHA `49f826c7…d6ac9ff`; **run2** cap `384`, 2 epochs, 678 steps, best dev loss `5.445525`, 1753 s, peak `9.558/10.799 GiB`, adapter SHA `6c3070c7…c30b51`. Both adapters saved locally and graded on all 112 probes (`112/112 ok`, RTF ~`1.55`).
- **Single LoRA verdict — no win.** Run1 all CER `0.0904` vs base `0.0861` (`Δ +0.0043 [-0.0109, +0.0198]`, n.s.), clone CER `0.0898` vs `0.1119` (`Δ −0.0221`, n.s.), style CER worse (`0.0907` vs `0.0758`, `Δ +0.0149 [+0.0047, +0.0291]`), speaker cos worse (`0.8481` vs `0.8709`, `Δ −0.0228`), clone top-1 `12/32` vs `14/32`. Run2 all CER `0.0959`, no better than run1; run1 remains best LoRA arm. **Do not promote a LoRA adapter as serving default.**
- **Best-of-4 rerank (LoRA adds diversity):** pool `{lora_r1, lora_r2, t04_tagged, t08_baseline}` reaches all CER **`0.0712`**, clone CER **`0.0719`**, Spk Cos `0.8616`, clone top-1 `12/32`, at `28.62 s/probe` mean synthesis (4× single). Vs Best-of-2: all CER `−0.0106 [-0.0166, −0.0054]`, Spk Cos `+0.0046 [+0.0025, +0.0067]`; vs base speaker cos still slightly below (`−0.0093 [-0.0186, −0.0005]`) and clone top-1 below (`12/32` vs `14/32`). Full report: [`train/indic_mio_lora/best_of_4/BEST_OF_N_REPORT.md`](train/indic_mio_lora/best_of_4/BEST_OF_N_REPORT.md).
- **Base-in-pool Pareto-guarded rerank (system-level win over base):** adding `IndicF5` base itself as a pool candidate (`--include-base-in-pool --deployed-policy pareto --guard-clone-base`) gives 16/112 style swaps (`lora_r2` 9, `t04_tagged` 3, `t08_baseline` 3, `lora_r1` 1), all 32 clone probes stay on base. All CER **`0.0804`** vs base `0.0861` (Δ `−0.0057 [-0.0115, −0.0019]`), ref Spk Cos `0.8743` vs `0.8709` (Δ `+0.0034 [+0.0017, +0.0054]`), target-real Spk Cos `0.8458` vs `0.8481` (Δ `−0.0023 [-0.0051, +0.0001]`, n.s.), clone top-1 `14/32` tied, 0 clipped; full 5-candidate cost `39.79 s/probe` (≈`33.08 s` effective with clone guard). Cheap no-LoRA alternative `{base, t04_tagged}`: 6 swaps, CER `0.0847`, ref Spk Cos `0.8721`, target-real n.s., `17.93 s/probe`. This is a rerank win, not fine-tuning-only; policy chosen on these 112 probes → exploratory. Report: [`train/indic_mio_lora/best_of_5_pareto_guarded/BEST_OF_N_REPORT.md`](train/indic_mio_lora/best_of_5_pareto_guarded/BEST_OF_N_REPORT.md).
- **Blind listening kits built (no human ratings yet):** [`train/indic_mio_lora/listening/`](train/indic_mio_lora/listening/README.md) — 112-item base vs LoRA run1 kit, 63-item base vs Best-of-4 selected local subset, and 10-item base vs Pareto-guarded swaps local subset (6 of 16 swaps use `lora_*` WAVs; `t04`/`t08` WAVs not downloaded before runtime reset); no reference clips; WAVs local-only/gitignored; deterministic A/B swap with private answer key; analyzer [`eval_indic_mio/analyze_ab_ratings.py`](eval_indic_mio/analyze_ab_ratings.py) smoke-tested on synthetic ratings. Local binary SHA-256 manifest: [`train/indic_mio_lora/ARTIFACTS.md`](train/indic_mio_lora/ARTIFACTS.md).

---

## 11-Indian-Languages Pilot

Zero-shot coverage test through the unmodified [`AMG555/VoxForge`](https://github.com/AMG555/VoxForge) neural sidecar (`24 kHz` mono WAV, 32 NFE steps, base IndicF5). Full report: [`pilot/PILOT_REPORT.md`](pilot/PILOT_REPORT.md) | Raw metrics: [`pilot/out/grade_report.json`](pilot/out/grade_report.json).

| Language | ISO | Ref Style / Gender | Output Dur | ASR Score | CER | Speaker Cos | Top-1 Pool Rank | Margin |
| --- | :---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: |
| Assamese | `as` | HAPPY / M | 2.92 s | `0.750` (phon/auto) | 0.286 | `0.867` | #1 | 0.172 |
| Bengali | `bn` | HAPPY / M | 2.60 s | `0.769` (phon/forced) | 0.274 | `0.828` | #1 | 0.061 |
| Gujarati | `gu` | HAPPY / M | 3.13 s | `0.857` (phon/forced) | 0.215 | `0.909` | #1 | 0.172 |
| Hindi | `hi` | HAPPY / M | 3.04 s | `0.885` (script/forced) | 0.129 | `0.864` | #1 | 0.071 |
| Kannada | `kn` | HAPPY / F | 2.73 s | `0.809` (phon/forced) | 0.217 | `0.852` | #1 | 0.181 |
| **Malayalam** | `ml` | CONV / F | 2.05 s | **`1.000`** (Vegam) | **0.000** | `0.824` | #1 | 0.167 |
| Marathi | `mr` | HAPPY / M | 2.54 s | `0.676` (script/forced) | 0.459 | `0.808` | #1 | 0.057 |
| Odia | `or` | HAPPY / F | 3.69 s | `0.659` (phon/auto) | 0.413 | `0.810` | #1 | 0.042 |
| Punjabi | `pa` | HAPPY / M | 3.64 s | `0.853` (phon/auto) | 0.212 | `0.868` | #1 | 0.149 |
| Tamil | `ta` | HAPPY / F | 1.98 s | `0.765` (script/forced) | 0.342 | `0.855` | #1 | 0.172 |
| Telugu | `te` | HAPPY / F | 2.85 s | `0.685` (phon/forced) | 0.370 | `0.784` | #2 | 0.055 |

- **11 / 11** valid, unclipped 24 kHz mono WAVs.
- **Speaker cosine mean:** `0.843` (`0.784–0.909`); own-reference **top-1 retrieval: 10 / 11**.
- **ASR caveat:** Malayalam uses fine-tuned `smcproject/vegam-whisper-medium-ml-int8` (exact `1.000` on all 4 Malayalam probes). The other 10 use Whisper `small` (directional only — mis-scripts low-resource languages).
- **Style probe (Malayalam):** `CONV`, `HAPPY`, `ANGER`, `SAD` all transcribe `1.000` via Vegam and clone speaker timbre (`0.802–0.910`), while prosody tracking across 4 samples is mixed (F0 median Spearman `0.20`, F0 SD `0.74`, RMS SD `-0.80`) — expressive style control is **not yet claimed**.

---

## Dataset Slicing Budget

Never download 5.8 TB to fine-tune one Indic voice. [`train/slice_manifest.json`](train/slice_manifest.json) pins live dataset revisions and single-shard budgets for all 11 IndicF5 languages:

| Profile | Datasets | Download Size (before filtering) | Purpose |
| --- | --- | ---: | --- |
| `smoke` | Rasa rows API | **No shard download** | 12 train + 4 eval Malayalam pipeline check |
| `train_slice` (1 lang, Stage A+B) | IndicVoices-R + Rasa | **`0.69–1.10 GB`** (`0.75 GB` Malayalam) | Single-language fine-tuning |
| `train_slice` (all 11 langs + held-out) | IndicVoices-R + Rasa | **`14.88 GB`** | Multi-language bounded fine-tuning |
| `dialect_pool` | IndicVoices + Vaani | **`8.85 GB`** | Evaluation-only regional prompts (never trained on) |
| Full raw datasets *(avoided)* | Rasa + IV-R + IV + Vaani | `~5,800 GB` | Reference only — **never download in full** |

---

## Quick Start

### 1. Prerequisites

Accept gated terms on Hugging Face using the account tied to your **read-only** `HF_TOKEN`:
- Model: [`AI4Bharat/IndicF5`](https://huggingface.co/AI4Bharat/IndicF5)
- Datasets: [`ai4bharat/Rasa`](https://huggingface.co/datasets/ai4bharat/Rasa), [`ai4bharat/indicvoices_r`](https://huggingface.co/datasets/ai4bharat/indicvoices_r), [`ai4bharat/IndicVoices`](https://huggingface.co/datasets/ai4bharat/IndicVoices), [`ARTPARK-IISc/Vaani`](https://huggingface.co/datasets/ARTPARK-IISc/Vaani)

### 2. Local Dry-Run (CPU, Zero Downloads)

```bash
git clone https://github.com/AMG555/VoxForge-TTS-model.git
cd VoxForge-TTS-model
python train/colab_smoke.py --dry-run
```

### 3. Google Colab Tesla T4 Smoke Test

1. Open [`train/colab_smoke.ipynb`](train/colab_smoke.ipynb) in Colab (or copy `train/` to `/content/train`).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Add a **Notebook Secret** named `HF_TOKEN` (read-only token with gated terms accepted).
4. Install extras (keeps Colab's preinstalled CUDA PyTorch):

```bash
pip install -q -r /content/train/requirements-train.txt
python /content/train/colab_smoke.py \
  --workdir /content/voxforge-smoke \
  --max-minutes-phase 8
```

### 4. Bounded Fine-Tune (Example: Malayalam Stage A+B)

See [`train/README.md`](train/README.md) for the exact `fetch_slice.py` + `prepare_dataset.py` overlap-checking commands, then launch training:

```bash
python train/indicf5_finetune.py \
  --f5-src /content/voxforge-smoke/IndicF5 \
  --data-dir prepared/malayalam/train \
  --output-dir runs/malayalam-stage-ab \
  --vocab /content/voxforge-smoke/base_model/checkpoints/vocab.txt \
  --init-safetensors /content/voxforge-smoke/base_model/model.safetensors \
  --max-steps 2000 --schedule-steps 2000 --max-minutes 180 \
  --batch-size-type sample --sample-batch-size 2 --grad-accum 4 \
  --lr 1e-5 --warmup-steps 50 --min-lr-ratio 0.1 \
  --amp bf16 --grad-checkpointing --ema --save-every 250 --seed 666
```

Re-run with `--resume` in the next Colab session to continue from the exact micro-batch cursor, optimizer, scheduler, and RNG state.

### 5. Export & Load Into VoxForge Sidecar

```bash
python train/export_indicf5.py \
  --checkpoint runs/malayalam-stage-ab/model_last.pt \
  --base-dir /content/voxforge-smoke/base_model \
  --out-dir exports/malayalam-stage-ab \
  --weights ema
```

Load the exported directory (`config.json` + `checkpoints/vocab.txt` + `model.safetensors`) into [`AMG555/VoxForge`](https://github.com/AMG555/VoxForge):

```powershell
$env:VOXFORGE_ALLOW_INDICF5_REMOTE_CODE='1'
$env:INDICF5_MODEL='D:\path\to\exports\malayalam-stage-ab'
$env:VOXFORGE_SIDECAR_DEVICE='cuda'   # or cpu
python scripts\neural_sidecar.py --backend indicf5 --port 9000
```

---

## Repository Structure

```text
VoxForge-TTS-model/
├── voxforge-finetune-plan.md         # Master plan, engine trade-offs & VoxForge sidecar contract
├── train/
│   ├── README.md                     # Full CLI guide, slice commands & Colab notes
│   ├── build_slice_manifest.py       # Live HF metadata query -> pinned slice manifest
│   ├── slice_manifest.json           # 11-language bounded shard manifest (revisions pinned)
│   ├── fetch_slice.py                # Rows-API / single-shard parquet clip extractor (24 kHz mono)
│   ├── prepare_dataset.py            # Validation + text/speaker overlap exclusion gates
│   ├── build_all_data.py             # Balanced Stage A+B + held-out probe builder (used in v2)
│   ├── indicf5_finetune.py           # bf16 AMP, EMA, grad checkpointing & exact resume trainer
│   ├── convert_checkpoint.py         # Optional safetensors -> upstream F5 Trainer init
│   ├── export_indicf5.py             # Exports 364 DiT + 83 Vocos = 447-tensor VoxForge layout
│   ├── colab_smoke.py / .ipynb       # One-command Colab T4 smoke test
│   ├── selfcheck.py                  # Local CPU verification suite
│   ├── eval_v2/                      # Expanded Stage A+B v2 synthesis, grading & A/B sheet scripts
│   ├── stage_ab_evidence/            # Raw v1 (150-step) logs, metrics & bootstrap CIs
│   ├── stage_ab_expanded_evidence/   # Raw v2 (1,500-step) logs, current_run eval, bootstrap CIs & blind A/B kit
│   ├── colab_smoke_report.{md,json}  # Saved Colab Tesla T4 smoke report
│   ├── malayalam_stage_ab_report.{md,json}
│   ├── malayalam_stage_ab_expanded_report.{md,json}
│   └── selfcheck_report.json
├── pilot/
│   ├── PILOT_REPORT.md               # 11-language zero-shot + Malayalam style probe report
│   ├── README.md                     # Local sidecar reproduction guide
│   ├── run_sidecar_soundfile_shim.py # Windows TorchCodec/FFmpeg workaround launcher
│   ├── grade_pilot.py                # Whisper + Resemblyzer + librosa prosody grader
│   ├── grade_malayalam_vegam.py      # Fine-tuned Vegam Malayalam ASR regrader
│   ├── out/                          # grade_report.json & pilot_summary.md (WAVs excluded)
│   └── refs/                         # Reference metadata manifests (audio excluded)
├── THIRD_PARTY_LICENSES.md           # Full dataset & model license/attribution table
├── CITATION.cff                      # GitHub citation button metadata
└── LICENSE                           # MIT (scripts & docs only)
```

---

## Troubleshooting & Lessons Learned

- **`fp16` produces NaN losses on Tesla T4** → Keep `--amp bf16` (default). In T4 trials, `fp16` dropped `20/28` micro-batches with NaN forward losses; `bf16` produced `0` non-finite losses across both smoke and 1,500-step runs.
- **Windows `TorchCodec is required` (torchaudio 2.11+)** → Without shared FFmpeg DLLs, `torchaudio.load()` fails. Launch the sidecar through [`pilot/run_sidecar_soundfile_shim.py`](pilot/run_sidecar_soundfile_shim.py).
- **Whisper `small` hallucinates on Malayalam** → Regrade Malayalam with VoxForge's fine-tuned `smcproject/vegam-whisper-medium-ml-int8` via [`pilot/grade_malayalam_vegam.py`](pilot/grade_malayalam_vegam.py).
- **Malayalam chillu normalization** → `indic-transliteration` skips chillu letters (`ൽ ൻ ർ ൾ ൺ`); our grader maps them to consonant+virama before IAST comparison.
- **Colab checkpoint disk I/O is slow** → A `5.1 GiB` `model_last.pt` write takes ~2.5–3 min on Colab storage. Use `--save-every 250+` and prune old `model_<step>.pt` files.
- **Language tag mismatch across corpora** → IndicVoices-R uses `ml` while Rasa uses `Malayalam`. Normalize tags before multi-language merges.

---

## Roadmap

- [x] 11-language zero-shot pilot through live VoxForge sidecar ([`pilot/PILOT_REPORT.md`](pilot/PILOT_REPORT.md))
- [x] Bounded 11-language `slice_manifest.json` + overlap-checked dataset pipeline
- [x] Direct `model.safetensors` init trainer with `bf16`, EMA, grad checkpointing & exact resume
- [x] Colab Tesla T4 smoke verification + CPU self-check suite
- [x] Malayalam Stage A+B v1 (150 steps, 1.13 h) + held-out 36-pair evaluation
- [x] Malayalam Stage A+B v2 training, EMA export & 112-pair held-out eval ([`train/malayalam_stage_ab_expanded_report.md`](train/malayalam_stage_ab_expanded_report.md))
- [x] Blind 112-item A/B listening kit generated (`ab_listen.html`, `ab_rating_sheet.csv`)
- [x] Head-to-head `SPRINGLab/Indic-Mio` vs `IndicF5` base shoot-out on 112 Malayalam probes + 23-lang spot-check ([`train/indic_mio_shootout/SHOOTOUT_REPORT.md`](train/indic_mio_shootout/SHOOTOUT_REPORT.md))
- [x] `Indic-Mio` decoding/tag sweep (`t0.4` tagged best: `0.0923` CER all, `0.0792` clone) + directional Whisper `medium` 22-lang ASR ([`train/indic_mio_sweep/SWEEP_REPORT.md`](train/indic_mio_sweep/SWEEP_REPORT.md))
- [x] `Indic-Mio` deployable Best-of-2 rerank: all-112 CER `0.0818` vs base `0.0861`, clone CER `0.0752` vs `0.1119`, speaker cosine/top-1 still below base ([`train/indic_mio_best_of_n/BEST_OF_N_REPORT.md`](train/indic_mio_best_of_n/BEST_OF_N_REPORT.md))
- [x] `Indic-Mio` LoRA SFT run1 + run2 graded on 112 probes ([`train/indic_mio_lora/REPORT.md`](train/indic_mio_lora/REPORT.md)): single adapters do not beat base (`run1` all CER `0.0904`, spk cos `0.8481`); Best-of-4 rerank reaches all CER `0.0712`, clone CER `0.0719`, spk cos `0.8616` at 4× cost ([`train/indic_mio_lora/best_of_4/BEST_OF_N_REPORT.md`](train/indic_mio_lora/best_of_4/BEST_OF_N_REPORT.md))
- [ ] vLLM/GGUF RTF path for `Indic-Mio`
- [x] Blind listening kits built for base vs LoRA run1 (112), base vs Best-of-4 local subset (63), and base vs Pareto-guarded swaps local subset (10), with rating analyzer ([`train/indic_mio_lora/listening/README.md`](train/indic_mio_lora/listening/README.md))
- [x] Base-in-pool Pareto-guarded rerank beats base on deployable selection metrics (all CER `0.0804` vs `0.0861`, ref Spk Cos `0.8743` vs `0.8709`, 16 style swaps, clone guard keeps all clone probes on base, target-real n.s., top-1 tied) at 5× candidate cost ([`train/indic_mio_lora/best_of_5_pareto_guarded/BEST_OF_N_REPORT.md`](train/indic_mio_lora/best_of_5_pareto_guarded/BEST_OF_N_REPORT.md))
- [ ] Run native-listener blind A/B ratings (`IndicF5` vs `Indic-Mio t0.4 tagged` / Best-of-2 / Best-of-4 / Pareto-guarded swaps) — no listener data yet
- [ ] Tune Stage A/B weighting, LR/EMA schedule & multi-epoch validation selection to beat base on held-out CER/F0/speaker metrics
- [ ] Scale recipes across remaining 10 IndicF5 languages (`hi`, `ta`, `te`, `bn`, `kn`, `mr`, `gu`, `pa`, `or`, `as`)
- [ ] Clear upstream weight provenance with AI4Bharat before publishing any fine-tuned weights
- [ ] Complete release gates: [`RELEASE_READINESS.md`](RELEASE_READINESS.md) (code-only R&D release safe now; weights/model blocked on license confirmation, fresh held-out eval, native-listener ratings, and sidecar packaging)
- [ ] Fine-tune v2 bounded setup: [`train/FINE_TUNE_V2_SETUP.md`](train/FINE_TUNE_V2_SETUP.md) (fresh frozen eval, 15–25 h multi-language Stage A/B, IndicF5 full fine-tune on T4, pre-registered pass/fail gates)

*(For the other 11 scheduled Indian languages outside IndicF5's coverage, VoxForge uses the Piper CPU track. OmniVoice stays strictly non-commercial R&D due to CC-BY-NC weights.)*

---

## Licensing & Ethics

- **Code & docs in this repo:** [MIT License](LICENSE).
- **No model weights or raw audio clips are distributed here.**
- **Datasets:** `Rasa`, `IndicVoices-R`, `IndicVoices`, and `Vaani` are **CC-BY-4.0** (attribution required). See [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).
- **Weight release gate:** Confirm exact provenance/license with AI4Bharat before releasing any fine-tuned checkpoint. Never ship weights derived from the unverified `Aditya02/IndicF5` mirror. See [`RELEASE_READINESS.md`](RELEASE_READINESS.md) for the full go/no-go checklist.
- **Consent:** Voice cloning must only use self-recorded or explicitly consented reference audio.

---

## Companion Project & Support

- **Desktop App & API:** [`AMG555/VoxForge`](https://github.com/AMG555/VoxForge) — Rust-first Tauri v2 speech studio, OpenAI-compatible TTS API, Piper ONNX, Edge-TTS, DSP mastering & MCP server ([voxforge.run.place](https://www.voxforge.run.place/)).
- **Community:** Share your Colab T4 runs or language benchmarks in [GitHub Discussions](https://github.com/AMG555/VoxForge-TTS-model/discussions).
- **Citation:** Use GitHub's **Cite this repository** button (powered by [`CITATION.cff`](CITATION.cff)) or:

```bibtex
@software{amg555_2026_voxforgetts,
  author = {AMG555},
  title = {VoxForge-TTS-model: Bounded IndicF5 Fine-Tuning Pipeline for 11 Indian Languages},
  year = {2026},
  url = {https://github.com/AMG555/VoxForge-TTS-model},
  license = {MIT}
}
```

<p align="center">
  <sub>If this toolkit saved you GPU hours or terabytes of downloads, consider giving the repo a <strong>Star</strong> so more Indian-language AI builders can find it.</sub>
</p>
