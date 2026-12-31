# IndicF5 fine-tune / slice toolkit

Bounded data prep + working fine-tune loop for VoxForge's IndicF5 track.
Everything here is designed for a free Colab T4 session: no full dataset
download, resumable checkpoints, hard step/time limits, VRAM logging, and
export back to the exact layout VoxForge's sidecar loads.

License gate is unchanged: datasets are CC-BY-4.0 (attribution required) and
the IndicF5 weight provenance/license must be confirmed against official
`AI4Bharat/IndicF5` before releasing any exported checkpoint. Mirror
`Aditya02/IndicF5` is R&D only, not clearance.

## Files

| File | Purpose |
|---|---|
| `build_slice_manifest.py` | Queries live HF metadata and writes `slice_manifest.json` (revisions, licenses, shard paths, row budgets). No audio downloaded. |
| `slice_manifest.json` | Generated manifest for 11 IndicF5 languages (repo revisions pinned by SHA). |
| `fetch_slice.py` | Fetches only a bounded filtered set of clips. `rasa-rows`/`hf-rows` use datasets-server rows (no shard download); `parquet` reads a local shard or downloads one HF shard on demand. Resamples to 24 kHz mono. |
| `prepare_dataset.py` | Validates WAVs, enforces held-out text/speaker exclusion, writes F5-compatible `raw/` + `duration.json` + `metadata.jsonl` + `stats.json`. |
| `convert_checkpoint.py` | Optional: converts base `model.safetensors` to upstream F5 `Trainer` init `model_last.pt` (`--pretrain` is ignored in upstream `finetune_cli.py`). |
| `indicf5_finetune.py` | Measured training loop using pinned upstream `f5_tts` CFM/DiT: direct safetensors init, AMP bf16/fp16 (T4 smoke uses bf16), gradient checkpointing, EMA, dynamic/fixed batches, exact cursor resume, step + wall-clock caps, JSONL logs, F5-compatible checkpoint schema. |
| `export_indicf5.py` | Exports checkpoint transformer weights + original Vocos vocoder keys back to `config.json`, `checkpoints/vocab.txt`, `model.safetensors`, `export_manifest.json`. |
| `colab_smoke.py` | One-command Colab T4 smoke: clone pinned repo, resolve official base model, fetch/prepare Malayalam Rasa slice, train phase 1, resume phase 2, export, write `smoke_report.json`/`.md`. |
| `colab_smoke.ipynb` | Notebook wrapper for the same smoke flow. |
| `colab_smoke_report.json` / `.md` | Saved 24 Dec 2026 Colab T4 smoke evidence (gates, VRAM, losses, resume, export hashes). |
| `malayalam_stage_ab_report.json` / `.md` | Bounded 150-step Malayalam Stage A+B run report, held-out clone/style evaluation, and verdict. |
| `stage_ab_evidence/` | Raw Stage A+B evidence: run summary/config, JSONL step log, export manifest, grade summary, per-probe metrics, bootstrap CIs, eval scripts. |
| `malayalam_stage_ab_expanded_report.json` / `.md` | Expanded 1500-step Malayalam Stage A+B run report (112-probe eval v2, paired bootstrap, blind A/B kit, verdict). |
| `stage_ab_expanded_evidence/current_run/` | Raw expanded-run evidence: current runtime run summary/config/log, export manifest, 224 synthesis outputs, grade results/summary, bootstrap CIs, probes, A/B kit metadata. |
| `stage_ab_expanded_evidence/` (top-level) | Small logs preserved from an earlier lost runtime; not current-run eval results. |
| `build_all_data.py` | Rebuilds Malayalam Stage A/B train data and held-out probes from bounded parquet shards (Rasa train 0–11 + 28–39, IndicVoices-R test both shards). |
| `eval_v2/run_synth.py`, `eval_v2/grade_eval.py`, `eval_v2/make_ab_sheet.py` | Eval v2 synthesis runner, 112-probe grader with speaker top-1 margin/bootstrap CIs, and blind A/B sheet builder. |
| `requirements-train.txt` | Extra Python packages (does not install torch/torchaudio). |
| `requirements-v2.txt` | Pre-registered v2 eval/sidecar packages layered on `requirements-train.txt` (never pins torch/torchaudio). |
| `FINE_TUNE_V2_SETUP.md` | Pre-registered v2 plan: frozen eval, bounded multi-language data, one training recipe, dev composite selection, pilot stop rule, fresh gates, exact Colab session commands, blockers. |
| `v2_eval_frozen_config.json` | Pre-registration config: SHA-256 pins of v2 scripts/training/export/prep/slice manifest/plan/old probes, base model file hashes, upstream commits, seed `20261226`, data/training/eval recipe, gates. |
| `v2_common.py` | Shared v2 helpers: text normalization/hashing, atomic writes, WAV decode, old/v2 exclusions, probe audit, manifest checksums, frozen-eval verification. |
| `freeze_v2_eval.py` | Builds fresh v2 Malayalam probes (120 style + 64 clone) + 50 other-language spot-check probes from bounded gated shards, audits exclusions, writes manifest + SHA256SUMS bound to the frozen config hash. |
| `build_v2_data.py` | Bounded v2 train/dev builder: Stage A multi-language IndicVoices-R + speaker-disjoint dev, Stage B 11-language Rasa capped at ≤15%, exclusions, dev probes, F5 prep, audit + manifest. |
| `v2_grade_common.py` | Shared v2 grading: Whisper medium ASR, Resemblyzer speaker cosine, acoustic features, usability/clipping/script checks, paired bootstrap (`seed 20261226`, 5000). |
| `v2_dev_eval.py` | Dev probe grading + pure pre-registered checkpoint selection and pilot-stop rules on base + EMA checkpoint grid. |
| `v2_eval.py` | Frozen/dev synthesis client for the VoxForge sidecar, fresh + retention grade/gates, blind listener kit builder. |
| `v2_colab_driver.py` | Session driver 0–3: pins check, freeze verify, data build, pinned base/source/sidecar setup, training pilot/full/resume, dev grid select, frozen synth/grade/kit, snapshot/restore, dry-run + CPU self-test. |
| `requirements-v3.txt` | v3 OmniVoice LoRA/ASR dependencies layered on `requirements-train.txt` (never pins torch/torchaudio; pinned OmniVoice master source installed separately by driver). |
| `FINE_TUNE_V3_SETUP.md` | Pre-registered v3 plan (R&D-only): pinned OmniVoice LoRA recipe, reused v2 data/frozen eval, routed+validated ASR, dev selection, fresh/retention gates, blind kit, exact Colab sessions, blockers. |
| `v3_eval_frozen_config.json` | v3 pre-registration config: SHA-256 pins of v3 scripts/recipe/plan + pinned v2 files, five pinned external snapshots, OmniVoice source archive/tree hashes, v2 frozen eval probe hashes, seed `20261228`, gates + ASR validation thresholds. |
| `v3_asr.py` | Routed, validation-gated ASR backend (`ml→vegam_ct2`, `or→aksabar_hf`, other 9→`systran_ct2`); only validated languages get CER/script claims. |
| `v3_eval.py` | v3 evaluator: config/frozen-eval pin binding, ASR validation/grade reports, resumable per-probe grade cache, dev selection wrapper, blind kit wrapper; `--self-test`. |
| `v3_omnivoice_synth.py` | In-process OmniVoice zero-shot/LoRA adapter synthesis from a local verified snapshot (no sidecar/remote code); `--self-test`. |
| `build_v3_manifest.py` | Builds verified OmniVoice train/dev JSONL + `data_config.json` from pinned v2 data, mapping `or→ory`; `--self-test`. |
| `omnivoice_v3/train_config_lora.json` | Pinned 45-key OmniVoice master LoRA recipe (Qwen3-0.6B, r=16, 1500 steps, save grid 250..1500). |
| `v3_colab_driver.py` | v3 session driver 0–2: pinned source/snapshots, frozen eval binding, v2/v3 data, tokenization, LoRA training with time cap/checkpoint rescue/quarantine, dev grid selection, frozen synth/grade/kit, final R&D verdict; `--self-test` + dry-runs. |
| `v3_rnd_report.json` / `.md` | Saved 30 Dec 2026 Colab T4 v3 R&D result: training, dev selection, ASR validation limitation, verdict `keep_base_rnd_only` (R&D-only; no candidate promoted). |
| `asr_cublas_runtime.py` | Standalone non-pinned ASR runtime helper: verifies pinned `ctranslate2`/`faster-whisper`/`nvidia-cublas-cu12` versions + cuBLAS 12 libs, launches child commands with `LD_LIBRARY_PATH` set at process start; `--self-test` CPU/synthetic/offline. |
| `requirements-asr-cu12.txt` | Pinned CUDA 12 cuBLAS fix layered on `requirements-v3.txt` (`ctranslate2==4.9.5`, `faster-whisper==1.2.1`, `nvidia-cublas-cu12==12.9.3.13`); never pins torch/torchaudio. |
| `asr_runtime_evidence_cpu.md` / `.json` | 31 Dec 2026 CPU-only runtime check + standalone 11-language real-audio ASR validation evidence: 0 loader errors, 4/11 languages trusted (`hi`, `ml`, `or`, `ta`); R&D-only, not a pinned gate pass. |
| `indicconformer_asr.py` | Standalone non-pinned IndicConformer CTC int8 ASR backend (`sherpa_onnx.OfflineRecognizer.from_nemo_ctc`), pinned 12-file snapshot SHA-256 verification, `v3_asr.validate_asr_languages`-compatible `engine_for`/`transcribe`; `--self-test` CPU/synthetic/no-network. |
| `indicconformer_validate_asr.py` | Standalone R&D runner for real frozen-probe ASR validation with IndicConformer; checks v3 config pins + v2 freeze binding and labels fresh freeze_sha256 mismatch as standalone evidence only. |
| `requirements-asr-indicconformer.txt` | Pinned `sherpa-onnx==2.0.4` dependency for the standalone IndicConformer ASR validation helper (never pins torch/torchaudio). |
| `indicconformer_asr_evidence.md` / `.json` | 1 Jan 2027 standalone CPU real-audio ASR coverage evidence: 12/12 snapshot files verified, 0 errors, **11/11 languages ASR-trusted** under pinned v3 thresholds; non-pinned R&D evidence only, not a gate pass or candidate promotion. |
| `selfcheck.py` | Local CPU-only self-check suite for manifest, parquet fetch/prep, F5 dataset loader, tiny train + resume, and tiny export round-trip. |

## Prerequisites

1. Accept gated terms in a browser with the same HF account whose token you use:
   - model `AI4Bharat/IndicF5` (MIT per card, gated-auto)
   - datasets `ai4bharat/Rasa`, `ai4bharat/indicvoices_r`, `ai4bharat/IndicVoices`, `ARTPARK-IISc/Vaani` (all CC-BY-4.0, gated-auto)
2. Use a temporary **read-only** HF account for R&D. No script here uploads
   anything. Never paste tokens into chat, notebooks, or commits. Rotate/revoke
   any token that was exposed in chat. In Colab use a notebook Secret named
   `HF_TOKEN`; locally set `HF_TOKEN` in the environment.
3. Current token state (checked live): Rasa rows/parquet accessible; IndicVoices-R,
   IndicVoices, Vaani metadata/tree accessible but `/rows` and parquet resolve
   return 403/404 until terms are accepted.

## 1. Rebuild manifest (optional; already generated)

```bash
export HF_TOKEN=...   # or use colab userdata / hf auth login
python train/build_slice_manifest.py --out train/slice_manifest.json
```

Live manifest summary (generated 2026-12-24 UTC):

- Rasa rev `632f55c7ac59`, IndicVoices-R rev `5f4495c91d50`, IndicVoices rev
  `c96f9088f138`, Vaani rev `1beac5fa6a71`.
- All 11 IndicF5 languages have every required schema field.
- `train_slice` (Stage A clone + Stage B style + held-out style + held-out
  speaker, first shard each): **14.88 GB** total before row filtering;
  per-language 1.22-1.96 GB including held-out shards (Stage A+B alone
  0.69-1.10 GB; Malayalam 0.75 GB). Never download full datasets (~388 GB Rasa,
  ~1.05 TB IndicVoices-R, ~745 GB IndicVoices, ~3.6 TB Vaani).
- `dialect_pool` (IndicVoices valid + Vaani first shard, evaluation prompts
  only): **8.85 GB** total.
- `smoke`: no shard download; 12 train + 4 eval Malayalam Rasa clips via rows
  API.

## 2. Colab T4 smoke (PASSED 24 Dec 2026)

Saved evidence: `train/colab_smoke_report.json` and `train/colab_smoke_report.md`.
Measured on a free Colab Tesla T4 (14.56 GiB, `torch 2.14.1+cu130`, CUDA 13.0):
2 fresh steps + resume to 4, AMP bf16, grad checkpointing, EMA, 12 train / 4
eval Malayalam Rasa clips, export. Training gates passed: 0 nonfinite
micro-batches, exact micro-batch cursor resume (`4 -> 4`), phases ended at
steps 2 and 4. Peak VRAM allocated **7.584 / 7.581 GiB** (reserved 7.746 /
7.732 GiB); pure step times 2.10, 2.40, 3.34, 2.43 s for T=294/503/705/712
frames at batch 2 x grad accum 2. Losses `0.4394, 0.4277, 1.5280, 0.7939`
(4-step pipeline sanity, not a quality claim). Export wrote 447 tensors,
1,402,789,408 bytes, SHA-256 `bdfcd61e...8ce0ce`; base SHA matched
`ba7f3671...a1865c`. Total 532 s: most wall time was Colab disk writes for
5.1 GiB checkpoints and the 1.4 GiB export, not GPU steps.
**AMP note:** `--amp fp16` produced NaN forward losses on this T4/base model
(20/28 micro-batches in a trial, dropped by the trainer, with zero steps
advanced by them); `--amp bf16` was clean (0 nonfinite). Smoke defaults to
bf16 and refuses to export unless training gates pass.

Notebook flow:

1. Upload/copy the `train/` folder to `/content/train` (or mount Drive).
2. Runtime -> Change runtime type -> T4 GPU.
3. Install extras (does not reinstall CUDA torch):

   ```bash
   pip install -q -r /content/train/requirements-train.txt
   ```

4. Add notebook Secret `HF_TOKEN` (read-only token, terms accepted).
5. Dry-run locally on CPU is safe and downloads nothing:

   ```bash
   python train/colab_smoke.py --dry-run
   ```

6. On Colab T4 run the bounded smoke (default 12 train / 4 eval Malayalam
   clips, 2 fresh steps + resume to 4, AMP bf16, grad checkpointing, EMA):

   ```bash
   python /content/train/colab_smoke.py \
     --workdir /content/voxforge-smoke \
     --max-minutes-phase 8
   ```

   Or open `colab_smoke.ipynb` and run its cells.

`colab_smoke.py` writes under `--workdir`:

- `IndicF5/` pinned checkout (`13f7c4d627cc10111aea8fe9c0039462cacacdc7`)
- `base_model/` official config/vocab/safetensors + SHA check against known base
  SHA (`ba7f3671...a1865c`, local mirror copy verified)
- `data/{lang}_rasa_train`, `data/{lang}_rasa_eval` (rows API only, held-out
  text hashes excluded)
- `prepared/{train,eval}` with F5 `raw/`, `duration.json`, `metadata.jsonl`,
  `stats.json`
- `run/model_last.pt`, `run/model_<step>.pt`, `run/run_summary.json`,
  `run/train_log.jsonl`, `run/run_config.json`
- `export/model.safetensors` + `export/export_manifest.json`
- `smoke_report.json` and `smoke_report.md` with **measured** T4 VRAM,
  sec/step, loss, phase 1 -> resume phase 2 continuity, and export counts.

Checkpoint/export I/O note: on this Colab T4 the 5.1 GiB checkpoint write took
~160–176 s and the 1.4 GiB export ~107 s, so smoke uses `--save-every 0` and
saves once per phase. `sec_per_step` in `run_summary.json` includes checkpoint
write time and is not a pure GPU step benchmark; use the per-step
`step_time_s`/`train_log.jsonl` entries for compute speed. For real runs, use
a larger `--save-every` (e.g. 100+) and delete old `model_<step>.pt` files to
avoid filling Colab disk. The smoke fits batch 2 x grad accum 2 comfortably
(~7.0 GiB VRAM headroom); only increase batch/frame budget after reading the
measured report. If a phase hits its time budget with 0 completed steps,
increase `--max-minutes-phase` or reduce `--sample-batch-size`/`--train-clips`;
do not silently shrink the run.

## 2b. Bounded Malayalam Stage A+B run (COMPLETED 24 Dec 2026, no quality gain)

Full report: `train/malayalam_stage_ab_report.md` / `.json`; raw files in `train/stage_ab_evidence/`.

- **Data:** 721 rows, 1.1304 h, 132 speakers, 12 styles. Stage A IndicVoices-R train shards 0/1/2 (321 clips, 0.5848 h, 130 speakers, Extempore/Read); Stage B Rasa train shards 0+28 (400 clips, 0.5456 h, 2 voices 194 M / 206 F, 10 styles). Held-out: 16 clone probes from IndicVoices-R test (16 speakers, 8 F / 8 M, speaker/text-disjoint) and 20 style probes from Rasa test (10 styles × 2 voices, sentence-disjoint from Stage B, voices seen in training).
- **Training:** 150 steps (`schedule-steps 150`), sample batch 2 × grad-accum 2, max-duration 10 s, lr 1e-5, warmup 20, `--amp bf16`, grad checkpointing, EMA, seed 666, `--save-every 0`. Result `status=ok`, `stop_reason=max_steps`, 0 → 150 steps, 300 micro-batches, 0 nonfinite / 0 AMP-skipped / 0 oversized batches. Losses: first 0.5002, last 0.5161, mean 0.6123 (first-25 0.6157, mid-25 0.6126, last-25 0.5799). Pure step time mean **2.674 s** (median 2.631, min 1.669, max 5.221); total invocation **432.66 s**; peak VRAM alloc **7.613 GiB**, reserved 9.016 GiB.
- **Checkpoint/export:** `model_last.pt` 5,394,120,264 bytes (SHA-256 `a54b5d5b...b922c`); EMA export 447 tensors (364 transformer + 83 copied Vocoder), 1,402,789,408 bytes (SHA-256 `d36259f0...cba0247`), base SHA unchanged (`ba7f3671...a1865c`). Export loaded in sidecar (`/health` ready, cloning capable) and produced 72/72 HTTP 200 WAVs across base and fine-tuned probe runs.
- **Held-out eval** (Vegam Malayalam ASR CUDA int8, Resemblyzer speaker cosine, librosa YIN F0 + RMS energy, same payloads/seed 1234):
  - All 36 probes base → fine-tuned: CER 0.1484 → 0.1485, speaker cos gen↔ref 0.8794 → 0.8757, F0 SD deviation 0.540 → 0.646 st, F0 mean deviation 0.911 → 1.007 st, energy SD deviation 0.627 → 0.609 dB. 0 clipped, 0 non-Malayalam script.
  - Clone 16: CER 0.2375 → 0.2325 (-0.0049, CI includes 0), speaker cos 0.8809 → 0.8765 (**-0.0044, CI excludes 0, worse**), F0 SD dev +0.1925 st (worse).
  - Style 20: CER 0.0772 → 0.0812 (+0.0040, CI includes 0), speaker cos 0.8782 → 0.8751 (**-0.0032, worse**), F0 mean dev +0.1725 st (worse).
- **Verdict:** pipeline works end-to-end but 150 steps (<1 epoch; 600 clip views) did not improve clone or style quality over base; a few small metrics moved slightly worse. Needs more steps + larger Stage A data and a larger held-out listener/classifier pass before any quality claim. Dialect remains ungraded; license gates unchanged.

## 2c. Expanded Malayalam Stage A+B run (COMPLETED 25 Dec 2026, 1500 steps, no quality gain)

Full report: `train/malayalam_stage_ab_expanded_report.md` / `.json`; raw current-run files in `train/stage_ab_expanded_evidence/current_run/`.

- **Data:** Stage A IndicVoices-R train shards 0–25: 3,089 clips, 5.5836 h, 294 speakers (Extempore 2699 / Read 390); Stage B Rasa train parquet shards 0–11 (female) + 28–39 (male): 700 clips, 1.0354 h, 2 proxy speakers, 10 styles × 2 genders × 35 clips. Combined 3,789 rows, 6.6191 h, 296 speakers, 12 styles, language tag normalized to `ml`. Held-out probes: 112 pairs = 80 style (all 7 Rasa test shards, 10 styles × 2 voices × 4 clips) + 32 clone (both IndicVoices-R test shards, 16 speakers × 2 clips).
- **Training:** 1500 steps (`schedule-steps 1500`), sample batch 2 × grad-accum 2, max-duration 10 s, lr 1e-5, warmup 50, min-lr-ratio 0.1, `--amp bf16`, grad checkpointing, EMA, seed 666, `--save-every 250` (periodic 5 GiB checkpoints deleted after export). Result `status=ok`, `stop_reason=max_steps`, 0 → 1500, 3000 micro-batches, 0 nonfinite / 0 AMP-skipped / 0 oversized. Losses: first 0.6082, last 0.5252, mean 0.6724 (first-25 0.6009, mid-25 0.7446, last-25 0.6459). Pure step mean **2.702 s** (median 2.731, min 1.466, max 4.270); total invocation **4,941.52 s** (82.4 min); peak VRAM alloc **7.62 GiB**, reserved 9.854 GiB.
- **Checkpoint/export:** `model_last.pt` 5,394,120,264 bytes (SHA-256 `e26cfb15...b38c4cec68`); EMA export 447 tensors (364 transformer + 83 copied vocoder), 1,402,789,408 bytes (SHA-256 `82f30642...a39cbf7`), base SHA unchanged (`ba7f3671...a1865c`). Downloaded and SHA-verified locally at `models/indicf5-malayalam-stage-ab-v2/` with `config.json` + `checkpoints/vocab.txt` + `export_manifest.json` + R&D-only `LICENSE_GATE.txt`; not a release candidate. Sidecar loaded the export and served all 224 base/fine-tuned probe requests HTTP 200 (112 each), 24 kHz mono PCM16, 0 failed, 0 identical base/fine-tuned hashes, 1 fine-tuned clone output clipped.
- **Held-out eval (112 pairs, eval v2):** base → fine-tuned all: CER 0.0861 → 0.0970 (**+0.0109**, 95% CI [0.0005, 0.0253] worse), speaker cos gen↔ref 0.8709 → 0.8705 (flat), gen↔target-real 0.8481 → 0.8504 (CI crosses 0), F0 SD dev vs ref 0.671 → 0.671, F0 mean dev 1.047 → 0.980, energy SD dev 0.677 → 0.599 (**−0.0779** [−0.1296, −0.0244] closer to ref).
  - Clone 32: CER 0.1119 → 0.1306 (**+0.0187** [0.0008, 0.0445] worse); speaker cos gen↔ref 0.8358 → 0.8326 (CI crosses 0); F0 SD dev 0.767 → 0.974 (**+0.2075** [0.0275, 0.4044] worse); clone top-1 14/32 → 12/32, margin +0.0009 [−0.0060, 0.0071].
  - Style 80: CER 0.0758 → 0.0836 (CI crosses 0); speaker cos gen↔ref 0.8849 → 0.8857 (CI crosses 0); energy SD dev 0.6065 → 0.5104 (**−0.0961** [−0.1524, −0.0405] closer to ref); F0 SD dev 0.633 → 0.550 (CI [−0.1678, 0.0020] crosses 0).
- **Blind A/B:** 112-item kit built (`eval/ab/` manifests + rating sheet in evidence); native-listener ratings pending.
- **Verdict:** training/export/eval pipeline is reproducible, but 1500 steps still show **no measurable clone/style gain over base**, with significant ASR CER regression (all + clone) and clone F0-spread mismatch; style energy-spread alignment improved. Do not release as an improvement; keep base as serving default until a checkpoint beats base with CIs + listener evidence. Investigate Stage A/B balance, lr/EMA schedule, longer multi-epoch run, more Stage A speakers/hours and more than 2 expressive voices. Dialect ungraded; license gates unchanged.

## 2d. Fine-tune v2 pre-registered pipeline (IMPLEMENTED + PRE-REGISTERED, NOT YET RUN)

Full plan, pinned recipe, gates, session commands and blockers:
`train/FINE_TUNE_V2_SETUP.md`; pinned config: `train/v2_eval_frozen_config.json`.
No v2 data, checkpoint, rating or quality result exists yet. Base `IndicF5` stays
the serving default.

- **Freeze before training:** session 0 builds fresh Malayalam eval (120 style +
  64 clone probes; 32 balanced held-out IV-R speakers from train shards 26+) +
  50 other-language spot-check probes, disjoint from old 112 probes and all v2
  train/dev rows, and binds the freeze to the config SHA-256.
- **Data:** bounded Stage A (`ml,hi,ta,te,bn`, 12–20 h, ≥500 speakers, ≥30
  speaker-disjoint dev speakers) + Stage B (all 11 languages, both genders, ≤15%
  of clip views); total ≤25 h; exclusions/audit fail loudly.
- **Training (one recipe):** official `AI4Bharat/IndicF5` base rev `fb652a96...`,
  seed `20261226`, lr `1e-5`, warmup `100`, schedule `4000`, bf16 +
  grad-checkpointing + EMA, batch 2 × accum 2, pilot `≤1500` steps, full `4000`
  steps via exact resume, saves every 250.
- **Selection/stop:** dev composite gates on base + EMA grid
  `[500,1000,1500,2000,3000,4000]` (+ time-budget last step); pilot continues only
  if any checkpoint improves dev CER/ref-spk/target-real spk with 0 unusable
  outputs; final candidate only if eligible (lower CER, non-worse speaker/ref/
  top-1/F0/energy, 0 clipped); otherwise keep base.
- **Fresh gates:** all CER delta < 0 with CI95 high < 0; clone target-real delta
  ≥ 0 with CI95 low ≥ -0.005; top-1 not worse; style CER/F0/energy not worse;
  clipped/script failures 0; retention spot-check pooled CER ≤ +0.02, per-language
  ≤ +0.03 (Odia ASR-unsupported, audio health only). Listener gate (≥2 native
  Malayalam listeners) and AI4Bharat weight clearance remain pending.
- **Driver commands (Colab; full details in `FINE_TUNE_V2_SETUP.md`):**
  `python train/v2_colab_driver.py --session 0` (freeze), then T4 sessions 1
  (pilot + early-stop), 2 (full + select + export), 3 (frozen grade + kit), using
  `--restore-from <snapshot zip>` when switching runtimes. No uploads; token is
  read from `HF_TOKEN`/Colab Secret and never printed.
- **Local CPU self-tests (all passing):** `freeze_v2_eval.py --self-test`,
  `build_v2_data.py --self-test`, `v2_dev_eval.py --self-test`,
  `v2_eval.py --self-test`, `v2_colab_driver.py --self-test` (plus `--dry-run`).

## 2e. Fine-tune v3 OmniVoice LoRA pipeline (COMPLETED 30 Dec 2026, R&D-only, keep base)

Full plan, pinned recipe, gates, session commands and blockers:
`train/FINE_TUNE_V3_SETUP.md`; pinned config: `train/v3_eval_frozen_config.json`.
Run completed 30 Dec 2026 on free Colab T4 (sessions 0–2, commit `ce53a82`);
verdict `keep_base_rnd_only`, `release_ready=false`, 0/6 LoRA checkpoints eligible,
no candidate promoted, no fresh/spot synthesis or blind kit built. Base
`AI4Bharat/IndicF5` remains the serving default; v3 is R&D-only and OmniVoice
weights (CC-BY-NC) / bundled Higgs audio tokenizer (Boson Audio Higgs Audio 2
Community License) block any release. Full result: `train/v3_rnd_report.md` /
`train/v3_rnd_report.json`.

- **Why v3:** v2 IndicF5 pilot stopped at pilot (0/3 checkpoints eligible, exact
  resume unavailable). On the same frozen 184 Malayalam probes, OmniVoice
  zero-shot was stronger on clone target-real speaker cosine (`0.8841` vs
  `0.8666`, CI95 low `+0.0098`), clone top-1 (`51/64` vs `50/64`) and style
  prosody deviations, but failed the v2 fresh gate (CER delta `+0.0022`, 3
  clipped, script failures) using Whisper `medium`, which is unreliable for
  Malayalam/Odia. v3 tests whether one LoRA fine-tune on pinned v2 data can pass
  fresh + retention gates with routed, validated ASR.
- **Pinned inputs:** OmniVoice snapshot `k2-fsa/OmniVoice@3fc979d1cd72` (13
  files), Higgs tokenizer `bosonai/higgs-audio-v2-tokenizer@815a03f1b57d` (7),
  Vegam Malayalam ASR (5), Systran faster-whisper-medium (6), Aksabar Odia ASR
  (9); pinned OmniVoice master source archive SHA `e164fed7...ff21`, tree SHA
  `cfb1ede9...2ba6` (LoRA support; PyPI 0.2.1 lacks it). Every file verified by
  size + SHA-256; driver never uploads.
- **Reused v2 data/freeze:** exact v2 data recipe keys + `seed=20261226`
  (`train_rows=8015`, `dev_rows=466`, `13.9509 h`/`0.7887 h`,
  `data_sha256=5268a34b...8027`), `build_v3_manifest.py` maps `or→ory` and
  verifies WAV hashes; frozen eval `probes.json` SHA `3f2302e3...a433` (184
  Malayalam) + `spotcheck_probes.json` SHA `f7b012fe...4c81` (50 across 10
  languages) is bound fail-closed to the pinned v2 config/freeze hashes.
- **Training (one recipe, seed `20261228`):** LoRA `r=16`, `alpha=32`,
  dropout `0.05`, targets q/k/v/o/gate/up/down projections + save
  `audio_embeddings,audio_heads`; lr `1e-4` cosine, 1500 steps, saves every 250
  (`keep_last_n_checkpoints=0`), fp16, `max_batch_size 16`, `batch_tokens 2048`,
  grad accum 4. Driver overrides only local model path + resume checkpoint,
  enforces the T4 wall-clock cap (`max_minutes=210`), rescues complete
  checkpoints, quarantines incomplete ones, and resumes in session 2 if short.
- **Grading:** routed ASR `ml→vegam_ct2`, `or→aksabar_hf`, other 9→
  `systran_ct2`; every invocation validates real reference/target audio and only
  ASR-trusted languages get CER/script claims (`min_clips=4`, 0 errors, script ok
  ≥0.8, mean CER ≤0.35). Untrusted languages are audio-health/speaker/prosody
  only; fresh gate requires all probe languages trusted and full coverage.
- **Selection/verdict:** dev grid `[250,500,750,1000,1250,1500]` uses the pinned
  v2 pure `select_candidate(..., mode="selection")` rule; only a promoted adapter
  is synthesized once on fresh + spotcheck probes. Blind kit built only if both
  gates pass; final verdict always `release_ready=false` and
  `native_listener_ratings=null`, with license blockers listed.
- **Run result (30 Dec 2026):** training completed 1500/1500 steps
  (`stop_reason=max_steps`, `4921.96 s`, 0 nonfinite losses), with 6 complete
  checkpoints and exported adapters; dev synthesis produced 92 probes for base +
  each checkpoint (0 failed). Dev selection was `keep_base` (0/6 eligible): base
  CER mean `0.0178`, ref spk `0.9080`, target-real spk `0.8633`, clone top-1
  `44/48`, F0 std `0.6973`, energy std `0.5698`, clipped `6`; no candidate
  improved CER and all had clipped outputs (5–7). ASR validation trusted only
  Odia (`aksabar_hf`: 8 clips, script rate `1.0`, CER `0.0448`); the other 10
  languages (including `ml`) were untrusted because CTranslate2 failed with
  `Library libcublas.so.12 is not found or cannot be loaded`, so only 4 Odia
  style probes were ASR-graded (88 unsupported; `asr_gates_passed=false`).
  Fix the CTranslate2 CUDA 12 cuBLAS runtime and pin it before any v4
  pre-registration; do not weaken ASR validation gates post hoc.
- **Driver commands (Colab; full details in `FINE_TUNE_V3_SETUP.md`):**
  `python train/v3_colab_driver.py --session 0 --workdir /content/voxforge-v3`
  (CPU runtime/source/snapshots/frozen eval), then T4 sessions 1 (data/tokenize/
  train) and 2 (resume if needed, dev select, frozen grade, kit, final verdict).
  Dry-run locally with `--session 0|1|2 --dry-run --skip-install`.
- **Local CPU self-tests (all passing):** `v3_eval.py --self-test`,
  `v3_asr.py --self-test`, `v3_omnivoice_synth.py --self-test`,
  `build_v3_manifest.py --self-test`, `v3_colab_driver.py --self-test`, plus
  `v3_colab_driver.py --session 0|1|2 --dry-run --skip-install`.

### ASR cuBLAS CUDA 12 runtime prerequisite (non-pinned helper)

v3 ASR validation on a Colab CUDA 13 runtime (`torch 2.14.1+cu130`) failed for
every CTranslate2-graded language with
`Library libcublas.so.12 is not found or cannot be loaded`: CTranslate2 `4.9.5`
loads cuBLAS 12 at runtime, which CUDA 13 does not ship. Only the Odia
Hugging Face engine worked, so 10 of 11 languages could not be ASR-validated.

`nvidia-cublas-cu12==12.9.3.13` supplies `libcublas.so.12` and
`libcublasLt.so.12` under `site-packages/nvidia/cublas/lib`, and CTranslate2
needs that directory on `LD_LIBRARY_PATH` when the child process starts (setting
`os.environ` inside an already-running Python process is unreliable). The
standalone, non-pinned helper checks versions/libs and launches ASR commands
correctly without editing pinned v2/v3 files or gates:

```bash
pip install -r train/requirements-v3.txt -r train/requirements-asr-cu12.txt
python train/asr_cublas_runtime.py check --out /tmp/asr_runtime_check.json
python train/asr_cublas_runtime.py run -- \
  python train/v3_eval.py validate-asr --eval-dir /content/voxforge-v3/eval_frozen \
  --v3-config train/v3_eval_frozen_config.json \
  --frozen-config train/v2_eval_frozen_config.json \
  --vegam-dir <vegam_snapshot> --aksabar-dir <aksabar_snapshot> \
  --systran-dir <systran_snapshot> --asr-device cuda --asr-compute-type int8
```

`check --require-gpu` fails closed if no CUDA GPU is visible. On a fresh runtime
a rebuilt frozen eval reproduces the pinned `probes.json` /
`spotcheck_probes.json` hashes only when built at the pinned path
`/content/voxforge-v2/eval_frozen`; `freeze_sha256` still differs because
`exclusions.json`/`freeze_manifest.json` embed timestamps, so the pinned
`validate-asr` binding intentionally refuses it. Never weaken or re-pin gates
post hoc; use a runtime that still has the pinned frozen eval or record fresh
rebuild validation as standalone R&D evidence only. Local CPU self-test:
`python train/asr_cublas_runtime.py --self-test`.

31 Dec 2026 CPU-only check + standalone real-audio evidence (full table:
`train/asr_runtime_evidence_cpu.md` / `.json`): the helper resolved
`libcublas.so.12`/`libcublasLt.so.12` and all 11 languages ran with 0
transcription errors, but only 4/11 languages were ASR-trusted (`hi`, `ml`,
`or`, `ta`); `as`, `bn`, `gu`, `kn`, `mr`, `pa`, `te` failed script/CER
thresholds (mostly wrong-script or high-CER transcripts), so the pinned routed
Whisper stack still lacks ASR coverage for those 7 languages. CUDA GPU
inference remains unverified (CPU-only runtime).

### IndicConformer standalone ASR coverage (non-pinned helper)

`train/indicconformer_asr.py` + `train/indicconformer_validate_asr.py` add a
separate non-pinned IndicConformer CTC int8 backend using
`sherpa_onnx==2.0.4` (`train/requirements-asr-indicconformer.txt`), CPU-only
with no CUDA/cuBLAS dependency. The pinned snapshot
(`parismitaglobalsolutions/indicconformer-sherpa-onnx@9721eb71...`, 12 files:
`tokens.txt` + `<lang>/model.int8.onnx`) is size+SHA-256 verified; official
AI4Bharat per-language CTC weights are card-licensed MIT (gated-auto) and the
conversion snapshot card is Apache-2.0.

1 Jan 2027 standalone CPU real-audio evidence (full tables:
`train/indicconformer_asr_evidence.md` / `.json`): 4 probes (8 clips) per
language, 0 transcription errors, **11/11 languages trusted** (`as`, `bn`,
`gu`, `hi`, `kn`, `ml`, `mr`, `or`, `pa`, `ta`, `te`; mean CER `0.0000`–`0.0844`,
script ok `1.0` for all), 60.4 s validation wall time. This is R&D evidence
only: it uses the pinned probe hashes/config binding but replaces the pinned
routed Whisper backend, and the fresh `freeze_sha256` is timestamp-bound so
pinned `validate-asr` still fails closed. It does not change the v3 verdict
(`keep_base_rnd_only`), does not promote a candidate, and does not imply
release clearance. v4 pre-registration remains gated on a clean-license
base/tokenizer path and reviewed pinning/commit of any ASR route change. Local
CPU self-test: `python train/indicconformer_asr.py --self-test`.

## 3. Bounded slice commands (per language example: Malayalam)

Get the exact shard path from `train/slice_manifest.json` under
`languages[].stages.<stage>.shard`. `fetch_slice.py --source parquet` downloads
only that one file if `--parquet` is not local.

### Stage A clone base: IndicVoices-R train

```bash
python train/fetch_slice.py \
  --source parquet \
  --hf-repo ai4bharat/indicvoices_r \
  --parquet "Malayalam/train-00000-of-00115.parquet" \
  --kind indicvoices_r --config Malayalam --language Malayalam --split train \
  --out slices/malayalam/stage_a_raw \
  --max-clips 600 --max-scan-rows 20000 \
  --min-duration 2.0 --max-duration 10.0 \
  --min-snr 10 --max-cer 0.2 --max-per-speaker 4 --min-distinct-speakers 30 \
  --require-full
```

This fails loudly if fewer than 600 clips or fewer than 30 distinct speakers
survive. The shard path above is Malayalam's current manifest entry; re-check
it after regenerating the manifest (HF dataset revisions change).

### Stage B expressive styles: Rasa train

```bash
python train/fetch_slice.py \
  --source parquet \
  --hf-repo ai4bharat/Rasa \
  --parquet "Malayalam/train-00000-of-00056.parquet" \
  --kind rasa --config Malayalam --language Malayalam --split train \
  --out slices/malayalam/stage_b_raw \
  --max-clips 400 --max-scan-rows 20000 \
  --min-duration 2.0 --max-duration 8.0 \
  --styles "HAPPY,ANGER,SAD,FEAR,SURPRISE,DISGUST,CONV,NEWS,WIKI,BOOK" \
  --max-per-speaker 0 --require-full
```

Rasa has only two voices per language/gender; `speaker_id` is a documented
proxy (`rasa_<gender>`), not a real speaker identity. Mix Stage A + Stage B;
do not train only on Rasa.

### Held-out evaluation prompts

```bash
# Rasa test: sentence-disjoint style prompts
python train/fetch_slice.py \
  --source parquet --hf-repo ai4bharat/Rasa \
  --parquet "Malayalam/test-00000-of-00007.parquet" \
  --kind rasa --config Malayalam --language Malayalam --split test \
  --out slices/malayalam/heldout_style_raw \
  --max-clips 100 --min-duration 2.0 --max-duration 8.0 \
  --exclude-text-hashes slices/malayalam/stage_b_raw/metadata.jsonl \
  --max-per-speaker 0 --require-full

# IndicVoices-R test: speaker-disjoint clone prompts
python train/fetch_slice.py \
  --source parquet --hf-repo ai4bharat/indicvoices_r \
  --parquet "Malayalam/test-00000-of-00002.parquet" \
  --kind indicvoices_r --config Malayalam --language Malayalam --split test \
  --out slices/malayalam/heldout_speaker_raw \
  --max-clips 150 --min-duration 2.0 --max-duration 10.0 \
  --exclude-text-hashes slices/malayalam/stage_a_raw/metadata.jsonl \
  --exclude-speakers slices/malayalam/stage_a_raw/metadata.jsonl \
  --max-per-speaker 0 --require-full
```

Prepare train and eval with explicit overlap checks:

```bash
python train/prepare_dataset.py --input slices/malayalam/stage_a_raw --out prepared/malayalam/stage_a
python train/prepare_dataset.py --input slices/malayalam/stage_b_raw --out prepared/malayalam/stage_b
python train/prepare_dataset.py --input slices/malayalam/heldout_style_raw \
  --out prepared/malayalam/heldout_style \
  --exclude-metadata prepared/malayalam/stage_b/metadata.jsonl
python train/prepare_dataset.py --input slices/malayalam/heldout_speaker_raw \
  --out prepared/malayalam/heldout_speaker \
  --exclude-metadata prepared/malayalam/stage_a/metadata.jsonl \
  --exclude-speaker-overlap
```

For a multi-language run repeat per language; combine prepared `metadata.jsonl`
rows under one training directory (point `wav_path` to the local WAVs) or train
per-language and evaluate separately. Stage A+B both go into the trainer's
one dataset.

### Dialect/region prompt pool (evaluation only, not training)

```bash
# IndicVoices valid (fields include district/state)
python train/fetch_slice.py \
  --source parquet --hf-repo ai4bharat/IndicVoices \
  --parquet "malayalam/valid-00000-of-00002.parquet" \
  --kind indicvoices --config malayalam --language Malayalam --split valid \
  --out slices/malayalam/dialect_iv_raw \
  --max-clips 100 --min-duration 2.0 --max-duration 10.0 \
  --require-nonempty-any district,state --max-per-speaker 0 --require-full

# Vaani train (transcript field; isTranscriptionAvailable must be true)
python train/fetch_slice.py \
  --source parquet --hf-repo ARTPARK-IISc/Vaani \
  --parquet "audio/Malayalam/train-00000-of-00163.parquet" \
  --kind vaani --config "audio/Malayalam" --language Malayalam --split train \
  --out slices/malayalam/dialect_vaani_raw \
  --max-clips 100 --min-duration 2.0 --max-duration 10.0 \
  --require-nonempty-any district,state --max-per-speaker 0 --require-full
```

Caveat: `district`/`state` are geographic metadata, not phonetic dialect labels.
Do not claim dialect accuracy from these without a human/ASR-stratified grading
plan. These prompts stay out of training.

### Rasa rows-API alternative (no shard download)

```bash
python train/fetch_slice.py --source rasa-rows --kind rasa \
  --dataset ai4bharat/Rasa --config Malayalam --split train --language Malayalam \
  --out slices/malayalam/rasa_rows \
  --max-clips 12 --scan-pages 4 --min-duration 2.0 --max-duration 8.0 \
  --styles "HAPPY,ANGER,SAD,FEAR,SURPRISE,DISGUST,CONV,NEWS,WIKI,BOOK" \
  --seed 666 --require-full
```

## 4. Training command (after smoke passes)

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
  --amp bf16 --grad-checkpointing --ema --save-every 100 --seed 666
```

- Use `--batch-size-type frame --batch-frames 1600 --max-samples 4` only after
  the smoke reports VRAM headroom; frame mode packs by total mel frames.
- Use `--amp bf16` on T4 (measured clean). Do not switch to `--amp fp16` without
  re-running the nonfinite-loss gate; fp16 forward produced NaNs on this base
  model in the T4 trial.
- On Colab, run one phase per invocation with the same `--max-steps`/`--schedule-steps`
  (or same `--schedule-steps` horizon) and `--max-minutes` ~180-240, then rerun
  with `--resume`; `model_last.pt` stores model/EMA/optimizer/scheduler/step,
  micro-batch cursor, scaler state, and torch RNG state. Fresh runs refuse to
  overwrite an existing `model_last.pt`.
- Resume is designed to continue the same data cursor/LR horizon. Local CPU
  check showed identical step/cursor/scheduler/RNG and losses to printed 6
  decimals, with tiny (~1e-5) weight differences from non-deterministic CPU
  threaded reductions; not claimed bitwise on GPU.
- Non-finite losses are logged and skipped without corrupting weights;
  oversized batches (`B*T > --max-batch-frames`) are logged and skipped.
- Exit code 130 on Ctrl-C after saving `model_last.pt`.

## 5. Export back to VoxForge-IndicF5 layout

```bash
python train/export_indicf5.py \
  --checkpoint runs/malayalam-stage-ab/model_last.pt \
  --base-dir /content/voxforge-smoke/base_model \
  --out-dir exports/malayalam-stage-ab \
  --weights ema
```

Output `exports/malayalam-stage-ab/` has `config.json`,
`checkpoints/vocab.txt`, `model.safetensors` (364 transformer tensors + 83
copied Vocos vocoder tensors = 447 keys, same as base), and
`export_manifest.json` with hashes. VoxForge sidecar then uses:

```bash
INDICF5_MODEL=/absolute/path/to/exports/malayalam-stage-ab
```

Full export was round-trip tested locally: exporting the base-converted
checkpoint reproduced all 447 keys and tensor values byte-for-byte identical to
`models/indicf5-base/model.safetensors` (size 1,402,789,408 bytes).

## 6. Local self-check (CPU, already run)

Raw machine-readable result: `train/selfcheck_report.json` (run 2026-12-24 UTC,
Python 3.13.13, `--include-heavy`, `ok: true`, ~4 min CPU). Reproduce:

```bash
python train/selfcheck.py \
  --workdir C:/Windows/Temp/opencode/voxforge-selfcheck-final \
  --f5-src C:/Windows/Temp/opencode/indicf5-git \
  --include-heavy
```

Latest results:

| Check | Evidence |
|---|---|
| Manifest | 11 languages, 4 gated CC-BY-4.0 datasets, 0 missing schema fields, train slice 14.88 GB, dialect pool 8.85 GB |
| Real parquet fetch + prep | 6 Malayalam Rasa test clips, 6 styles, 6 rows prepared 24 kHz mono, 0 dropped, 26.87 s total; upstream F5 `CustomDatasetPath` loaded 6 rows, columns `[audio_path, text, duration]`, first frame len 478.31 |
| `colab_smoke --dry-run` | OK, no missing scripts, no downloads (CPU dry-run) |
| Tiny DiT train + EMA + grad checkpointing | 4-step full run vs 2-step + `--resume` to 4: steps 4/4, micro-batch cursor 8/8, scheduler and CPU RNG equal, losses identical at 6 dp `[8.051255, 10.659985, 9.021536, 9.625814]`; max weight diff online 6.94e-6, EMA 2.76e-6 (CPU reduction nondeterminism); fresh rerun refused overwrite |
| Tiny export round-trip | 54 transformer + 2 copied tensors (56), vocoder preserved, transformer == EMA, exported safetensors reloads through trainer loader |
| Heavy real-base round-trip | `convert_checkpoint` meta check: 364/364 CFM keys matched, 0 missing/unexpected/shape mismatch; `export_indicf5`: 447 keys (364 transformer + 83 vocoder), 0 value mismatches, 1,402,789,408 bytes, SHA-256 `ba7f3671...a1865c` identical to `models/indicf5-base/model.safetensors` |
| Real direct init (manual) | Full CFM built on CPU: 337,096,804 params; `load_safetensors_weights` loaded all 364 transformer keys from real `model.safetensors` in 3.7 s, 83 vocoder keys skipped |

Local CPU checks prove plumbing; the Colab T4 smoke above proves one bounded
pipeline (init -> bf16 train -> exact resume -> export) on real hardware with
measured VRAM/time. Neither proves fine-tune quality.

### Known limits

- Smoke step count is only a pipeline test (init -> train -> resume -> export),
  not evidence of quality improvement. Neither the bounded 150-step Stage A+B
  run nor the expanded 1500-step run (3,789 rows / 6.62 h / 296 speakers,
  112-probe eval v2) showed a measurable clone/style gain over base; the
  expanded run significantly worsened ASR CER overall/clone and clone F0-spread
  deviation (see §2b/§2c and `train/malayalam_stage_ab_expanded_report.md`).
  Keep base as serving default until held-out CIs + native-listener A/B support
  a checkpoint.
- Stage A+B evaluation limits: style probes share Rasa's two voices with
  training and use prosody proxies (F0 spread/mean, energy spread, rate) with no
  emotion classifier or human panel; dialect remains ungraded. Language tags
  differed across sources (`ml` vs `Malayalam`) — normalize before multi-language
  merging.
- T4 fp16 AMP produced frequent nonfinite forward losses; bf16 is the measured
  safe mode. Other GPUs (Ampere+) should still re-check nonfinite counts.
- Official weight SHA may differ from the mirror SHA; `colab_smoke` reports it
  and does not silently treat the mirror as release-clear. Official gated
  `AI4Bharat/IndicF5` still needs accepted terms + browser login with the token
  account.
- `train_slice` all-11-language download is ~14.9 GB; free Colab disk is tight.
  Prefer per-language slices (or start with Malayalam) and Stage A+B only.
- Checkpoint size is 5.1 GiB and Colab disk writes are slow (~3 min each);
  budget I/O or use fewer saves/old-checkpoint cleanup.
