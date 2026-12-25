# Malayalam Stage A+B IndicF5 expanded fine-tune (1500 steps) — T4 report

*25 Dec 2026. Raw evidence: `train/stage_ab_expanded_evidence/current_run/`; machine-readable report: `train/malayalam_stage_ab_expanded_report.json`. Prior 150-step run remains in `train/stage_ab_evidence/` and `train/malayalam_stage_ab_report.md`.*

## Verdict

The expanded 1500-step Stage A+B bf16 fine-tune completed cleanly on a free Colab Tesla T4, exported EMA weights, loaded through the VoxForge IndicF5 sidecar, and synthesized all 224 base/fine-tuned probe requests (112 each) with HTTP 200.

**Held-out evaluation still shows no measurable clone/style gain over the official base model; some metrics regressed.**

- Overall ASR CER worsened significantly: 0.0861 → 0.0970, paired Δ **+0.0109** (95% CI [0.0005, 0.0253]).
- Clone CER worsened significantly: 0.1119 → 0.1306, Δ **+0.0187** [0.0008, 0.0445].
- Clone F0-spread deviation vs reference worsened significantly: 0.767 → 0.974 st, Δ **+0.2075** [0.0275, 0.4044].
- Speaker similarity / clone top-1 accuracy did not improve: cosine gen↔ref flat (−0.0003 [−0.0031, 0.0024]); clone top-1 14/32 → 12/32, margin Δ +0.0009 [−0.0060, 0.0071].
- One style proxy improved: energy-spread deviation vs reference on style probes 0.6065 → 0.5104 dB, Δ **−0.0961** [−0.1524, −0.0405] (closer to reference).
- Native-listener blind A/B sheet built (112 items); listener ratings are pending and not claimed here.

Do not claim quality improvement from this run. Keep the official base model as serving default until a checkpoint beats base on held-out metrics with CIs and listener evidence.

## 1. Run

| Item | Value |
|---|---|
| Hardware / stack | Tesla T4 14.56 GiB, torch 2.14.1+cu130, CUDA 13.0 |
| Base model | official `AI4Bharat/IndicF5` rev `fb652a96...`, `model.safetensors` SHA-256 `ba7f3671...a1865c` |
| Upstream source | `ai4bharat/IndicF5` commit `13f7c4d627cc...` |
| Stage A | IndicVoices-R train shards 0–25: 3,089 clips, 5.5836 h, 294 speakers, Extempore 2699 / Read 390 |
| Stage B | Rasa train parquet shards 0–11 (female) + 28–39 (male): 700 clips, 1.0354 h, 2 proxy speakers, 10 styles × 2 genders × 35 clips |
| Combined train | 3,789 rows, 6.6191 h, 296 unique speakers, 12 unique styles, language tag `ml` only |
| Schedule | 1500 steps, schedule 1500, lr 1e-5, warmup 50, min-lr-ratio 0.1, max-duration 10 s |
| Batch | sample batch 2 × grad-accum 2 (4 clips/step; 3000 micro-batches; 6000 clip views) |
| AMP / memory | `--amp bf16`, grad checkpointing, EMA on; peak alloc **7.62 GiB**, reserved 9.854 GiB |
| Seed / saves | seed 666; `--save-every 250` (old periodic checkpoints deleted after export) |
| Result | `status=ok`, `stop_reason=max_steps`, step 0 → 1500 |
| Time | 4,941.52 s total (82.4 min); pure step time mean 2.702 s (median 2.731, min 1.466, max 4.270; sum 4,053.1 s); `sec_per_step=3.294` includes checkpoint I/O |
| Losses | first 0.6082, last 0.5252, mean 0.6724, median 0.5838, min 0.3553, max 4.5872; first-25 0.6009, mid-25 0.7446, last-25 0.6459 |
| Safety gates | 0 nonfinite losses, 0 AMP-skipped steps, 0 oversized batches skipped; 1500/1500 step events |
| Checkpoint | `model_last.pt` 5,394,120,264 bytes, SHA-256 `e26cfb15...b38c4cec68` |
| Export | EMA → 447 tensors (364 transformer + 83 copied vocoder), 1,402,789,408 bytes, SHA-256 `82f30642...a39cbf7`; base SHA unchanged. Local copy: `models/indicf5-malayalam-stage-ab-v2/` (SHA-256 reverified, R&D-only `LICENSE_GATE.txt`). |
| Sidecar | `/health` ready, backend `indicf5`, cloning capable, CUDA; 224/224 synthesis requests HTTP 200 |

License warning from `export_manifest.json`: do not release weights until the IndicF5 weight license/provenance chain is confirmed with AI4Bharat; Rasa, IndicVoices-R, IndicVoices and Vaani are CC-BY-4.0 and need attribution.

## 2. Held-out evaluation

Design: 112 probe pairs, each synthesized by base and fine-tuned EMA exports with identical payloads (reference audio+transcript, target text, `language=ml`, seed 1234, NFE 32), graded with:

- ASR: `smcproject/vegam-whisper-medium-ml-int8` on CUDA int8.
- Speaker: Resemblyzer `VoiceEncoder` on CUDA.
- Prosody: `librosa.yin` F0 at 16 kHz + 20 ms RMS energy; CER over normalized Malayalam Unicode.
- Statistics: paired bootstrap, 5,000 resamples, seed 20261224.

Probes:

- **Clone (32):** IndicVoices-R test (both test shards), 16 speakers (8 F / 8 M), 2 probes/speaker; speaker- and text-disjoint from Stage A.
- **Style (80):** Rasa Malayalam test (all 7 test shards), 10 styles × 2 Rasa voices × 4 target clips; sentence-disjoint from Stage B; Rasa's two voices are seen in Stage B (proxy speakers, not speaker-disjoint).

All 224 outputs were valid 24 kHz mono PCM16 WAVs, 0 failed, 0 base/fine-tuned WAV hashes identical, 0 non-Malayalam ASR script. One fine-tuned clone output clipped (base 0). Blind A/B kit: 112 items (`eval/ab/ab_manifest.json`, `ab_answer_key.json`, `ab_rating_sheet.csv`, `ab_listen.html`); native-listener ratings pending.

### Aggregate metrics (base → fine-tuned)

| Split | n | ASR CER | ASR char-sim | Speaker cos gen↔ref | Speaker cos gen↔target-real | F0 SD dev vs ref (st) | F0 mean dev vs ref (st) | Energy SD dev vs ref (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 112 | 0.0861 → 0.0970 | 0.9419 → 0.9368 | 0.8709 → 0.8705 | 0.8481 → 0.8504 | 0.671 → 0.671 | 1.047 → 0.980 | 0.677 → 0.599 |
| Clone | 32 | 0.1119 → 0.1306 | 0.9167 → 0.9050 | 0.8358 → 0.8326 | 0.7655 → 0.7659 | 0.767 → 0.974 | 0.817 → 0.755 | 0.854 → 0.822 |
| Style | 80 | 0.0758 → 0.0836 | 0.9520 → 0.9495 | 0.8849 → 0.8857 | 0.8811 → 0.8841 | 0.633 → 0.550 | 1.140 → 1.070 | 0.607 → 0.510 |

Lower deviations vs reference are better. Clone top-1 speaker accuracy 14/32 (0.4375) → 12/32 (0.3750); margin 0.0468 → 0.0478; rank histogram in `grade_summary.json`.

### Paired deltas (fine-tuned − base, 95% bootstrap CI, 5,000 resamples)

| Metric | All Δ [95% CI] | Clone Δ [95% CI] | Style Δ [95% CI] |
|---|---:|---:|---:|
| ASR CER | **+0.0109 [0.0005, 0.0253]** | **+0.0187 [0.0008, 0.0445]** | +0.0078 [−0.0032, 0.0250] |
| ASR char-sim | −0.0051 [−0.0117, 0.0002] | −0.0117 [−0.0279, 0.0008] | −0.0025 [−0.0092, 0.0027] |
| Speaker cos gen↔ref | −0.0003 [−0.0031, 0.0024] | −0.0032 [−0.0097, 0.0031] | +0.0008 [−0.0020, 0.0036] |
| Speaker cos gen↔target-real | +0.0023 [−0.0010, 0.0056] | +0.0005 [−0.0080, 0.0091] | +0.0030 [−0.0001, 0.0062] |
| F0 SD dev vs ref | −0.0004 [−0.0848, 0.0903] | **+0.2075 [0.0275, 0.4044]** | −0.0835 [−0.1678, 0.0020] |
| F0 mean dev vs ref | −0.0675 [−0.1520, 0.0138] | −0.0619 [−0.1956, 0.0700] | −0.0698 [−0.1745, 0.0351] |
| Energy SD dev vs ref | **−0.0779 [−0.1296, −0.0244]** | −0.0325 [−0.1509, 0.0878] | **−0.0961 [−0.1524, −0.0405]** |
| F0 SD dev vs target real | +0.0546 [−0.0398, 0.1490] | **+0.2056 [0.0237, 0.3984]** | −0.0058 [−0.1121, 0.0995] |
| Target duration ratio | +0.0004 [−0.0038, 0.0042] | +0.0072 [0.0010, 0.0153] | −0.0023 [−0.0074, 0.0015] |
| Speaking-rate rel. err | +0.0025 [−0.0019, 0.0076] | +0.0028 [−0.0062, 0.0108] | +0.0024 [−0.0024, 0.0090] |
| Speaker top-1 margin | — | +0.0009 [−0.0060, 0.0071] | — |

Pairs improved on CER: clone 6/32, style 17/80. Pairs improved on speaker cosine: clone 16/32, style 40/80. Significant CIs that exclude zero point mostly to ASR regression on all/clone, clone F0-spread mismatch, and energy-spread alignment improvement on style/all. Unadjusted for multiple comparisons.

### Per-style (base → fine-tuned, n=8 each)

| Style | CER | Speaker cos | F0 SD dev (st) | F0 mean dev (st) | Energy SD dev (dB) |
|---|---:|---:|---:|---:|---:|
| HAPPY | 0.083 → 0.086 | 0.898 → 0.901 | 0.849 → 0.650 | 1.324 → 1.086 | 0.632 → 0.471 |
| ANGER | 0.082 → 0.147 | 0.914 → 0.917 | 0.629 → 0.509 | 1.029 → 1.006 | 0.472 → 0.271 |
| SAD | 0.058 → 0.069 | 0.849 → 0.855 | 0.564 → 0.486 | 1.131 → 0.866 | 0.511 → 0.601 |
| FEAR | 0.025 → 0.021 | 0.868 → 0.871 | 0.621 → 0.595 | 0.897 → 0.988 | 0.621 → 0.667 |
| SURPRISE | 0.092 → 0.098 | 0.881 → 0.882 | 0.527 → 0.530 | 1.607 → 1.389 | 0.416 → 0.336 |
| DISGUST | 0.199 → 0.191 | 0.885 → 0.885 | 0.689 → 0.527 | 1.154 → 1.008 | 0.816 → 0.596 |
| CONV | 0.048 → 0.045 | 0.871 → 0.876 | 0.632 → 0.614 | 1.222 → 1.521 | 0.613 → 0.401 |
| NEWS | 0.045 → 0.048 | 0.889 → 0.885 | 0.570 → 0.446 | 0.890 → 0.921 | 0.490 → 0.443 |
| WIKI | 0.087 → 0.087 | 0.903 → 0.899 | 0.502 → 0.699 | 0.676 → 0.734 | 0.703 → 0.588 |
| BOOK | 0.041 → 0.045 | 0.890 → 0.886 | 0.748 → 0.440 | 1.466 → 1.181 | 0.790 → 0.729 |

Per-style n=8, unadjusted descriptive only.

## 3. Limits and next move

- 1500 steps at effective batch 4 over 3,789 rows is ~1.6 epochs of clip views; more steps alone may not fix the failure mode. The expanded run still did not beat base, and clone CER/F0-spread moved significantly worse while style energy-spread alignment improved.
- Investigate before spending more T4 hours: whether the 700-clip / 2-voice Rasa Stage B is over-weighted relative to Stage A, whether lr/EMA schedule or 1500-step cosine decay underfit/overfit, and whether the one clipped clone output signals vocoder instability. Try a longer multi-epoch schedule with validation checkpoint selection and more speakers/hours, plus more than two expressive voices per language.
- Style probes share Rasa's two voices with training and use prosody proxies only; native-listener A/B ratings are still pending. Clone set is 16 speakers/32 probes; add more speakers and held-out prompt diversity.
- Dialect/accent remains ungraded; need IndicVoices/Vaani district/state slices plus labeled listening.
- Release gates unchanged: CC-BY-4.0 attribution for Rasa/IndicVoices-R/IndicVoices/Vaani, IndicF5 weight license confirmation with AI4Bharat, and revoke/rotate the temporary HF token. No uploads were performed.

## 4. Evidence

`train/stage_ab_expanded_evidence/current_run/` contains run summary/config, JSONL step log, export manifest, 224 synthesis outputs (WAV + metadata), grade results/summary, paired bootstrap, probes, blind A/B manifests/answer key/rating sheet, build/train logs. Prior lost-runtime small logs remain in `train/stage_ab_expanded_evidence/` (not current-run eval results). SHA-256 hashes of key files are in `train/malayalam_stage_ab_expanded_report.json` under `evidence_files`.

Evidence archive SHA-256: `462889457d624d5641d460c90604c93551b7c098fd07d4760f3a8d95972ce69a` (42,927,382 bytes).

Exported safetensors downloaded and SHA-256 verified locally: `models/indicf5-malayalam-stage-ab-v2/model.safetensors` (1,402,789,408 bytes, SHA-256 `82f30642...a39cbf7`, matching `export_manifest.json`), with `config.json`, `checkpoints/vocab.txt`, and `export_manifest.json` copied from the base/export. This checkpoint is **not** a quality-improvement release candidate; it remains R&D-only under the license gate (`LICENSE_GATE.txt`), and base stays the serving default. Do not load it as production default.
