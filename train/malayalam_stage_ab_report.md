# Malayalam Stage A+B IndicF5 fine-tune — bounded Colab T4 run

*24 Dec 2026. Raw evidence: `train/stage_ab_evidence/`; machine-readable report: `train/malayalam_stage_ab_report.json`.*

## Verdict

The bounded 150-step Stage A+B fine-tune completed cleanly on a free Colab Tesla T4 and the exported EMA checkpoint loads and synthesizes through VoxForge's IndicF5 sidecar (72/72 requests HTTP 200).

**Held-out evaluation shows no measurable clone/style improvement over the official base model.** ASR CER is flat (+0.0001 all; -0.0049 clone; +0.0040 style), speaker cosine is slightly lower (-0.0037 all; -0.0044 clone), and most style-prosody deviations are flat or slightly worse. This is an underfit sanity run, not a quality win; do not claim improvement from these numbers.

## 1. Run

| Item | Value |
|---|---|
| Hardware / stack | Tesla T4 14.56 GiB, torch 2.14.1+cu130, CUDA 13.0 |
| Base model | official `AI4Bharat/IndicF5` rev `fb652a96...`, `model.safetensors` SHA-256 `ba7f3671...a1865c` |
| Upstream source | `ai4bharat/IndicF5` commit `13f7c4d627cc...` |
| Data | 721 rows, 1.1304 h, 132 speakers, 12 styles (2 language tags: `ml` and `Malayalam`, both Malayalam) |
| Stage A | IndicVoices-R train shards 0/1/2: 321 clips, 0.5848 h, 130 speakers, Extempore/Read |
| Stage B | Rasa train shards 0+28: 400 clips, 0.5456 h, 2 voices (194 M / 206 F), 10 styles |
| Schedule | 150 steps, schedule 150, lr 1e-5, warmup 20, min-lr-ratio 0.1, max-duration 10 s |
| Batch | sample batch 2 x grad-accum 2 (4 clips/step; 300 micro-batches; 600 clip views) |
| AMP / memory | `--amp bf16`, grad checkpointing, EMA on; peak alloc **7.613 GiB**, reserved 9.016 GiB |
| Seed / saves | seed 666; `--save-every 0`; final `model_last.pt` only |
| Result | `status=ok`, `stop_reason=max_steps`, step 0 → 150 |
| Time | 432.66 s total; pure step time mean 2.674 s (median 2.631, min 1.669, max 5.221; sum 401.1 s); `sec_per_step=2.884` includes checkpoint write |
| Losses | first 0.5002, last 0.5161, mean 0.6123, median 0.5401, min 0.3781, max 2.2032; first-25 mean 0.6157, mid-25 0.6126, last-25 0.5799 |
| Safety gates | 0 nonfinite losses, 0 AMP-skipped steps, 0 oversized batches skipped; 150/150 step events |
| Checkpoint | `model_last.pt` 5,394,120,264 bytes, SHA-256 `a54b5d5b...b922c` |
| Export | EMA weights → 447 tensors (364 transformer + 83 copied vocoder), 1,402,789,408 bytes, SHA-256 `d36259f0...cba0247`; base SHA unchanged |
| Sidecar export check | `/health` ready, backend `indicf5`, cloning capable, CUDA; probe synthesis succeeded |

License warning from `export_manifest.json`: do not release weights until the IndicF5 weight license/provenance chain is confirmed with AI4Bharat; Rasa and IndicVoices-R are CC-BY-4.0 and need attribution.

## 2. Held-out evaluation

Design: 36 probe pairs, each synthesized by base and fine-tuned exported checkpoints with identical payloads (reference audio+transcript, target text, `language=ml`, seed 1234, IndicF5 default NFE 32), then graded with:

- ASR: `smcproject/vegam-whisper-medium-ml-int8` on CUDA int8 (same Malayalam ASR as pilot/VoxForge Malayalam path).
- Speaker: Resemblyzer `VoiceEncoder` on CUDA.
- Prosody: `librosa.yin` F0 at 16 kHz + 20 ms RMS energy; CER over normalized Malayalam Unicode.

Probes:

- **Clone (16):** Malayalam IndicVoices-R test, 16 speakers (8 F / 8 M), 2 clips/speaker; clip A reference, clip B text target. Speaker- and text-disjoint from Stage A.
- **Style (20):** Rasa Malayalam test, 10 styles × 2 Rasa voices; clip A reference in same style/voice, clip B text target. Sentence-disjoint from Stage B; Rasa voices are seen in Stage B (not speaker-disjoint).

All 72 outputs were valid 24 kHz WAVs, 0 clipped, 0 non-Malayalam ASR script, and 0 base/fine-tuned WAV hashes were identical.

### Aggregate metrics (base → fine-tuned)

| Split | n | ASR CER | ASR char-sim | Speaker cos gen↔ref | Speaker cos gen↔target-real | F0 SD dev vs ref (st) | F0 mean dev vs ref (st) | Energy SD dev vs ref (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 36 | 0.1484 → 0.1485 | 0.9020 → 0.9026 | 0.8794 → 0.8757 | 0.8219 → 0.8209 | 0.540 → 0.646 | 0.911 → 1.007 | 0.627 → 0.609 |
| Clone | 16 | 0.2375 → 0.2325 | 0.8417 → 0.8457 | 0.8809 → 0.8765 | 0.7725 → 0.7690 | 0.606 → 0.799 | 0.730 → 0.730 | 0.772 → 0.682 |
| Style | 20 | 0.0772 → 0.0812 | 0.9503 → 0.9481 | 0.8782 → 0.8751 | 0.8613 → 0.8624 | 0.487 → 0.524 | 1.057 → 1.229 | 0.511 → 0.551 |

### Paired deltas (fine-tuned − base, 95% bootstrap CI, 5,000 resamples)

| Metric | Clone Δ [95% CI] | Style Δ [95% CI] |
|---|---:|---:|
| ASR CER | -0.0049 [-0.0133, 0.0036] | +0.0040 [-0.0053, 0.0128] |
| ASR char-sim | +0.0039 [-0.0043, 0.0115] | -0.0022 [-0.0084, 0.0039] |
| Speaker cos gen↔ref | **-0.0044 [-0.0089, -0.0002]** | **-0.0032 [-0.0062, -0.0003]** |
| Speaker cos gen↔target-real | -0.0035 [-0.0091, 0.0020] | +0.0010 [-0.0028, 0.0052] |
| F0 SD deviation vs ref | **+0.1925 [0.0037, 0.4087]** | +0.0375 [-0.1165, 0.2005] |
| F0 mean deviation vs ref | 0.0000 [-0.1594, 0.1719] | **+0.1725 [0.0345, 0.3090]** |
| Energy SD deviation vs ref | -0.0900 [-0.2844, 0.0725] | +0.0400 [-0.0890, 0.1590] |
| Speaking-rate rel. err | +0.0003 [-0.0011, 0.0016] | **+0.0044 [0.0001, 0.0125]** |

Pairs improved on CER: clone 7/16, style 3/20. Pairs improved on speaker cosine: clone 6/16, style 8/20. Few CIs exclude zero, and those that do are small and in the worse direction (unadjusted for multiple comparisons). Treat differences as noise/negligible regression, not improvement.

### Per-style (base → fine-tuned, n=2 each)

| Style | CER | Speaker cos | F0 SD dev (st) |
|---|---:|---:|---:|
| ANGER | 0.142 → 0.142 | 0.942 → 0.940 | 0.165 → 0.510 |
| BOOK | 0.147 → 0.173 | 0.866 → 0.865 | 0.190 → 0.285 |
| CONV | 0.108 → 0.108 | 0.837 → 0.839 | 0.650 → 1.080 |
| DISGUST | 0.042 → 0.055 | 0.901 → 0.902 | 0.460 → 0.565 |
| FEAR | 0.084 → 0.062 | 0.827 → 0.815 | 0.170 → 0.485 |
| HAPPY | 0.021 → 0.030 | 0.894 → 0.885 | 0.145 → 0.235 |
| NEWS | 0.000 → 0.000 | 0.896 → 0.892 | 0.660 → 0.070 |
| SAD | 0.000 → 0.040 | 0.866 → 0.867 | 0.620 → 0.355 |
| SURPRISE | 0.041 → 0.016 | 0.850 → 0.839 | 1.000 → 0.895 |
| WIKI | 0.187 → 0.187 | 0.904 → 0.908 | 0.805 → 0.760 |

## 3. Limits and next move

- 600 clip views over 721 rows is <1 epoch; 150 steps cannot be expected to beat a strong base. Next run needs more steps (pure step time 2.67 s ⇒ 1,000 steps ≈ 45 min compute; budget checkpoint saves/cleanup) and a larger Stage A slice (more speakers/hours), then re-run the same held-out protocol.
- Style probes share Rasa voices with Stage B and use prosody proxies only; no emotion classifier or listener panel. Add human/classifier grading and a larger style set.
- Dialect/accent remains ungraded; need IndicVoices/Vaani district/state slices plus labeled listening.
- Language tags are inconsistent (`ml` in IndicVoices-R vs `Malayalam` in Rasa); normalize before multi-language merges (did not affect this Malayalam run).
- Keep release gates visible: dataset CC-BY-4.0 attribution, IndicF5 weight license confirmation with AI4Bharat, and revoke the temporary HF token when done. No uploads were performed.

## 4. Evidence manifest

`train/stage_ab_evidence/` contains the raw run summary/config, JSONL step log, export manifest, grade summary, per-probe metrics, bootstrap CIs, and the exact eval scripts (`run_synth.py`, `grade_eval.py`). SHA-256 and sizes are recorded in `train/malayalam_stage_ab_report.json` under `evidence_files`.

| File | Bytes | SHA-256 (short) |
|---|---:|---|
| `run_summary.json` | 5,926 | `b2446cd1...66419` |
| `run_config.json` | 1,760 | `462741a5...fa572` |
| `train_log.jsonl` | 30,748 | `59ba414b...bec413` |
| `export_manifest.json` | 1,220 | `e9d6d9d7...ae589` |
| `grade_summary.json` | 11,841 | `961dd69a...cb8a1` |
| `per_probe_metrics.json` | 94,569 | `74f694c8...37979` |
| `paired_bootstrap.json` | 1,714 | `93ff9e83...f1e5` |
| `run_synth.py` | 3,421 | `863ba39f...900f5e` |
| `grade_eval.py` | 14,969 | `6da91e2d...a594b` |
