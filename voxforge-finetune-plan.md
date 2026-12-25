# VoxForge fine-tuning plan (IndicF5 clone track)

*Updated 24 December 2026. Grounded in the live `amg555/voxforge` repo (v0.14.2, commit `7091fc8`, AGPL-3.0) and a local VoxForge sidecar pilot. The previous Piper-only revision is superseded.*

## 1. Decision

| Track | Engine | Languages | Reference cloning | License gate | Role |
| --- | --- | --- | --- | --- | --- |
| Primary expressive + clone | **IndicF5** (11 Indian languages) | as, bn, gu, hi, kn, ml, mr, or, pa, ta, te | Yes, zero-shot reference audio + transcript | Upstream gated MIT; default `Aditya02/IndicF5` mirror unverified, VoxForge treats as restricted/unknown | Fine-tune externally on Rasa + IndicVoices-R, load local checkpoint into VoxForge |
| CPU / non-clone coverage | **Piper** | Broad Indic coverage by voice | **No** reference cloning; speaker adaptation = fine-tune on target speaker | Clean per-voice licenses | Fill the 11 scheduled languages IndicF5 lacks; CPU fallback |
| Broad R&D only | **OmniVoice** | 646 languages | Yes, zero-shot | Code Apache-2.0, **weights CC-BY-NC** | Non-commercial experiments only; not for a clean release |

- There is no clean single model that covers all 22 scheduled Indian languages plus zero-shot voice cloning.
- VoxForge has **no TTS fine-tuning pipeline**. Training happens outside the repo; VoxForge only loads the resulting checkpoint through the neural sidecar.
- Do not train only on Rasa: Rasa has only two voices per language. Mix Rasa (style) with IndicVoices-R (multi-speaker clone base).
- Other models checked: `Indic-Speak` (22 Indian languages + English, no cloning), `Qwen3-TTS` (10 global languages, no Indic coverage), `Sooktam2` (11 Indian languages + Indian English, lacks Assamese, license/training pipeline unverified).

## 2. Live VoxForge integration contract

- `scripts/neural_sidecar.py` already contains an inline IndicF5 runtime (F5-TTS 0.6.2 inference + pinned Vocos 0.1.0). No mirror Python code is executed.
- Remote-code opt-in is required: `VOXFORGE_ALLOW_INDICF5_REMOTE_CODE=1`.
- Local checkpoint:
  ```powershell
  $env:VOXFORGE_ALLOW_INDICF5_REMOTE_CODE='1'
  $env:INDICF5_MODEL='D:\path\to\indicf5-finetuned'
  $env:VOXFORGE_SIDECAR_DEVICE='cpu'   # or cuda
  python scripts\neural_sidecar.py --backend indicf5 --port 9000
  ```
- Local model directory must contain `config.json`, vocab file per `vocab_path` (`checkpoints/vocab.txt`), `model.safetensors`, plus the pinned Vocos files (`charactr/vocos-mel-24khz` revision `0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21`).
- Other env vars: `INDICF5_REVISION`, `VOXFORGE_SIDECAR_PORT`.
- `/synthesize` body: `text`, `reference_audio` (base64), `reference_transcript`, optional `language`, `num_step`. For IndicF5 the inline runtime hardcodes `nfe_step=32`, `cfg_strength=2.0`, `sway_sampling_coef=-1.0`; `num_step` is ignored for IndicF5.
- Output is 24 kHz mono WAV. Response headers include `X-VoxForge-Backend: indicf5`, `X-VoxForge-Device`, `X-VoxForge-Transcript-Source`.
- Measured pilot speed: CPU 6 threads, `torch 2.15.0+cpu` → ~4–5 minutes per 3–6 s clip (`nfe_step=32`). Use GPU for realistic iteration.
- Local Windows note: torchaudio 2.11+ delegates `torchaudio.load()` to TorchCodec, which needs shared FFmpeg libraries. Without them the sidecar returns HTTP 500 `TorchCodec is required`. The pilot used a non-invasive launcher shim backed by `soundfile` (`pilot/run_sidecar_soundfile_shim.py`); upstream/sidecar packaging should bundle a compatible FFmpeg or use a soundfile fallback.
- License gates in repo: IndicF5's default mirror license is unverified, so VoxForge gates it as restricted/unknown. Upstream `AI4Bharat/IndicF5` is gated MIT; upstream F5 weights are not used by IndicF5. Verify the exact weight/data license chain before any release.

## 3. Data stack and slicing

| Dataset | Role for this plan | Scale / shape | License / gate | Caveats |
| --- | --- | --- | --- | --- |
| `ai4bharat/Rasa` | Expressive styles: neutral, 6 Ekman emotions, commands, conversation, news, narration | 1,145.44 h, 640,950 utts, 22 languages × F/M, 48 kHz mono, ~388 GB | CC-BY-4.0, gated | Only 2 voices/language; no district labels |
| `ai4bharat/indicvoices_r` | Multi-speaker clone base (read speech) | 1,704 h, 10,496 speakers, 22 languages, 48 kHz, ~1.05 TB | CC-BY-4.0, gated | Read speech, not expressive |
| `ai4bharat/IndicVoices` | Dialect/region prompt pool + speaker diversity | ~23.7K h collected, ~51K speakers, 400+ districts, 22 languages, 745 GB | CC-BY-4.0, gated | Spontaneous, noisy; filter for TTS quality |
| `Vaani` (IISc) | Additional dialect/region audio | ~31,278 h audio, ~2,000 h transcribed, 156K speakers, 165 districts, 105 languages, 3.62 TB | CC-BY-4.0, gated | Hindi-heavy transcription; district is geographic proxy |
| LIMMITS / IndicTTS | Optional studio voice clone bases | Studio corpora | IITM license, **not CC-BY** | Verify before any release |

**Slicing rules for free Colab / local pilot:**
- Never download full Rasa (388 GB), IndicVoices-R (1 TB), IndicVoices (745 GB), or Vaani (3.6 TB).
- Rasa: use authenticated HF datasets-server rows API for short reference/target clips (signed WAV URLs), or fetch a single parquet shard at a time. `Malayalam/test-00000-of-00007.parquet` is 242.6 MB and gave 484 test rows across 16 style labels.
- IndicVoices-R/IndicVoices/Vaani: live manifest now exists at `train/slice_manifest.json` (from `train/build_slice_manifest.py`) with dataset revisions, licenses, exact first shard per role/language, row budgets, held-out rules, and size caps. Bounded profiles: `smoke` (rows API only, no shard), `train_slice` Stage A+B + held-out = **14.88 GB** all 11 languages before row filtering (per language 1.22–1.96 GB including held-out shards; Stage A+B alone 0.69–1.10 GB, Malayalam 0.75 GB), `dialect_pool` = **8.85 GB**. `train/fetch_slice.py` extracts only filtered 2–10 s clips (24 kHz mono), with `--min-distinct-speakers` and `--require-full` failure guards.
- Use a temporary read-only HF account for gated downloads; uploads only from the real account. Accept dataset terms in the browser first. Rotate any token shared in chat. Current token state: Rasa works; IndicVoices-R/IndicVoices/Vaani resolve still returns 403/404 until terms are accepted.

## 4. Fine-tune recipe (IndicF5, 11 languages)

1. **Verify weights license**: record provenance for base `model.safetensors` and Vocos; do not ship the unverified mirror checkpoint.
2. **Slice dataset** (per language balance; exact hours sized to T4 time budget):
   - Stage A clone base — IndicVoices-R: target ~2–5 h/language, 30–80 speakers/language, both genders, clean 2–10 s clips, transcript verified.
   - Stage B style — Rasa: target ~0.5–1.5 h/language balanced across happy/anger/sad/fear/surprise/disgust + neutral/conversation/news; keep F/M balance.
   - Dialect test/prompt set — IndicVoices or Vaani slices with district/state metadata; keep separate from training.
3. **Held-out design**: sentence-disjoint and speaker-disjoint test sets; 20+ unseen prompts per language; style and dialect subsets; never use eval prompts as references.
4. **External training** (train outside VoxForge; Colab notebook/scripts in `train/`):
   - Training source is upstream GitHub `ai4bharat/IndicF5` pinned at `13f7c4d627cc10111aea8fe9c0039462cacacdc7` (not the mirror). Its `finetune_cli.py --pretrain` is never loaded and `Trainer` only reads `model_last.pt`; `train/convert_checkpoint.py` writes the F5-compatible EMA init checkpoint (`--verify-f5-src` meta-checks 364/364 keys) if the upstream CLI is used.
   - Working trainer: `train/indicf5_finetune.py` reuses pinned upstream CFM/DiT + IndicF5 vocab and adds direct safetensors init (no random init), bf16/fp16 autocast + GradScaler, gradient checkpointing, EMA, dynamic frame or fixed sample batches, exact micro-batch cursor + RNG + scaler resume, step/wall-clock caps, JSONL loss/VRAM logs, and F5-compatible `model_last.pt`/`model_<step>.pt`.
   - Colab T4 smoke **PASSED (24 Dec 2026)**: `train/colab_smoke.py` fetched 12 Malayalam Rasa train + 4 test clips via rows API, prepared, trained 2 steps fresh (bf16), resumed to 4, exported, and passed strict training gates. Evidence: `train/colab_smoke_report.json`/`.md`. Measured T4: peak VRAM alloc **7.584 GiB** / reserved 7.746 GiB, pure step times 2.10/2.40/3.34/2.43 s, zero nonfinite micro-batches, exact cursor resume (`4 -> 4`), losses `0.4394/0.4277/1.5280/0.7939`, export 447 tensors (1,402,789,408 bytes, SHA `bdfcd61e...8ce0ce`), total 532 s (dominated by 5.1 GiB checkpoint + 1.4 GiB export disk writes). **AMP finding:** fp16 forward produced NaN losses (20/28 micro-batches in trial); bf16 is clean and is the default. Base model SHA matched known `ba7f3671...a1865c`.
   - Self-checked locally on CPU: real base safetensors init loads all 364 transformer keys (337.1 M params); tiny DiT train+resume matches step/cursor/scheduler/RNG/losses, with ~1e-5 weight diff from CPU reductions; tiny and full export round-trips reproduce 447 keys (base export is byte-identical, SHA `ba7f3671...a1865c`). Evidence: `train/selfcheck_report.json`.
   - **Bounded Malayalam Stage A+B (24 Dec 2026, completed, no quality gain):** 721 rows / 1.1304 h / 132 speakers / 12 styles (Stage A IndicVoices-R 321 clips, 0.5848 h, 130 speakers; Stage B Rasa 400 clips, 0.5456 h, 2 voices, 10 styles). 150 steps bf16, batch 2 × grad-accum 2, lr 1e-5, EMA; 0 nonfinite, pure step time mean 2.674 s, total 432.66 s, peak VRAM alloc 7.613 GiB. EMA export: 447 tensors, 1,402,789,408 bytes, SHA `d36259f0...cba0247`; sidecar loaded it and served 72/72 probes. Held-out 36 probe pairs (16 clone speakers, 20 style pairs): base → fine-tuned CER 0.1484 → 0.1485, speaker cos gen↔ref 0.8794 → 0.8757, F0 SD deviation 0.540 → 0.646 st; clone speaker cos -0.0044 and clone F0 SD dev +0.193 st (CIs exclude 0, worse); style speaker cos -0.0032 and F0 mean dev +0.173 st (worse). Verdict: pipeline proven, no quality improvement at <1 epoch. Evidence: `train/malayalam_stage_ab_report.json`/`.md`, `train/stage_ab_evidence/`.
   - Free-Colab budget note: checkpoint writes take ~3 min each on Colab disk; use `--save-every 100+` for real runs, delete old `model_<step>.pt` files, and do not shrink runs silently. Smoke fits batch 2 x grad accum 2 with ~7 GiB headroom.
5. **Export**: `train/export_indicf5.py` writes `config.json`, `checkpoints/vocab.txt`, `model.safetensors` (364 transformer + 83 copied Vocos keys) + `export_manifest.json` with hashes; point `INDICF5_MODEL` at it and verify `/health` reports `backend=indicf5`.
6. **Evaluation gates** (all before release):
   - ASR round-trip CER/WER per language (script-aware; phonetic check for script mismatches).
   - Speaker similarity cosine vs reference and vs non-target speakers (Resemblyzer/ECAPA); require own-ref > non-target margin.
   - Style retention: F0 median/range, energy variation, duration/speaking-rate, plus native-listener A/B (or validated emotion classifier).
   - Dialect/regional listening panel for IndicVoices/Vaani slices; Rasa cannot grade dialect.
   - 11-language coverage table; 22-language coverage comes from the Piper track, not IndicF5.

## 5. Release, attribution, and licensing

- Rasa, IndicVoices-R, IndicVoices, Vaani: **CC-BY-4.0**, attribution required; list datasets, versions, and modifications in model card and `THIRD_PARTY_LICENSES`.
- LIMMITS/IndicTTS: IITM license; verify compatibility before use or release.
- IndicF5: upstream `AI4Bharat/IndicF5` gated MIT; community mirror `Aditya02/IndicF5` has no verified weight license. Get explicit provenance/approval from AI4Bharat or use a licensed checkpoint before shipping fine-tuned weights.
- VoxForge app is AGPL-3.0; keep sidecar/model loading behavior transparent and reproducible.
- Voice cloning consent: require user confirmation that reference audio is self-recorded or consented; no impersonation/default cloning of public figures.

## 6. Pilot results (24 Dec 2026)

Full report: `pilot/PILOT_REPORT.md`; raw metrics: `pilot/out/grade_report.json`; rendered tables: `pilot/out/pilot_summary.md`.

**Verdict:** VoxForge's unmodified IndicF5 sidecar works end-to-end on CPU; zero-shot cloning covers all 11 IndicF5 languages; expressive style control is **not yet established**; dialect/accent is **not graded**.

- **Smoke** (PAN female Punjabi prompt → Hindi): 24 kHz mono, 5.917 s, 0 clipped, 490 s CPU; ASR script similarity 0.934, CER 0.066; speaker cosine 0.8587 to own PAN reference.
- **11-language coverage:** 11/11 valid unclipped clips (1.98–3.69 s), ASR mean 0.792 / min 0.659 / max 1.000, CER mean 0.265; speaker cosine to own ref mean 0.843 / min 0.784 / max 0.909; own-ref top-1 10/11 (Telugu second behind Tamil, margin 0.055). CPU 160–383 s per clip at 32 NFE steps.
- **ASR caveat:** Malayalam uses `smcproject/vegam-whisper-medium-ml-int8` and scores exact (1.000 / CER 0.000) on all 4 Malayalam clips. Other languages use Whisper `small` with script or IAST phonetic scoring; low-resource scripts are noisy, so these are directional, not a human listening pass.
- **Malayalam style probe** (same text, CONV/HAPPY/ANGER/SAD refs): all 4 transcribe exactly (Vegam) and stay in the same female speaker cluster (own-ref cosine 0.802–0.910; cross-style cosines are high because Rasa's female refs are one speaker profile). Prosody retention is mixed: ref→output Spearman F0 median 0.20, F0 SD 0.74, RMS SD −0.80; output durations 2.05–2.32 s. Needs a larger style set, classifier/listener panel, and fine-tuning.
- **Gaps:** dialect/regional accent ungraded (Rasa lacks district labels); base model, not a fine-tune; IndicF5 mirror weight license unverified; no native-listening panel.
- **Practical fixes found:** Windows needs soundfile `torchaudio.load` shim without shared FFmpeg; `faster-whisper` needs numpy input on this `av` build; Whisper small is unreliable for Malayalam; Malayalam chillu transliteration must be normalized for phonetic scoring.

## 7. Next steps

1. **DONE** — Pilot grade table and report: `pilot/PILOT_REPORT.md`, `pilot/out/grade_report.json`; smoke + 11-language + Malayalam style results.
2. **DONE** — Slice manifest + bounded scripts + working trainer/export + Colab smoke notebook + CPU self-checks: `train/README.md`, `train/slice_manifest.json`, `train/selfcheck_report.json`.
3. **DONE (24 Dec 2026)** — Colab T4 smoke on free T4: 2+2 steps bf16, resume exact, 0 nonfinite, peak VRAM 7.584 GiB, export 447 tensors; evidence `train/colab_smoke_report.json`/`.md`. Finding: fp16 forward NaNs on T4, use bf16.
4. **OPEN (release gate)** — Verify IndicF5 weight license/provenance chain with AI4Bharat before releasing fine-tuned weights; do not release mirror-derived weights. Official base download provenance is resolved (`AI4Bharat/IndicF5` rev `fb652a96...`, SHA-256 `ba7f3671...a1865c`). Rasa/IndicVoices-R terms are accepted on the temporary read-only token account; revoke/rotate that token after Colab work ends. No uploads occurred.
5. **DONE (24 Dec 2026)** — Bounded Malayalam Stage A+B run (150 steps bf16, 721 rows/1.13 h/132 speakers/12 styles) + export + sidecar load + 36-pair held-out clone/style eval: pipeline proves out (0 nonfinite, peak 7.613 GiB, 72/72 probes), but no quality gain over base (CER flat, speaker cos -0.004, some prosody deviations worse). Evidence: `train/malayalam_stage_ab_report.json`/`.md`, `train/stage_ab_evidence/`.
6. **DONE (25 Dec 2026)** — Expanded Malayalam Stage A+B run: 3,789 rows / 6.62 h / 296 speakers / 12 styles, 1500 steps bf16, 0 nonfinite, 82.4 min, peak VRAM 7.62 GiB, EMA export 447 tensors SHA `82f30642...a39cbf7`; 224/224 probe syntheses HTTP 200; 112-pair held-out eval v2. Verdict: still no measurable clone/style gain over base; ASR CER worsened overall +0.0109 [0.0005, 0.0253] and clone +0.0187 [0.0008, 0.0445], clone F0-spread deviation +0.2075 st [0.0275, 0.4044], speaker similarity flat, style energy-spread alignment improved −0.0961 dB [−0.1524, −0.0405]. Blind A/B kit built; native-listener ratings pending. Evidence: `train/malayalam_stage_ab_expanded_report.json`/`.md`, `train/stage_ab_expanded_evidence/current_run/`.
7. **NEXT** — Do not release the 1500-step checkpoint as an improvement; keep official base as serving default. Diagnose the CER/F0-spread regression and Stage A/B balance, then try longer multi-epoch training with more Stage A speakers/hours and >2 expressive voices, checkpoint selection on held-out eval, native-listener emotion/speaker A/B, and dialect prompt pool (`dialect_indicvoices`/`dialect_vaani`, evaluation only). Keep Piper CPU track for languages outside IndicF5's 11; keep OmniVoice strictly non-commercial R&D. Release gates remain: CC-BY-4.0 attribution, IndicF5 weight license confirmation with AI4Bharat, revoke/rotate temporary HF token.
