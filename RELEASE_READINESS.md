# VoxForge Release Readiness — Malayalam Expressive TTS R&D

Status as of 2027-01-01: **NOT ready for a model/weights release.** Ready for a
code + benchmark R&D release only. v3 OmniVoice LoRA R&D completed 30 Dec 2026
with verdict `keep_base_rnd_only` (0/6 checkpoints eligible, no candidate
promoted; only Odia ASR-validated on the pinned CUDA 13 runtime because
CTranslate2 failed with missing `libcublas.so.12`). Standalone CPU IndicConformer
validation (1 Jan 2027) later cleared ASR coverage for all 11 probe languages on
real frozen probes, but it is non-pinned R&D evidence only: no candidate is
promoted, no pinned gate is claimed passed, and release remains blocked. No v3
checkpoint is released; base `IndicF5` stays the serving default. This checklist
lists exactly what must be true before any VoxForge or Hugging Face release of
weights or a named model.

## Recommendation for VoxForge

**Do not register these fine-tuned adapters or the rerank pipeline as a VoxForge model.**
Keep `IndicF5` base as the serving default. The LoRA adapters do not beat base on any
single-model metric; the base-in-pool rerank wins are small, cost 1.5–3× base latency,
and depend on third-party models (`IndicF5`, `Indic-Mio`) plus same-probe policy tuning.
Nothing here is currently wired into the VoxForge app; this repo holds the R&D record.
If a fine-tune is later needed in VoxForge, it must first win on fresh held-out probes
and native-listener ratings as a single deployable model.

## Current honest position

| Item | State | Release impact |
| --- | --- | --- |
| Single fine-tuned model | No win. LoRA run1 all CER `0.0904` vs base `0.0861`; run2 `0.0959`. | Nothing to release as "my fine-tuned model". |
| Best technical result | Base-in-pool Pareto-guarded rerank: CER `0.0804` vs base `0.0861`, ref-spk `0.8743` vs `0.8709`, 16/112 style swaps, clone guard. Target-real spk `-0.0023` n.s., top-1 tied `14/32`. | System result, uses third-party base weights + your LoRA candidates. Not a new model. |
| Fine-tune-only gain | None. | Do not claim fine-tuning beat base. |
| Validation split | Policy/thresholds chosen on the same 112 probes. | Exploratory until fresh held-out confirmation. |
| Fine-tune v2 | Pre-registered pilot ran on fresh T4: 1500 steps, validation `8015` rows (`13.95 h`, 11 languages). Pilot verdict `continue_to_full_run` but **0/3 checkpoints eligible** (best ckpt500 dev CER `0.6946` vs base `0.6999`, failed energy-dev gate). Full run not resumed (`model_last.pt` lost); no v2 checkpoint promoted. See `train/omnivoice_vs_indicf5/REPORT.md`. | No v2 claim; base stays serving default. |
| OmniVoice zero-shot check | Same frozen probes (184 Malayalam + 50 spot): clone target-real spk cos `0.8841` vs IndicF5 base `0.8666` (CI95 low `+0.0098`), clone top-1 `51/64` vs `50/64`, style prosody deviations lower; but fresh gate FAIL (CER delta `+0.0022`, 3 clipped, script failures), spot-check CER worse on `as/bn/kn`. R&D-only. | Strong R&D clone/prosody candidate; weights CC-BY-NC (`k2-fsa/OmniVoice@3fc979d1cd72`) block release. |
| Fine-tune v3 OmniVoice LoRA | Completed 30 Dec 2026 on free T4 (commit `ce53a82`); verdict `keep_base_rnd_only`, `release_ready=false`. 1500/1500 steps, 6 complete checkpoints/adapters, dev synthesis 92×7 tags 0 failed; dev selection `keep_base` (0/6 eligible, `selected_model=null`). Pinned ASR validation trusted only Odia (`or`); other 10 languages failed closed on missing CTranslate2 `libcublas.so.12`. Full result: `train/v3_rnd_report.md` / `.json`. | R&D-only; no candidate promoted; base stays serving default; OmniVoice CC-BY-NC + Higgs tokenizer license block release. |
| ASR validation coverage | Pinned v3 routed Whisper: 4/11 languages trusted (`hi`, `ml`, `or`, `ta`). Standalone non-pinned IndicConformer CTC int8 (1 Jan 2027): **11/11 trusted** on 4 probes / 8 clips per language, 0 errors, script ok `1.0`, mean CER `0.0000`–`0.0844`, 12/12 snapshot files verified; `train/indicconformer_asr_evidence.md` / `.json`. | R&D-only coverage evidence; non-pinned backend, not a v3 gate pass or candidate promotion. v4 still gated on clean-license base/tokenizer + reviewed pins. |
| Native listeners | Zero ratings; 2 blank blind kits + 1 swap kit. | Blocks naturalness/emotion claims. |
| Language coverage | Malayalam only for LoRA/rerank; IndicF5 base 11 languages; Piper CPU non-clone for rest. | Release must state coverage precisely. |
| Weight licenses | IndicF5 MIT per card, but provenance gate not cleared in writing. Stage A+B checkpoint marked R&D ONLY. OmniVoice code Apache-2.0 but weights CC-BY-NC (Emilia) → R&D-only, release blocked; bundled Higgs audio tokenizer under Boson Audio Higgs Audio 2 Community License (extra release constraint). Indic-Mio Apache-2.0, MioCodec MIT. Datasets Rasa/IndicVoices-R/IndicVoices/Vaani CC-BY-4.0 (gated). Routed ASR: Vegam/Systran MIT; Aksabar Odia MIT with attribution (SPRING Lab IIT Madras / SPRING-INX Odia CC BY 4.0, AI4Bharat IndicWhisper Odia/Kathbath, Mozilla Common Voice 27.0). | Blocks any weight redistribution until cleared. |
| Repo | MIT scripts/docs only; WAVs/weights gitignored; reports + selector committed. | Code release is already license-clean. |

## Release tracks

### Track 0 — Ship now (code + benchmark, no weights) — ~1 day

Safe public VoxForge release under existing MIT repo license:

1. Tag a GitHub release (`v0.1.0-rd`) with release note: R&D benchmark, **not a model**.
2. Include links to:
   - `README.md`, `train/indic_mio_lora/REPORT.md`,
     `train/indic_mio_lora/best_of_5_pareto_guarded/BEST_OF_N_REPORT.md`
   - `THIRD_PARTY_LICENSES.md`, `CITATION.cff`
   - `eval_indic_mio/best_of_n_select.py`, listening kits + analyzer
3. State in release note: no WAVs, no weights, no gated data; third-party attribution only.
4. Verify no secrets in git history; keep HF token rotated; no notebook token cells.
5. Add release note line: "Native-listener ratings pending; not production serving."

### Track 1 — Model card + weights gate (blocks anything with weights)

1. **Email AI4Bharat** (or confirm from official docs in writing) that:
   - IndicF5 weights are MIT and fine-tuned/derived checkpoints may be released;
   - required attribution/citation text for derivatives;
   - whether export or redistribution of merged weights is permitted.
   Store the reply privately; quote decision in `THIRD_PARTY_LICENSES.md` without
   pasting personal info. **Do not release any IndicF5-derived weights before this.**
2. Confirm dataset obligations: Rasa, IndicVoices-R, IndicVoices, Vaani are
   CC-BY-4.0; include attribution, dataset cards links, and no redistribution of audio.
3. Confirm Indic-Mio base (`SPRINGLab/Indic-Mio`, Apache-2.0) and MioCodec MIT:
   include upstream NOTICE and license text with any LoRA adapter release.
4. Decide what is actually released:
   - **Rerank recipe only** (recommended): scripts + config, user downloads upstream
     IndicF5 and Indic-Mio themselves. No derived weights redistributed.
   - **LoRA adapter only** (Apache-2.0 derivative of Indic-Mio): label honestly as
     "Malayalam Rasa LoRA adapter, does not beat base"; not a serving default.
   - **Fine-tuned IndicF5 checkpoint**: blocked until #1 clears and one beats base
     on fresh held-out probes + listener ratings. Current Stage A+B checkpoint is
     R&D ONLY and does not beat base.
5. Create `MODEL_CARD.md` (or HF model card) with: exact base revision + SHA-256,
   training data + exclusions, languages, style tags, metrics + CIs with file paths,
   limitations (same-probe tuning, no listener ratings, Malayalam only, 4 GB local
   GPU/Colab T4 provenance), ethical cloning policy, full license + attribution.
6. Verify artifact hygiene before upload:
   - safetensors only (no pickle), SHA-256 manifest, exact config/tokenizer/vocab files;
   - no WAVs, parquet, logs, caches, `.env`, tokens;
   - private HF repo first, gated if supported, real account only.

### Track 2 — Fresh held-out confirmation (needed for any quality claim)

Current 112 probes already used for policy choice. For the v2 fine-tune attempt
this track is pre-registered in `train/v2_eval_frozen_config.json` and implemented
(`train/freeze_v2_eval.py`, `train/v2_eval.py`, `train/v2_colab_driver.py`), not
yet executed. For the earlier rerank/LoRA route, build a new untouched set:

1. Freeze and hash:
   - the selector command/policy (`pareto`, `guard-clone-base`);
   - the candidate arms and checkpoints (adapter SHA-256s, base rev);
   - the report template + bootstrap seed.
   Write `eval_frozen_config.json` before grading new probes.
2. Build fresh probes from cached gated shards (bounded rows only, no full downloads):
   - disjoint source clip IDs, disjoint normalized transcripts, disjoint speaker IDs
     vs training and vs old 112 probes;
   - split Malayalam clone + style probes; keep prompt/ref/target-real clips separate;
   - include a small multi-language spot-check (IndicF5 11 languages, where usable ASR
     exists; record uncovered scheduled languages explicitly).
3. Grade new probes with `grade_shootout.py` on a fresh Colab T4 runtime; snapshot
   outputs immediately; save `shootout_results.json` + eval bundle.
4. Run the frozen selector unchanged; report paired bootstrap CIs vs base on:
   CER, ref-spk cosine, target-real spk cosine, clone top-1, F0/energy/rate deviations.
   Success bar (proposed, pre-register before running): CER and ref-spk CIs both
   exclude zero in favour of the system, and target-real spk CI does not include a
   material drop (e.g. lower bound ≥ -0.005). If not met, keep base serving default.
5. Freeze a report under `train/indic_mio_lora/heldout_fresh/` with probe counts,
   exclusions, hashes, and failures (no cherry-picking).

### Track 3 — Native-listener blind evaluation (blocks naturalness/emotion claims)

1. Pick a held-out kit (or rebuild fresh-probe kit on Colab; download `t04`/`t08`
   WAVs this time so kit coverage is 100%).
2. Recruit ≥2 native Malayalam listeners (not the author); each uses own blank
   `ab_rating_sheet.csv`; do not reveal answer key until sheets locked.
3. Required scales already in sheet: naturalness, style/emotion match,
   intelligibility, overall preference (`A`/`B`/`tie`); speaker similarity optional
   only if reference clips supplied.
4. Analyze with `eval_indic_mio/analyze_ab_ratings.py`; report per-listener and pooled
   results, inter-listener agreement, win/tie rates, and raw sheets.
5. Go criterion: no significant regression vs base on naturalness, plus clear
   preference win or tie on swapped style probes where the rerank policy swaps.
   If listeners prefer base, do not release rerank as default.

### Track 4 — Package a deployable serving artifact

Even if quality gates pass, current rerank is an offline script, not a service.

1. Pick serving mode:
   - default `IndicF5 base` (fastest, strongest single);
   - optional `{base, t04_tagged}` Pareto-guarded rerank (~`16.26 s` effective/probe
     on T4, no LoRA) or 5-candidate guarded rerank (~`33.08 s`), only where latency
     budget allows.
2. Replace manual grading loop with pinned inference package:
   - lock requirements/versions, deterministic seeds, config schema;
   - scoring service/function using only target text + ref audio + audio health;
   - timeout/fallback to base on grader failure (no silent failures; log errors);
   - batch or async mode; document expected latency and GPU memory.
3. Export bundle: `config.json`, `checkpoints/vocab.txt`, `model.safetensors`,
   `export_manifest.json` with SHA-256s, `NOTICE`/licenses, `MODEL_CARD.md`.
4. Reproduce from a clean checkout: run eval smoke test, selector smoke test,
   sidecar synthesis, and compare hashes.
5. VoxForge app integration (`AMG555/VoxForge` sidecar `scripts/neural_sidecar.py`):
   - add model registry entry + download manifest + checksum verification;
   - display correct model name, attribution, and license in UI;
   - sidecar smoke test: HTTP 200, WAV non-empty, valid sample rate, no clipping;
   - verify AGPL-3.0 app distribution stays compliant with MIT/Apache/upstream terms.

### Track 5 — Optional: real fine-tuning win (only if you want a genuine fine-tuned model)

Current evidence says Qwen3-0.6B LoRA on ~4 h Malayalam Rasa overfits/underperforms.
Before another run, pre-register: bigger/broader Rasa slices across languages, clean
speaker/text splits, lr/steps sweep bounded on dev, and success bar vs base on fresh
probes. Only promote if it beats base single-model on held-out CIs and listeners.
Otherwise release the system recipe, not a claimed fine-tune win.

Pre-registered and implemented locally (NOT yet run): `train/FINE_TUNE_V2_SETUP.md`,
`train/v2_eval_frozen_config.json`, `train/v2_colab_driver.py --session 0..3`.
It freezes fresh held-out probes + config hash before any v2 training, uses bounded
multi-language `12–20 h` Stage A + 11-language Stage B ≤15%, one seed-`20261226`
recipe with dev-composite selection and pilot stop rule, then fresh gates + blind
listener kit. It changes nothing about release status: no v2 checkpoint, no native
ratings, and IndicF5 derivative weight release still needs written AI4Bharat
clearance. Only promote a single checkpoint if fresh gates and listeners pass;
otherwise keep `IndicF5` base as serving default.

v3 completed 30 Dec 2026 (`keep_base_rnd_only`; R&D-only):
`train/FINE_TUNE_V3_SETUP.md`, `train/v3_eval_frozen_config.json`,
`train/v3_rnd_report.md` / `.json`. One pinned OmniVoice LoRA recipe ran on the
pinned v2 data/frozen eval (1500/1500 steps, six checkpoints, dev synthesis
0 failed), but 0/6 checkpoints were eligible on dev selection, so no fresh /
spot-check grade, blind kit, or listener rating was run. ASR validation failed
closed for 10 of 11 languages on the CUDA 13 runtime (CTranslate2
`libcublas.so.12` missing). OmniVoice weights CC-BY-NC and the bundled Higgs
tokenizer community license block any weight release independently of quality.
Serving default remains IndicF5 base. The non-pinned fix helper is
`train/asr_cublas_runtime.py` + `train/requirements-asr-cu12.txt`; CPU-only
real-audio evidence (31 Dec 2026) recorded 0 loader errors but only 4/11
languages ASR-trusted (`train/asr_runtime_evidence_cpu.md`; GPU inference still
unverified). A separate non-pinned IndicConformer CTC int8 helper
(`train/indicconformer_asr.py`, `train/indicconformer_validate_asr.py`,
`sherpa-onnx==2.0.4`, CPU-only) validated all 11 languages on real frozen
probes on 1 Jan 2027 (`train/indicconformer_asr_evidence.md` / `.json`):
0 errors, 12/12 pinned snapshot files verified, pinned probe hashes/config
binding reproduced, fresh `freeze_sha256` timestamp difference recorded. That
is standalone R&D evidence only (no pinned `validate-asr` gate pass, no v3
result change, no candidate promotion). v4 pre-registration remains gated on a
clean-license base/tokenizer path and reviewed pinning/commit of the ASR route;
release decision remains code + benchmark only (see `THIRD_PARTY_LICENSES.md`).

## Go / No-Go checklist

- [ ] HF token rotated; Colab runtime disconnected; no secrets in repo history
- [ ] Track 0 release note published (optional, safe now)
- [ ] AI4Bharat written license/provenance confirmation filed (blocks weights)
- [ ] v4 pre-registration reviewed: clean-license base/tokenizer path + pinned ASR route (standalone IndicConformer 11/11 coverage exists; pinned routed v3 remains 4/11)
- [ ] Model release scope chosen (recipe vs adapter vs checkpoint)
- [ ] Fresh held-out probes scored with frozen policy; CIs pass pre-registered bar
- [ ] ≥2 native-listener ratings analyzed; no naturalness regression
- [ ] Model card + NOTICE + THIRD_PARTY_LICENSES updated with real metrics
- [ ] Artifact bundle checksums verified; safetensors-only; private HF dry run
- [ ] VoxForge sidecar integration + registry entry smoke-tested
- [ ] Public wording says "built on IndicF5/Indic-Mio" with attribution, never
      "trained from scratch by me" or "own base model"

## Blocked on user (cannot be done by code alone)

1. Revoke/rotate the HF token pasted earlier; recreate Colab Secrets.
2. Email/confirm IndicF5 weight provenance and derivative-release terms with AI4Bharat.
3. Recruit native Malayalam listeners and fill blind rating sheets.
4. Decide whether VoxForge release is code/benchmark only or waits for weight clearance.
5. For v3: resolve OmniVoice CC-BY-NC weights + Boson Higgs audio tokenizer community license (permission or clean replacement weights) before any OmniVoice-derived weight release; supply a read-only HF token if gated access is needed.

## Useful existing commands

```bash
# Fine-tune v2 pre-registered pipeline (NOT yet run on Colab; see FINE_TUNE_V2_SETUP.md)
python train/v2_colab_driver.py --self-test
python train/v2_colab_driver.py --session 0 --dry-run --skip-install
python train/v2_colab_driver.py --session 0   # Colab: freeze fresh eval before training

# Fine-tune v3 OmniVoice LoRA pre-registered pipeline (NOT yet run on Colab; see FINE_TUNE_V3_SETUP.md)
python train/v3_eval.py --self-test
python train/v3_asr.py --self-test
python train/v3_omnivoice_synth.py --self-test
python train/build_v3_manifest.py --self-test
python train/v3_colab_driver.py --self-test
python train/asr_cublas_runtime.py --self-test
python train/indicconformer_asr.py --self-test
python train/v3_colab_driver.py --session 0 --dry-run --skip-install
python train/v3_colab_driver.py --session 0   # Colab CPU: pinned source/snapshots + frozen eval

# Rebuild frozen selector output (after fresh held-out grading: swap probe/result paths)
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

# Analyze completed listening sheets (blank sheets error out explicitly)
python eval_indic_mio/analyze_ab_ratings.py \
  --ab-dir train/indic_mio_lora/listening/base_vs_pareto_guarded_swaps \
  --out train/indic_mio_lora/listening/base_vs_pareto_guarded_swaps/ANALYSIS.md \
  --json-out train/indic_mio_lora/listening/base_vs_pareto_guarded_swaps/analysis.json
```
