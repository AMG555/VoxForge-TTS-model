# Fine-Tune v2 Setup — Attempt to Beat IndicF5 Base Properly (Pre-Registered Plan)

Goal: produce a single deployable checkpoint that beats `IndicF5` base on fresh,
speaker/text-disjoint Malayalam probes and passes native-listener non-inferiority.
This is a plan for the **next bounded T4 run**, not a claim that a win is guaranteed.

## Why v1 failed (so v2 changes these specifically)

| v1 setup | Problem | v2 change |
| --- | --- | --- |
| IndicF5 Stage A+B: `6.6 h`, `3,789` rows, 1500 steps (~1.6 epochs), `ml` only | Tiny vs 1,417 h base pretraining; clone CER/F0-spread regressed; `ml`-only fine-tune | `15–25 h` multi-language, more speakers, speaker-disjoint dev; 1 balanced recipe |
| Stage B: 700 clips, **2 Rasa voices**, 1 language | Style stage overfits two voices; probes also use those voices | Balance Rasa across all 11 IndicF5 languages and both genders; keep Stage B ≤10–15% of clip views |
| Indic-Mio LoRA: 4.0 h Rasa test, few voices, r=32 on 0.6B LLM only | Overfit narrow voices; run2 (more training) got worse; loses speaker fidelity | Not the primary beat-base route (model is 0.6B vs IndicF5 base); if tried, require distilled/multi-language data and speaker-preserving eval |
| Dev = random rows from same 2,881 rows | Lower dev loss did not transfer to probes | Dev split by **speaker and source clip**, never same voices as train |
| Eval = same 112 probes used for tag/policy selection | Optimistic; wide CIs | Freeze **new** fresh eval set + frozen config hash before training |
| Token loss only | Doesn't measure speaker similarity or style match | Select checkpoints on dev composite: CER, ref/target-real spk cos, top-1, F0/energy deviation |

## 1. Freeze evaluation BEFORE training (done on CPU/Colab, no GPU needed)

Create `train/freeze_v2_eval.py` (new) and `train/v2_eval_frozen_config.json`:

- Build fresh Malayalam probes from gated test shards, bounded slices only:
  - Target: **≥240–320 probes** (old 112 too noisy): ≥64 clone probes from ≥32
    held-out speakers (2 probes/speaker, 8F/8M+) + ≥160–240 style probes across
    ≥8 styles × 2 Rasa voices × more clips/style.
  - Disjoint by **source clip ID, normalized target/ref text, speaker ID** from:
    all old 112 probes, all v2 training rows, and all prior training rows.
  - Keep prompt/ref audio and target-real audio separate; never use target-real at
    selection, only at grading.
- Multilingual retention spot-check: 5–10 short prompts per other IndicF5 language
  (`hi`, `ta`, `te`, `bn`, `kn`, `mr`, `gu`, `pa`, `or`, `as`), same base/fine-tuned
  comparison; record which languages lack usable ASR grading.
- Freeze and SHA-256:
  - probe JSON + audio manifest;
  - base model files + upstream revision;
  - training recipe (data manifest, lr, steps, seed `20261225` or new fixed seed);
  - payoff gates (below).
- Do **not** look at fresh eval outputs during training except the pass/fail gate.

## 2. Fresh training data recipe (bounded slices, no full downloads)

Create `train/build_v2_data.py` (or extend `build_all_data.py`):

- **Stage A (multi-speaker, multi-language):**
  - IndicVoices-R train shards, bounded: target **~12–20 h** across Malayalam +
    3–4 IndicF5 languages (e.g. `ml`, `hi`, `ta`, `te`, `bn`), ≥500 speakers,
    duration `0.8–10 s`, text sanity checks.
  - Exclude every speaker, source-clip ID, and normalized transcript overlapping
    either the old 112 probes or the frozen fresh eval set.
  - Keep speaker-disjoint dev: ~5% rows, ≥30 speakers, same language/style mix.
- **Stage B (expressive style):**
  - Rasa train shards, bounded: **~3–5 h** across all 11 IndicF5 languages,
    2 voices × 10 styles per language, balanced clip count per group.
  - Exclude old-112 and fresh-eval source clips/texts.
  - Cap Stage B at ~10–15% of total clip views to avoid Rasa-voice overfitting.
  - Mix into one shuffled training pool (or Stage A warmup → short Stage B anneal
    ≤15% steps) rather than all-stage-B dominant training.
- **Row budget:** ~18–25 h total, ~12k–18k clips; maintain slice manifest, per-source
  counts/hours, exclusion audit, SHA-256s. Estimated disk ~2–4 GB audio + features
  (still fits free T4 disk; delete raw shards after prep).

## 3. Training recipe (IndicF5 full fine-tune from official base)

Existing `train/indicf5_finetune.py` supports this; no architecture change.

- Init: official `AI4Bharat/IndicF5` `model.safetensors` (never the unverified mirror).
- Measured-safe T4 config: `--amp bf16 --grad-checkpointing --ema`, sample batch 2 ×
  grad-accum 2 (4 clips/step), `--max-duration 10`, peak ~7.6–8 GiB (fits T4).
- Pilot on **dev only** first: `lr 1e-5` (v1 value) vs a second `lr 5e-6` or `2e-5`
  short run only if pilot shows signal; keep total pilot ≤1,500 steps (~1.3–1.8 h
  training). Use `--save-every 250`.
- Full run: ~3,500–4,500 steps (≈1 epoch of 20 h at 4 clips/step) with warmup 100,
  cosine min-lr-ratio 0.1, max-grad-norm 1.0. Split across 2 free T4 sessions if
  needed using `--resume`; copy checkpoint/export off runtime after every save.
- **Checkpoint selection on dev composite** (not training loss alone):
  - primary: dev CER lower than base;
  - guard: ref-spk cos and target-real spk cos not worse than base; clone top-1 not
    worse; F0/energy deviation not worse; clipped clips = 0.
  - Save best-composite EMA checkpoint + export manifest with SHA-256.
- **Stop rules (pre-registered):**
  - Pilot: if dev CER and speaker cosine both fail to improve vs base, stop — do not
    spend a full run on the same recipe.
  - After one recipe revision: still no dev win → stop and keep base serving default.
  - Do not tune on fresh eval; fresh eval is run once on the locked final candidate.

## 4. T4 session plan (free Colab, ~4 h 20 min cap per session)

| Session | Work | Budget |
| --- | --- | --- |
| 0 (local/CPU, ~30–60 min) | Write/freeze eval + data manifests; compute hashes; check exclusion counts | no GPU |
| 1 (~3–3.5 h) | Fetch/prepare v2 slices + precompute features; train 1,000–1,500-step pilot; snapshot pilot ckpt + dev metrics | T4 |
| 2 (~3.5–4 h) | Resume/pilot-selected lr to 3,500–4,500 steps; export EMA; snapshot model/export/report immediately | T4 |
| 3 (~2–4 h, may split) | Synthesize base + candidate on fresh eval (+ spot-check); grade; build blind listener kit; snapshot all WAVs + JSON | T4 |
| 4 (human) | ≥2 native Malayalam listeners fill blank CSV; analyze with `analyze_ab_ratings.py` | no GPU |

If a session nears expiry: zip + download best checkpoint, export, reports, and WAVs
first; runtime reset loses them. Use Colab Secrets only; rotate tokens.

## 5. Pass / fail gates (pre-registered)

On the **fresh** held-out set (not old 112), candidate = single fine-tuned checkpoint:

- **Intelligibility:** all-set CER lower than base with paired-bootstrap 95% CI upper
  bound < 0.
- **Speaker fidelity:** clone target-real speaker cosine and top-1 not worse than
  base (target-real CI lower bound ≥ -0.005 and point estimate ≥ base; top-1 ≥ base).
- **Style/prosody:** style CER not worse; F0/energy deviation not worse; clipped ≤ base.
- **Retention:** other-10-language spot-check no script failures/silent outputs and no
  material ASR regression on languages with usable ASR.
- **Listeners:** ≥2 native Malayalam listeners; no significant naturalness
  regression vs base; style preference ≥ base (win or tie).
- **Release:** only if all gates pass, then run `RELEASE_READINESS.md` (license gate
  from AI4Bharat still required for IndicF5-derived weights).

## 6. What to build next (implementation order)

1. `train/freeze_v2_eval.py` — fresh probe builder + disjointness audit + hashes.
2. `train/build_v2_data.py` — bounded multi-language Stage A/B builder + exclusions.
3. Dev-eval hook in `train/indicf5_finetune.py` or standalone script to grade dev
   checkpoint during/after training (CER + speaker cos + audio health).
4. Colab session driver script/notebook with per-step snapshot + download of ckpts,
   export, reports, WAVs.
5. Pre-register config JSON (`v2_frozen_config.json`) before session 1; commit hash.

Current blockers: no live Colab runtime; free T4 time budget; fresh eval speakers/texts
must be verified disjoint; IndicF5 derivative release still needs AI4Bharat written
clearance. Labelling: "VoxForge IndicF5 Malayalam v2 fine-tune", not "own base model".
