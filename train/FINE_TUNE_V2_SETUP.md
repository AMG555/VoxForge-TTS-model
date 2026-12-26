# Fine-Tune v2 Setup — Attempt to Beat IndicF5 Base Properly (Pre-Registered Plan)

Status (2026-12-26): **pre-registered and implemented locally; NOT yet run on
Colab.** No v2 checkpoint exists, no v2 quality claim exists, and `AI4Bharat/IndicF5`
base remains the serving default. This is the plan + exact commands for the next
bounded free-Colab T4 run. It is not a promise that a win is achievable.

Pinned config: `train/v2_eval_frozen_config.json` (pins SHA-256 of every v2 script,
the training/export/prep scripts, `slice_manifest.json`, this plan, old-112 probe
hashes, base model files, upstream commits and gates). Any edit to a pinned file
invalidates the pre-registration and makes the driver/freeze refuse to run until
the config is regenerated.

## Why v1 failed (so v2 changes these specifically)

| v1 setup | Problem | v2 change |
| --- | --- | --- |
| IndicF5 Stage A+B: `6.6 h`, `3,789` rows, 1500 steps (~1.6 epochs), `ml` only | Tiny vs 1,417 h base pretraining; clone CER/F0-spread regressed; `ml`-only fine-tune | `12–20 h` multi-language, more speakers, speaker-disjoint dev; 1 balanced recipe |
| Stage B: 700 clips, **2 Rasa voices**, 1 language | Style stage overfits two voices; probes also use those voices | Balance Rasa across all 11 IndicF5 languages and both genders; keep Stage B ≤15% of clip views |
| Indic-Mio LoRA: 4.0 h Rasa test, few voices, r=32 on 0.6B LLM only | Overfit narrow voices; run2 (more training) got worse; loses speaker fidelity | Not the primary beat-base route (model is 0.6B vs IndicF5 base); if tried, require distilled/multi-language data and speaker-preserving eval |
| Dev = random rows from same 2,881 rows | Lower dev loss did not transfer to probes | Dev split by **speaker and source clip**, never same voices as train |
| Eval = same 112 probes used for tag/policy selection | Optimistic; wide CIs | Freeze **new** fresh eval set + frozen config hash before training |
| Token loss only | Doesn't measure speaker similarity or style match | Select checkpoints on dev composite: CER, ref/target-real spk cos, top-1, F0/energy deviation |

## 1. Frozen evaluation (built in session 0, before any training)

Implemented in `train/freeze_v2_eval.py`:

- Fresh Malayalam probes from gated Rasa/IndicVoices-R test shards, bounded rows only:
  - **120 style probes** = 10 styles × 2 Rasa voices × 6 target clips
    (reduced from 9 before any v2 training: HAPPY/Male test pool is 13 after
    v1 text exclusions, < 18 needed for 9 pairs; keep all 20 style×voice cells
    balanced with 6 probes / 12 disjoint clips each).
  - **64 clone probes** = 32 held-out speakers (balanced 16F/16M; 2 probes/speaker
    when pair-ready), mined from IndicVoices-R Malayalam train shards `26+`
    (up to 16 shards; old v1 used shards `0–25` and speakers from test shards).
  - Text-disjoint from all old 112 probes, all old v1 train hashes and every v2
    training/dev row; clip-ID-disjoint; clone speakers disjoint from v2 training/dev
    and from all old clone speakers.
- **50 spot-check probes** = 5 prompts × the other 10 IndicF5 languages
  (`as,bn,gu,hi,kn,mr,or,pa,ta,te`). Odia (`or`) is recorded as **ASR-unsupported**
  by Whisper medium: only audio health/speaker checks apply; no CER claim.
- Freeze and SHA-256 everything in `<workdir>/eval_frozen/`:
  `probes.json`, `spotcheck_probes.json`, `exclusions.json`,
  `eval_disjointness_report.json`, `freeze_manifest.json`, `v2_eval_freeze.sha256`,
  `SHA256SUMS`. `freeze_manifest.json` binds `frozen_config.sha256` to the current
  `train/v2_eval_frozen_config.json`.
- `freeze_v2_eval.py` refuses to overwrite a non-empty output dir (no `--force` in
  the driver). `verify_eval_freeze` re-checks every file hash, the canonical freeze
  checksum and the config hash before data build / synth / grade / kit.
- Fresh outputs are never inspected during training; only the locked checkpoint
  selected on dev is synthesized once on the frozen set.

## 2. Bounded v2 data recipe (`train/build_v2_data.py`)

- **Stage A (multi-speaker, multi-language):** IndicVoices-R train shards for
  `ml,hi,ta,te,bn`; bounded at 24 shards/language (raised from 4 before any v2
  training: 4 shards yielded only 2.62 h), target `18 h` (must land within
  `12–20 h`), `≥500` speakers, `≤8` clips/speaker (amended from `≤4` before
any v2 training: 24 shards/language at `≤4` yielded ~7.8 h), duration `0.8–10 s`, `snr≥10`,
  `cer≤0.2` when present. A deterministic ~5% speaker-disjoint dev split moves
  `≥30` speakers out of training; dev speakers need ≥2 distinct-text clips so dev
  clone probes can be built.
- **Stage B (expressive style):** Rasa train shards across all 11 IndicF5 languages,
  both genders, all 10 styles, 8 clips/group, 2 spares, up to 21 shards from each
  end of the train shard list, stopping as soon as all 20 style×gender pools are
  full (raised from 4 before any v2 training: Gujarati SAD/Female is sparse and
  concentrated in middle shards, Hindi rare female cells sit in central shards;
  Rasa gender order differs by language: Assamese starts male, Malayalam starts
  female).
  Stage B gets 44 balanced dev groups (2 held clips each, text-disjoint from train)
  and is hard-capped at `≤15%` of training clip views.
- **Exclusions:** every train/dev row is checked against frozen v2 eval texts, old
  112 probe texts, old v1 train text hashes, frozen+v1 clone speaker IDs (Stage A),
  and frozen clip IDs. Exclusions and dropped rows are audited; any audit failure
  raises.
- **Total budget:** `≤25 h`; delete raw parquet shards as soon as rows are extracted.
- Output `<workdir>/data_v2/`: `wavs/`, `train/{raw,duration.json,metadata.jsonl,stats.json}`,
  `dev/{metadata.jsonl,dev_probes.json,dev_probes.summary.json}`,
  `manifest.json`, `SHA256SUMS`, disjointness report. Dev probes: up to 48 clone +
  48 style probes from dev rows only. `manifest.json` binds the frozen config hash,
  frozen eval SHA-256, and `data_sha256` over all rows/splits.

## 3. Pre-registered training recipe (one recipe, no silent tuning)

Existing `train/indicf5_finetune.py`; no architecture change.

| Item | Pinned value |
| --- | --- |
| Init | official `AI4Bharat/IndicF5` rev `fb652a96e508091045890dae5bb99fe511facbcf` (`config.json` SHA `9d2bc0d9...`, vocab SHA `d3a5ff6a...`, `model.safetensors` SHA `ba7f3671...a1865c`); never the unverified mirror |
| Source | `https://github.com/ai4bharat/IndicF5.git` commit `13f7c4d627cc10111aea8fe9c0039462cacacdc7` (no license file upstream; R&D-only, release blocked) |
| Seed | `20261226` |
| Batch | sample batch `2` × grad-accum `2` (4 clips/step), `max-duration 10`, `min-duration 0.8` |
| Optimizer | `lr 1e-5`, warmup `100`, cosine `min-lr-ratio 0.1`, `max-grad-norm 1.0` |
| Precision / memory | `--amp bf16 --grad-checkpointing --ema` |
| Saves | `--save-every 250`; trainer refreshes `model_last.pt` |
| LR-schedule horizon | `schedule_steps 4000` for **both** pilot and full (exact resume) |
| Pilot | fresh from base, `max_steps 1500`, invocation `max_minutes 150`; stop early on wall clock if needed |
| Full | `--resume` from pilot, `max_steps 4000`, invocation `max_minutes 210` (session 2 can be rerun with `--resume` to reach 4000 if T4 time ran out) |
| Dev checkpoint grid | `[500, 1000, 1500, 2000, 3000, 4000]` plus the final step if stopped early by time budget |
| Export | EMA (`--weights ema`) to `config.json` + `checkpoints/vocab.txt` + `model.safetensors` + `export_manifest.json`; online weights not selected |

Pilot is the **only** recipe in this pre-registration (`lr 1e-5`). A different lr
requires a new config/commit before more GPU spend. Do not tune on fresh eval or
on final-gate outcomes.

## 4. Dev evaluation and stop/selection rules

`train/v2_dev_eval.py` grades dev probes (up to 96) on base + every exported EMA
checkpoint on the grid, using Whisper `medium` (CUDA `int8`) for ASR, Resemblyzer
for speaker cosine, librosa YIN F0 + RMS energy, and paired bootstrap
(`seed 20261226`, `n=5000`). Both dev and frozen synthesis use NFE `32`, seed
`1234` (identical payloads for base and every candidate).

- **Eligible candidate (selection mode):** 0 unusable outputs; ASR-graded count
  equal to base; dev CER strictly lower than base; ref-speaker cosine not lower;
  target-real speaker cosine not lower; clone top-1 not lower; style F0-std
  deviation and energy-std deviation not worse; clipped clips = 0.
- **Ranking among eligible:** `(cer, -ref, -tgt, -top1, f0_dev, energy_dev, model)`.
- **Selection verdict:** `promote_candidate` with the top-ranked eligible checkpoint,
  or `keep_base` (no candidate). No candidate is exported for fresh eval unless
  `promote_candidate`.
- **Pilot stop rule (pre-registered):** pilot signal for a checkpoint =
  `(cer_improved or ref_spk_improved or tgt_spk_improved) and no unusable outputs`.
  Continue to session 2 only if at least one checkpoint has pilot signal; otherwise
  `stop_keep_base` and keep IndicF5 base as serving default.

## 5. T4 session plan and exact Colab commands

Driver: `train/v2_colab_driver.py`. Every session installs
`train/requirements-v2.txt` (never pins torch/torchaudio; keeps Colab's CUDA torch),
verifies all pinned file hashes and runtime imports/CUDA, writes
`reports/session<N>_report.json`, and creates a snapshot zip under
`<workdir>/snapshots/`. No uploads; token is never printed or written to reports.

Prerequisites: same HF account has accepted gated terms for `AI4Bharat/IndicF5`,
`ai4bharat/Rasa`, `ai4bharat/indicvoices_r`; Colab Secret `HF_TOKEN` holds a
rotated read-only token. Never paste a token into a cell or chat.

**Session 0 — CPU or T4, freeze eval (no training):**

```python
# Colab cell (new runtime)
!git clone https://github.com/AMG555/VoxForge-TTS-model.git /content/VoxForge-TTS-model
%cd /content/VoxForge-TTS-model
import os
from google.colab import userdata
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
!python train/v2_colab_driver.py --session 0 --dry-run   # optional plan check, no downloads
!python train/v2_colab_driver.py --session 0
```

Outputs: `/content/voxforge-v2/eval_frozen/` (verified 120+64 probes + 50
spot-check), `reports/session0_report.json`,
`snapshots/voxforge_v2_session0.zip` (~audio + JSON, small). Save the zip off the
runtime (`files.download(...)` or copy to mounted Google Drive).

**Session 1 — T4: data build + pilot + dev grid + pilot decision:**

```python
# Colab cell (T4 runtime; fresh runtime example restores session 0 snapshot)
!git clone https://github.com/AMG555/VoxForge-TTS-model.git /content/VoxForge-TTS-model
%cd /content/VoxForge-TTS-model
import os
from google.colab import userdata
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
# Upload voxforge_v2_session0.zip to /content/voxforge_v2_session0.zip first.
!python train/v2_colab_driver.py --session 1 --restore-from /content/voxforge_v2_session0.zip
# On the same runtime as session 0, omit --restore-from.
```

The driver clones/verifies pinned IndicF5 source into `<workdir>/IndicF5`, downloads
and verifies the official base into `<workdir>/base_model`, downloads the pinned
VoxForge sidecar script (`AMG555/VoxForge` commit `9219cca...`, SHA-256
`4abdf3cd...`) into `<workdir>/sidecar/`, builds data into `<workdir>/data_v2`,
trains pilot steps to 1500 (or the 150-min cap), exports EMA checkpoints, runs dev
synth/grade for `base` + grid checkpoints, and writes
`reports/dev_decision_pilot.json`. If pilot verdict is `stop_keep_base`, stop and
keep base serving default. Snapshot: `snapshots/voxforge_v2_session1.zip`; includes
`run/model_last.pt` (~5 GiB), the EMA export weights for every evaluated pilot grid
checkpoint (so session 2 can still export any selected step after switching
runtimes) and dev outputs — expect roughly **9–11 GiB**. Data is rebuilt
deterministically in session 2 and must match the recorded `data_sha256`. For zips
this large, copying to mounted Google Drive is usually more reliable than the
browser download button.

**Session 2 — T4: full run + dev selection + export:**

```python
!git clone https://github.com/AMG555/VoxForge-TTS-model.git /content/VoxForge-TTS-model
%cd /content/VoxForge-TTS-model
import os
from google.colab import userdata
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
# Upload voxforge_v2_session1.zip to /content/voxforge_v2_session1.zip first.
!python train/v2_colab_driver.py --session 2 --restore-from /content/voxforge_v2_session1.zip
# On the same runtime as session 1, omit --restore-from.
```

Driver requires pilot verdict `continue_to_full_run`, verifies pins/frozen eval,
rebuilds/validates data (must yield the same `data_sha256`), resumes training to
step 4000 (or the 210-min cap; rerun `--session 2` with the new snapshot to finish
if time-budget stopped short), exports EMA checkpoints, runs dev synth/grade for
all grid checkpoints, writes `reports/dev_decision_selection.json`, and exports the
selected candidate only if verdict is `promote_candidate`. If selection keeps base,
stop: do not run session 3. Snapshot: `snapshots/voxforge_v2_session2.zip`; final
snapshot includes `model_last.pt`, reports, frozen eval, dev outputs, manifests and
the selected export (~7 GiB). If the 210-min cap stops the full run short, no
selection happens; the driver exports EMA weights for the completed grid
checkpoints, records `reports/handoff_exports.json`, and the snapshot carries those
exports so a fresh-runtime `--session 2 --restore-from <zip>` resumes from
`model_last.pt` and completes the full pre-registered grid (snapshot ~10–14 GiB).

**Session 3 — T4: frozen fresh + spot-check + gates + blind listener kit:**

```python
!git clone https://github.com/AMG555/VoxForge-TTS-model.git /content/VoxForge-TTS-model
%cd /content/VoxForge-TTS-model
import os
from google.colab import userdata
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
# Upload voxforge_v2_session2.zip to /content/voxforge_v2_session2.zip first.
!python train/v2_colab_driver.py --session 3 --restore-from /content/voxforge_v2_session2.zip
```

Driver requires selection verdict `promote_candidate`, verifies the export hash,
synthesizes base + candidate on frozen fresh probes and spot-check probes, grades
both (paired bootstrap; exit code 2 on gate failure is recorded, not hidden),
builds the blind A/B listener kit **only if both ASR gates pass**, and writes
`reports/final_verdict.json`. Final verdict is still
`asr_gates_passed_pending_native_listener_ratings` or
`asr_gates_failed_keep_base`; `release_ready` is hard-coded `false` until native
ratings and AI4Bharat written clearance exist. Snapshot:
`snapshots/voxforge_v2_session3.zip` includes kit + outputs + reports.

Further driver flags: `--config`, `--train-dir`, `--workdir` (keep default
`/content/voxforge-v2` when restoring snapshots; dev probes and data manifests
store absolute wav paths under it), `--sidecar-script`, `--port`,
`--skip-install`, `--dry-run`, `--no-snapshot`, `--snapshot-out`,
`--max-minutes-pilot`, `--max-minutes-full`. Time-budget overrides are only for
Colab runtime interruption; they do not change the step schedule.

## 6. Pass / fail gates (pre-registered)

On the **fresh** held-out set (120 style + 64 clone Malayalam probes), candidate =
single selected EMA checkpoint:

- **Usable outputs:** 0 unusable candidate outputs.
- **Intelligibility:** all-set CER paired delta `< 0` and 95% CI upper bound `< 0`.
- **Speaker fidelity (clone):** target-real speaker cosine paired delta `≥ 0` and
  95% CI lower bound `≥ -0.005`; clone top-1 correct count not lower than base.
- **Style/prosody:** style CER delta `≤ 0`; style `|F0 std|` delta `≤ 0`; style
  `|energy std|` delta `≤ 0`.
- **Audio/script health:** clipped clips not worse than base; 0 candidate
  non-expected-script clips.
- **Retention (other-10-language spot-check):** 0 unusable outputs; 0 candidate
  non-expected-script clips on ASR-supported languages; pooled supported-language
  CER delta `≤ 0.02`; each supported language's CER delta `≤ 0.03`; Odia recorded
  as ASR-unsupported (audio health only, no CER claim).
- **Listeners (human, pending):** ≥2 native Malayalam listeners on the blind kit;
  no significant naturalness regression vs base; style preference ≥ base (win or
  tie). Blank sheets exist only; no ratings yet.
- **Release:** only if all gates pass **and** `RELEASE_READINESS.md` clears
  (written AI4Bharat IndicF5 weight provenance/derivative clearance; CC-BY-4.0
  dataset attribution; no audio/weights in git).

## 7. Implemented pieces and local self-checks (CPU)

| Piece | Self-test |
| --- | --- |
| `train/v2_common.py` | hashing/text/audio/exclusion/freeze verification helpers (exercised by all below) |
| `train/freeze_v2_eval.py` | `--self-test` builds a synthetic freeze, audits exclusions, verifies manifest/config binding, overwrite refusal |
| `train/build_v2_data.py` | `--self-test` verifies exclusions, speaker-disjoint split, Stage B cap, dev probes, F5 prep, audit, manifest |
| `train/v2_dev_eval.py` | `--self-test` verifies dev probe builder + selection/pilot rules |
| `train/v2_grade_common.py` | grading/bootstrap helpers (exercised by `v2_dev_eval`/`v2_eval` self-tests; Odia unsupported) |
| `train/v2_eval.py` | `--self-test` verifies fresh/retention gates, probe resolution, mock-sidecar synth, blind kit |
| `train/v2_colab_driver.py` | `--self-test` verifies pin checks, config checks, checkpoint grid, train command flags, synth completeness, snapshot roundtrip/traversal refusal, handoff/export snapshot inclusion, training gates, kit script path; `--dry-run` prints plan without side effects |
| `train/requirements-v2.txt` | evaluation/sidecar deps layered on `requirements-train.txt`; no torch/torchaudio pins |

Refresh the pre-registration after any pinned-file edit: update
`frozen_files_sha256` in `train/v2_eval_frozen_config.json`, commit code/config
only (no WAVs/weights), push, then start session 0. Existing frozen eval dirs
created under an older config must not be reused; rebuild from scratch.

Local CPU checks prove plumbing and freeze/gate logic only. They do not prove
quality, and no v2 data/checkpoint/result exists yet.

Current blockers: no live Colab runtime; free T4 time budget; fresh eval speakers/
texts/clips must be verified disjoint at runtime; HF token rotation; IndicF5
derivative weight release still needs written AI4Bharat clearance; native Malayalam
listeners for the blind kit. Label candidate as **"VoxForge IndicF5 Malayalam v2
fine-tune"** (built on IndicF5/Indic-Mio), never "trained from scratch by me" or
"own base model".
