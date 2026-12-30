# Fine-Tune v3 Setup — OmniVoice LoRA R&D Track (Pre-Registered Plan)

Status (2026-12-30): **pre-registered and implemented locally; NOT yet run on
Colab.** No v3 checkpoint, no v3 synthesis/grade result, and no v3 quality claim
exists. `AI4Bharat/IndicF5` base remains the VoxForge serving default. v3 is an
R&D-only attempt to turn the stronger OmniVoice zero-shot clone/prosody signal
into one deployable LoRA candidate; it is not a promise that a win is achievable
and its weights are not releasable without license clearance.

Pinned config: `train/v3_eval_frozen_config.json`. It pins SHA-256 of the v3
driver/scripts/recipe/requirements/plan and the pinned v2 files, plus the five
external snapshot manifests, OmniVoice source archive/tree hashes, and frozen
v2 eval probe/config hashes. Any edit to a pinned file invalidates the
pre-registration and makes the driver/evaluator refuse to run until the config
is regenerated and reviewed in a new commit.

## Why v3 exists (and what it does not change)

- v2 IndicF5 pilot stopped at pilot: `continue_to_full_run` signal but 0/3 dev
  checkpoints eligible; exact resume was impossible and no v2 checkpoint was
  promoted. Nothing in the v2 files/config/plan is edited by v3.
- On the same frozen 184 Malayalam probes, OmniVoice zero-shot improved clone
  target-real speaker cosine (`0.8841` vs IndicF5 base `0.8666`, delta
  `+0.0175`, CI95 low `+0.0098`), clone top-1 (`51/64` vs `50/64`) and style
  prosody deviations, but failed the fresh gate on CER delta (`+0.0022`),
  clipping (3 clips) and script failures. That comparison used Whisper
  `medium`, which emitted wrong scripts for most Malayalam clips and cannot
  represent Odia; v3 therefore routes and validates ASR before trusting any
  CER/script claim.
- v3 hypothesis: LoRA fine-tuning OmniVoice on the pinned multi-language v2
  train data improves CER/script behavior enough to pass the pre-registered
  gates while retaining the clone/prosody advantage.
- Release rule unchanged: only a single candidate that passes fresh gates +
  other-language retention + at least 2 native Malayalam listeners on the
  blind kit + written license clearance could be promoted. `release_ready`
  stays `false` in v3; v3 weights are R&D-only.

## Pinned external sources and snapshots

| Component | Pin | License / use |
| --- | --- | --- |
| OmniVoice source | `k2-fsa/OmniVoice` commit `e3c7218c3b4ed7271d712a47f88085bda802bada` archive SHA `e164fed7...ff21`, stripped tree SHA `cfb1ede9...2ba6` | Apache-2.0 code; extracted/verified by driver, installed `--no-deps --no-build-isolation` after `hatchling` |
| OmniVoice weights | `k2-fsa/OmniVoice@3fc979d1cd72492cd679c5ac2611e0d7ac047ba1` (13 files, `3,267,465,820` B) | Model card CC-BY-NC (Emilia-derived) → R&D-only; release blocked |
| Higgs audio tokenizer | `bosonai/higgs-audio-v2-tokenizer@815a03f1b57dcb5ae918db415f22cd0c8a6f0f54` (7 files, `805,812,131` B) | Boson Audio Higgs Audio 2 Community License (bundled `audio_tokenizer/LICENSE`); extra release constraint |
| Malayalam ASR | `smcproject/vegam-whisper-medium-ml-int8@9f9d8e6b7e8e00302c5b579798f6348af335cbb8` (5 files) | MIT; CTranslate2 int8 route for `ml` |
| Odia ASR | `aksabar/whisper-medium-odia-c1@7aa45815bc6ec3d85ad633999bcfe9552a29d866` (9 files) | MIT; attribution required (SPRING Lab IIT Madras / SPRING-INX Odia CC BY 4.0, AI4Bharat IndicWhisper Odia/Kathbath, Mozilla Common Voice 27.0); Transformers pipeline route for `or` |
| Other-language ASR | `Systran/faster-whisper-medium@08e178d48790749d25932bbc082711ddcfdfbc4f` (6 files) | MIT; CTranslate2 route for the other 9 languages |

Every snapshot file is downloaded only if missing and verified by exact byte
size + SHA-256. Never upload weights/audio; driver never uploads.

Probe-language map for OmniVoice: `or` → `ory`; all 11 v2 languages are in the
OmniVoice language set (`ml,hi,ta,te,bn,kn,mr,gu,pa,as,ory`).

## 1. Frozen evaluation (built/reused in session 0 before training)

v3 does **not** build new probes: it consumes the pinned v2 frozen eval dir and
binds it fail-closed to both configs.

- Expected probe hashes: `probes.json` SHA `3f2302e3...` (184 Malayalam: 120
  style + 64 clone), `spotcheck_probes.json` SHA `f7b012fe...` (50 other-language
  probes across 10 languages); regenerated fresh at `/content/voxforge-v2/eval_frozen`
  (kept there so embedded absolute audio paths resolve) and copied to
  `/content/voxforge-v3/eval_frozen`; probe hashes match pins, freeze SHA
  `f2c2cafc...` (a fresh `exclusions.json` timestamp changes only `freeze_sha256`);
  v2 config SHA `233f5c77...`.
- `verify_frozen_eval_binding` calls pinned `verify_eval_freeze`, requires
  manifest `audit.ok`, manifest config SHA == v3 `freeze.v2_config_sha256`,
  freeze SHA == `freeze.freeze_sha256`, and manifest probe hashes == v3 pins.
- If `<workdir>/eval_frozen/` is missing, session 0 runs pinned
  `freeze_v2_eval.py` with the pinned v2 freeze seed (`20261226`), config and
  slice inputs (bounded gated rows only; refuses overwrite). Fresh outputs never
  influence training or selection; only the dev-selected adapter is synthesized
  once on frozen fresh probes and once on spotcheck probes.

## 2. Data (reuses pinned v2 build output, no silent changes)

- `train/build_v2_data.py` with the exact v2 data recipe keys from
  `train/v2_eval_frozen_config.json` (seed `20261226`, ≤25 h, Stage A
  `ml,hi,ta,te,bn` 12–20 h, ≥500 speakers; Stage B all 11 languages ≤15%;
  exclusions/audit fail loudly). Expected pinned output:
  `train_rows=8015`, `dev_rows=466`, `train_hours=13.9509`,
  `dev_hours=0.7887` (Stage A `12.6943 h` / `1322` speakers, Stage B share
  `0.15`), regenerated `data_sha256=475ad08b...a802` at
  `/content/voxforge-v3/data_v2`. (Pilot `data_sha256=476ca7bd...5ee0` embedded
  the old eval manifest timestamp and output path in `stats.json`/metadata, so a
  fresh rebuild re-pins the same content with the new run-specific hash.)
- `train/build_v3_manifest.py` verifies v2 manifest `audit.ok` + data SHA,
  hashes every WAV, checks expected counts/hours (±0.01) and no id overlap,
  maps `or→ory`, and writes `train.jsonl`, `dev.jsonl`, `data_config.json` and
  `manifest.json`. `data_config.json` points at `<data_v3>/tokens/{train,dev}/data.lst`.
- Tokenization uses pinned OmniVoice `extract_audio_tokens.py` with the local
  verified Higgs tokenizer snapshot (no remote-code/sidecar), output under
  `<data_v3>/tokens/{train,dev}`. The driver pins `--loader_workers 2`: upstream's
  default 24 spawns 24 torch DataLoader workers and froze/OOMs the 13 GB Colab
  runtime at `0/8015` (GPU work remains `--nj_per_gpu 3`). Missing/incomplete
  token listings fail loudly.

## 3. Pre-registered LoRA training recipe

Pinned recipe: `train/omnivoice_v3/train_config_lora.json` (SHA
`1d4be066...9eefd`, 45 keys validated against master `TrainingConfig` fields).
The driver writes an effective copy overriding only `init_from_checkpoint` and
`llm_name_or_path` to the local verified OmniVoice snapshot and
`resume_from_checkpoint` to the latest complete checkpoint (or `null`).

| Item | Pinned value |
| --- | --- |
| Base / init | `k2-fsa/OmniVoice@3fc979d1cd72492cd679c5ac2611e0d7ac047ba1` local snapshot, revision pinned |
| Seed | `20261228` (v2 data/freeze seed stays `20261226`) |
| LoRA | `use_lora=true`, `r=16`, `alpha=32`, dropout `0.05`, bias `none`, target modules `q,k,v,o,gate,up,down` projections, modules to save `audio_embeddings,audio_heads` |
| Optimizer | `lr 1e-4`, `weight_decay 0.01`, `max_grad_norm 1.0`, cosine schedule, warmup ratio `0.01` (`warmup_steps 0`) |
| Batch / precision | `max_batch_size 16`, `batch_tokens 2048`, `gradient_accumulation_steps 4`, `num_workers 2`, `mixed_precision fp16`, `allow_tf32 false`, `use_deepspeed false`, `attn_implementation sdpa` |
| Steps / saves | `steps 1500`, `save_steps 250`, `eval_steps 250`, `logging_steps 10`, `keep_last_n_checkpoints 0` (keep full grid) |
| Time cap | `training.max_minutes=210` per T4 invocation; driver kills the trainer process group on wall-clock cap, rescues ONLY complete checkpoints, quarantines incomplete `checkpoint-*` dirs, rewrites its own `run_summary.json`; session 2 resumes from latest complete checkpoint if step < 1500 |
| Dev checkpoint grid | `[250, 500, 750, 1000, 1250, 1500]`; adapter export+verification per complete grid step |

The OmniVoice trainer has no time-budget or resume-summary feature and writes
`train_config.json` inside `save_checkpoint` after `accelerator.save_state` +
PEFT `save_pretrained` + tokenizer. Checkpoint completeness therefore requires:
`adapter_config.json`, `adapter_model.safetensors`, `model.safetensors`,
`optimizer.bin`, `scheduler.bin`, `random_states_0.pkl`, `train_config.json`,
`tokenizer.json`, `tokenizer_config.json` (JSON files must parse; sizes >0).

## 4. Routed ASR validation + grading (fail closed)

`train/v3_asr.py` routes `ml→vegam_ct2`, `or→aksabar_hf`, other 9→`systran_ct2`.
Before any clip in a language gets a CER/script claim, `validate_asr_languages`
transcribes real reference/target audio for that language (up to
`max_probes_per_language=4`, at least `min_clips=4` clips) and marks it trusted
ONLY if there are zero transcription errors, expected-script rate ≥
`0.8` and mean CER ≤ `0.35`. Untrusted languages are explicitly reported and get
audio-health/speaker/prosody-only grades; no CER is faked. Config keys under
`gates.asr_validation`: `min_script_ok_rate=0.8`, `max_mean_cer=0.35`,
`min_clips=4`, `max_probes_per_language=4`, optional `note`.

`train/v3_eval.py grade` requires `--v3-config` and `--frozen-config`, verifies
pins + frozen binding + fresh/spot probe SHA, reruns ASR validation every
invocation, writes the validation report (`--validation-out`), uses a resumable
per-probe hash-keyed cache (`--grade-cache-dir`, schema `v3_resume_v1`) and exits
`0` on gate pass / `2` on gate failure. Fresh gates additionally require
`asr_probe_languages_trusted`, `asr_all_candidate_probes_graded` and
`asr_all_base_usable_graded`. Retention/spot gates intersect configured
supported languages with trusted languages and add per-language graded-count
checks.

Gate thresholds (same v2 non-inferiority values, compared against OmniVoice
zero-shot `omnivoice_zs` base):

- Fresh: CER mean delta ≤ `0.0`, CER CI95 high ≤ `0.0`, clone target-real speaker
  cosine delta ≥ `0.0` (CI95 low ≥ `-0.005`), clone top-1 delta ≥ `0.0`, style
  CER delta ≤ `0.0`, style F0-std/energy-std delta ≤ `0.0`, clipped delta ≤ `0`,
  non-expected script ≤ `0`, unusable outputs ≤ `0`.
- Spot/retention: pooled supported CER delta ≤ `0.02`, per-language supported CER
  delta ≤ `0.03`, non-expected script ≤ `0`, unusable outputs ≤ `0`.
- Blind kit is built only if fresh AND spot gates both pass, using pinned v2
  `v2_eval.cmd_kit` + `eval_indic_mio/make_ab_sheet.py` with salt
  `voxforge-v3-omnivoice-lora-20261228`, title
  `VoxForge OmniVoice LoRA v3 blind A/B listening kit (R&D-only)`, arms
  `omnivoice_zs` / `omnivoice_lora`. Kit stays local; no ratings exist.

## 5. Dev selection and final verdict

Dev synthesis tags are `omnivoice_zs` (base) and `ckpt_step_<step>` (LoRA
adapter, `--lora-adapter` loaded in-process with merge). Dev grading uses routed
validated ASR and the pinned v2 pure `select_candidate(..., mode="selection")`
rule: eligible candidates need 0 unusable outputs, ASR-graded count equal to
base, dev CER strictly lower, ref-speaker and target-real cosine not lower,
clone top-1 not lower, style F0-std/energy-std deviations not worse, 0 clipped;
rank `(cer, -ref, -tgt, -top1, f0_dev, energy_dev, model)`; `promote_candidate`
or `keep_base`. If not promoted, frozen fresh/spot synthesis is skipped and the
final verdict is `keep_base_rnd_only`.

Final verdict always has `release_ready=false`,
`native_listener_ratings=null`, license blockers included, and one of:
`keep_base_rnd_only`, `candidate_failed_frozen_gates_rnd_only`,
`candidate_passed_asr_gates_pending_native_listeners_and_licenses`.

## 6. Exact Colab sessions (free T4; bounded; no uploads)

Copy/sync the repo `train/` files to `/content/train` without weights/audio
(runtime already has the pinned models under `/content/voxforge-v3/models/`).
Use a **read-only** Colab Secret `HF_TOKEN` (never paste tokens in chat/code; the
previous exposed token must be revoked/rotated). Driver never prints tokens.

Local CPU checks (no network/GPU/training):

```bash
python train/v3_eval.py --self-test
python train/v3_asr.py --self-test
python train/v3_omnivoice_synth.py --self-test
python train/build_v3_manifest.py --self-test
python train/v3_colab_driver.py --self-test
python train/v3_colab_driver.py --session 0 --dry-run --skip-install
python train/v3_colab_driver.py --session 1 --dry-run --skip-install
python train/v3_colab_driver.py --session 2 --dry-run --skip-install
```

Session 0 (CPU-safe runtime setup, pinned source/snapshots, frozen eval binding;
no CUDA requirement):

```bash
python /content/train/v3_colab_driver.py --session 0 --workdir /content/voxforge-v3
```

Session 1 (T4 GPU: verify pinned v2 data → v3 manifest → tokenize → LoRA train
to step 1500 or wall-clock cap; if cap reached returns `needs_resume`):

```bash
python /content/train/v3_colab_driver.py --session 1 --workdir /content/voxforge-v3
```

Session 2 (T4 GPU: resume if needed, dev grid synth/grade/selection, then frozen
fresh+spot synth/grade, blind kit only if both gates pass, final verdict):

```bash
python /content/train/v3_colab_driver.py --session 2 --workdir /content/voxforge-v3
```

Optional resume from a downloaded local snapshot zip (never upload weights):

```bash
python /content/train/v3_colab_driver.py --session 2 \
  --workdir /content/voxforge-v3 --restore-from /content/voxforge_v3_session1.zip
```

Driver writes per-session reports under `<workdir>/reports/`, logs under
`<workdir>/logs/`, snapshots under `<workdir>/snapshots/` and keeps all weights
and audio local. Session 0/1/2 dry-runs perform no writes/downloads.

## 7. Local checks and status

- All v3 modules include CPU-only `--self-test` hooks; v3 tests/checks are not
  modifications to pinned v2 scripts/config/tests.
- Current local state: implementation + pre-registration complete; local
  self-tests/dry-runs green; **no v3 Colab session has been run**, so no v3
  checkpoint/ASR validation/gate/kit/native-listener result exists.
- Known runtime caveats: Colab reconnect was previously unavailable; do not
  retry in a loop. HF/Google auth are user actions.

## 8. Blockers and release rules

- Exposed HF token must be revoked/rotated by the user; never reuse it.
- OmniVoice weights are CC-BY-NC (Emilia-derived); bundled Higgs audio tokenizer
  carries Boson Audio Higgs Audio 2 Community License terms. No OmniVoice-derived
  weight release without permission/clean replacement weights.
- IndicF5 serving default remains; its own weight release still needs written
  AI4Bharat confirmation of provenance/derivative redistribution rights.
- Datasets `ai4bharat/Rasa`, `ai4bharat/indicvoices_r` are CC-BY-4.0 with
  attribution obligations; no audio redistribution. Odia ASR MIT attribution
  listed above.
- No native Malayalam listener ratings exist; blind kit ratings require ≥2
  native listeners (not the author) and locked sheets before revealing keys.
- Whisper medium remains unsuitable for Malayalam/Odia CER; only routed,
  validated trusted languages may carry CER/script claims.
- No dialect/district labels; no release claim beyond graded languages.
