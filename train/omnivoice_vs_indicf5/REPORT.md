# VoxForge v2 IndicF5 Pilot + OmniVoice vs IndicF5 Base Same-Probe Comparison

> **Status: R&D only. No candidate promoted to serving default.** Frozen eval:
> `freeze_sha256=fe6d0e7a0a9c55423fab85d1124770096b7e0147b4d4aac172cb8d52605f28d6`
> (`eval_frozen/`, 184 fresh Malayalam probes + 50 spot-check probes across 10 languages).
> Config SHA-256: `233f5c7772f2cb5729d50b771ad17fb2cdfaf8f8107b1c12112c1eeb8304bbf9`.
> No weights/audio committed or uploaded.

## 1. Decision

- **Keep `AI4Bharat/IndicF5` zero-shot base as the serving default.**
- **v2 IndicF5 fine-tune pilot: stop at pilot.** Pre-registered pilot rule returned
  `continue_to_full_run` (`pilot_signal_any=true`, driven by tiny speaker-cosine gains),
  but **0/3 checkpoints passed eligibility**. Full run is not resumable exactly because
  `model_last.pt` and full EMA export weights were lost with the expired Colab runtime;
  do not fabricate a session-2 resume. No v2 checkpoint is promoted.
- **OmniVoice zero-shot is the stronger R&D candidate for voice cloning and prosody**
  on the same 184 fresh Malayalam probes: clone target-real speaker cosine `+0.0175`
  (CI95 low `+0.0098`), top-1 `51/64` vs `50/64`, style prosody deviations lower.
  It still **fails the v2 fresh gate** on CER delta (`+0.0022`), 3 clipped clips, and
  ASR script mismatch; **no native-listener ratings exist yet**.
- **OmniVoice weights are CC-BY-NC** (Emilia-derived) → R&D-only; release remains
  blocked without permission or clean weights. IndicF5-derived weights also remain
  blocked pending written AI4Bharat clearance.
- **Best next bet if we own the model path:** pre-register a v3 OmniVoice fine-tune
  (R&D-only) on the proven clone/prosody advantage, while resolving weight licensing
  before any release claim. For the releasable-on-paper baseline, keep IndicF5 base.

## 2. v2 IndicF5 pilot (dev, 92 probes; 88 ASR-graded, 4 `or` unsupported)

Training: `8015` train rows (`13.9509 h`, 11 languages, Stage A `12.6943 h` / 1322 speakers,
Stage B share `0.15`), 1500/1500 steps, loss `0.6854`, zero non-finite steps,
`data_sha256=476ca7bda3b4896f...`. Grading used the pre-registered backend:
Whisper `medium` int8 CUDA, Resemblyzer CUDA, same probes for all models.

| Model | CER | ref-spk cos | target-real cos | clone top-1 | style CER | F0-std dev | energy-std dev | Script mismatch | Eligible |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| base | 0.6999 | 0.8660 | 0.8297 | 45/48 | 0.7205 | 0.7357 | 0.6084 | 45 | reference |
| ckpt_step_500 | 0.6946 | 0.8671 | 0.8313 | 45/48 | 0.7085 | 0.6543 | 0.6302 | 43 | NO (`energy_dev_worse`) |
| ckpt_step_1000 | 0.7286 | 0.8685 | 0.8323 | 45/48 | 0.7206 | 0.6418 | 0.6100 | 43 | NO (`cer_not_lower`, `energy_dev_worse`) |
| ckpt_step_1500 | 0.7749 | 0.8684 | 0.8322 | 45/48 | 0.7894 | 0.6064 | 0.6148 | 46 | NO (`cer_not_lower`, `energy_dev_worse`) |

Pilot verdict (`v2_pilot_decision.json`): `verdict=continue_to_full_run`,
`pilot_signal_any=true`, `selected_model=null`. Signal is threshold-level only;
every checkpoint failed pre-registered eligibility.

## 3. OmniVoice zero-shot vs IndicF5 base (same frozen probes, fresh T4)

Pinned: IndicF5 `AI4Bharat/IndicF5@fb652a96e508`; OmniVoice `k2-fsa/OmniVoice@3fc979d1cd72`;
decode `steps=32 seed=1234`, ASR `medium` int8, bootstrap seed `20261226`, n=5000.
All outputs usable (184/184 fresh, 50/50 spot-check).

### Fresh Malayalam (184 probes = 120 style + 64 clone)

| Metric | IndicF5 base | OmniVoice zero-shot | Delta / gate |
| --- | ---: | ---: | --- |
| CER mean | 1.0602 | 1.0624 | +0.0022 (CI95 high 0.0456) — FAIL |
| char sim | 0.0007 | 0.0038 | — |
| clone target-real spk cos | 0.8666 | 0.8841 | +0.0175 (CI95 low 0.0098) — PASS |
| overall ref spk cos | 0.8822 | 0.9113 | +0.0291 |
| overall target-real spk cos | 0.8749 | 0.8998 | +0.0249 |
| clone top-1 | 50/64 | 51/64 | +1 — PASS |
| clone CER | 1.0036 | 1.0423 | worse |
| style CER | 1.0903 | 1.0731 | -0.0172 — PASS |
| style abs F0-std dev | 0.6511 | 0.5697 | -0.0814 — PASS |
| style abs energy-std dev | 0.5642 | 0.5579 | -0.0063 — PASS |
| clipped clips | 0 | 3 | FAIL (single-sample peaks ~1.0) |
| non-expected-script clips | 182/184 | 178/184 | FAIL (both; ASR script issue) |

Fresh gate verdict: `FAIL` — `intelligibility_all_cer`, `clipped_not_worse`,
`no_script_failures`. Speaker-clone gate checks passed.

### Spot-check (50 probes, 10 non-Malayalam languages; 45 ASR-graded, 5 `or` audio-only)

| Metric | IndicF5 base | OmniVoice zero-shot |
| --- | ---: | ---: |
| pooled CER (supported) | 0.6614 | 0.6996 |
| ref spk cos | 0.8441 | 0.9024 |
| target-real spk cos | 0.8165 | 0.8718 |
| non-expected-script clips | 22 | 23 |
| clipped | 0 | 0 |

Per-language CER (base → OmniVoice): `as` 1.031→1.064, `bn` 0.958→1.044,
`gu` 1.005→1.012, `hi` 0.120→0.121, `kn` 0.405→0.661, `mr` 0.245→0.234,
`pa` 1.000→1.013, `ta` 0.183→0.208, `te` 1.005→0.939; `or` ungraded (Odia unsupported
by Whisper medium; mapped `or→ory` for OmniVoice input). Spot-check gate verdict:
`FAIL` (`as`, `bn`, `kn` CER worse; pooled CER +0.0382 > 0.02; script failures).

## 4. ASR grading caveat (must not overclaim)

Whisper `medium` transcribes much Malayalam audio into Devanagari/Latin/other scripts
even when the audio is intelligible; on fresh Malayalam `182/184` base and `178/184`
OmniVoice clips were non-expected-script, and CER is floored near 1.0 for both arms.
Audio health checks passed (24 kHz, non-silent, valid WAV; 0 unusable). Do not report
these CER values as naturalness or intelligibility rankings. Native Malayalam-listener
ratings are still missing; the local blind A/B kit (184 items, `salt=voxforge-omnivoice-vs-indicf5-20261227`,
`arm_a=indicf5_base`, `arm_b=omnivoice_zs`, local only, not committed) is ready for
listeners when GPU/artifacts are re-secured. Same ASR limitation applies to v2 dev
grading (45/92 non-expected-script clips).

## 5. Evidence files

- `summary.json` — machine summary (`rnd_only=true`).
- `v2_pilot_decision.json` — pre-registered pilot decision.
- `v2_pilot_metric_summary.json` — per-model summary metrics (dev grade excerpt).
- Local only (not committed): `eval_frozen/`, fresh/spot output WAVs and full grade
  reports under the rescue mirror, rebuilt `listener_kit_omnivoice_vs_indicf5/`.
- Runner: `train/compare_omnivoice.py`, `train/omnivoice_synth.py`; grading/gates:
  `train/v2_eval.py`. Repro commands are recorded in `train/compare_omnivoice.py`.
