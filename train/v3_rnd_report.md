# VoxForge OmniVoice LoRA v3 R&D report (30 Dec 2026, R&D-only)

*Machine-readable summary: `train/v3_rnd_report.json`. Pre-registered plan and pins: `train/FINE_TUNE_V3_SETUP.md`, `train/v3_eval_frozen_config.json` (kept unchanged as the pre-registration snapshot). Run on free Colab Tesla T4, repo commit `ce53a82`; no weights or audio committed or uploaded.*

## Verdict

**`keep_base_rnd_only` — no candidate promoted; `release_ready=false`; serving default remains `AI4Bharat/IndicF5` base unchanged.**

All three sessions completed on the pinned recipe (`seed=20261228`) and fresh frozen eval/data bindings. Training finished 1500/1500 steps with six complete checkpoints and exported adapters (`250..1500`), and dev synthesis produced 92 probes for base + each checkpoint with 0 failures. On dev selection, **0/6 LoRA checkpoints were eligible**; `selected_model=null`. No frozen fresh/spot synthesis, gates, blind listener kit, or native-listener ratings were run because selection was `keep_base`. ASR validation also failed closed: only Odia (`or`) validated, so `asr_gates_passed=false`.

## Run

| Item | Result |
|---|---|
| Hardware / stack | Tesla T4 15,360 MiB, torch `2.14.1+cu130`, Python `3.13.18` |
| Freeze / data | `freeze_sha256=f2c2cafc...0c25c`; `v2_data_sha256=5268a34b...8027`; 8015 train rows / 466 dev rows |
| Tokenization | train: 33 shards / 8015 rows; dev: 34 shards / 466 rows; `errors_present=false` |
| Training | `status=ok`, `stop_reason=max_steps`, steps 0→1500, **4921.96 s** (~82 min), 0 nonfinite losses, 0 parse errors, 0 quarantined checkpoints |
| Loss log | 150 logged entries; first `4.3956`, last `4.4755` |
| Checkpoints / adapters | `[250, 500, 750, 1000, 1250, 1500]` complete; all exported |
| Dev synthesis | 7 tags (`omnivoice_zs` + 6 checkpoints), 92 probes each, 0 failed |
| Local snapshots (not committed) | session0 `156,334,266` B; session1 `3,885,390,979` B; session2 `3,885,415,651` B |

## Dev selection

Base `omnivoice_zs` dev summary (92 probes; all outputs usable, 0 unusable; only 4 ASR-graded because 10/11 languages failed ASR validation): CER mean `0.0178`, CER median `0.0072`, char similarity `0.9856`, ref speaker cosine `0.9080`, target-real speaker cosine `0.8633`, clone top-1 `44/48` (`0.9167`), style F0 std `0.6973` st, energy std `0.5698` dB, clipped clips `6`, ASR-unsupported probes `88`.

| Checkpoint | Eligible | Selection failure reasons | CER Δ | Ref spk Δ | Target-real spk Δ | Clone top-1 Δ | F0 std Δ | Energy std Δ |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 250 | no | CER not lower (`0.0226>=0.0178`); target-real worse (`0.8621<0.8633`); clipped `7` | +0.0048 | +0.0009 | −0.0012 | 0 | −0.015 | −0.065 |
| 500 | no | CER not lower (`0.0179>=0.0178`); ref worse (`0.9078<0.9080`); F0 dev worse (`0.710>0.697`); clipped `7` | +0.0001 | −0.0002 | +0.0003 | 0 | +0.013 | −0.024 |
| 750 | no | CER not lower (`0.0178>=0.0178`); clone top-1 worse (`43<44`); clipped `5` | 0 | 0 | +0.0007 | −1 | −0.064 | −0.025 |
| 1000 | no | CER not lower (`0.0178>=0.0178`); ref worse (`0.9076<0.9080`); clipped `7` | 0 | −0.0004 | +0.0016 | 0 | −0.059 | −0.001 |
| 1250 | no | CER not lower (`0.0178>=0.0178`); ref worse (`0.9076<0.9080`); target-real worse (`0.8623<0.8633`); clipped `6` | 0 | −0.0004 | −0.0010 | +1 | −0.055 | −0.017 |
| 1500 | no | CER not lower (`0.0178>=0.0178`); ref worse (`0.9078<0.9080`); clipped `5` | 0 | −0.0002 | +0.0004 | 0 | −0.099 | −0.037 |

Deltas are candidate − base. No checkpoint cleared the strict pre-registered dev eligibility rule; base stays the serving default. These dev results are not a fresh-gate or listener claim.

## ASR validation (fail-closed)

Validation ran on 8 real reference/target clips per language. Only Odia validated:

- **Trusted:** `or` via `aksabar_hf` — 8 clips, 0 errors, script ok rate `1.0`, mean CER `0.0448`.
- **Untrusted:** `as, bn, gu, hi, kn, ml, mr, pa, ta, te` — all 8/8 validation clips errored with `RuntimeError: Library libcublas.so.12 is not found or cannot be loaded` under the cu130 runtime (CTranslate2 route: `vegam_ct2` for `ml`, `systran_ct2` for the other 9).
- **Effect:** only 4 Odia style dev clips received ASR CER/script claims; 88/92 probes were ASR-unsupported; `asr_gates_passed=false`. The gates correctly refused to score untrusted languages rather than reporting misleading CER.

## Limits and next prerequisite

- **Fix before any v4 pre-registration:** provide a compatible CUDA 12 cuBLAS runtime (or a CTranslate2 build/runtime that finds `libcublas.so.12`) and verify all 11 languages pass real-audio ASR validation. Do not weaken validation thresholds or edit pinned v3 gates post hoc; pin the runtime fix/dependency in the v4 plan.
- **Licensing still blocks release:** OmniVoice weights CC-BY-NC (Emilia-derived); bundled Higgs tokenizer under Boson Audio Higgs Audio 2 Community License; IndicF5 base provenance/derivative rights still need written AI4Bharat confirmation; datasets are CC-BY-4.0 (attribution). R&D-only, `release_ready=false`.
- **Evidence remaining:** native-listener non-inferiority (>=2 native Malayalam listeners, not the author), dialect/district labels, and a promoted candidate passing fresh + spotcheck gates are all absent. No blind kit was built because no candidate was promoted.
- **No upload / repo payload:** Colab-local reports and snapshots remain in `/content/voxforge-v3/`; only code/config/docs are committed.
