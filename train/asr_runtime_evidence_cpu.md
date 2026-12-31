# VoxForge ASR cuBLAS runtime prerequisite — CPU real-audio validation evidence (31 Dec 2026)

*Machine-readable summary: `train/asr_runtime_evidence_cpu.json`. Related: `train/asr_cublas_runtime.py`, `train/requirements-asr-cu12.txt`, `train/v3_rnd_report.md` / `.json`. Run on a free Colab CPU-only runtime (no GPU), repo clone at `6383521`; no weights or audio committed or uploaded.*

## Scope

Standalone R&D evidence only. This run verifies that the pinned CTranslate2 / faster-whisper / cuBLAS 12 stack imports and resolves `libcublas.so.12` + `libcublasLt.so.12` when launched with `LD_LIBRARY_PATH` set at child-process start, and runs the pinned `v3_asr` routed backend + pinned validation thresholds on real frozen-eval audio.

It is **not** a pinned `validate-asr` gate pass and does **not** change the v3 verdict (`keep_base_rnd_only`, `release_ready=false`, `candidate_selected=false`). A fresh frozen eval built at the pinned path `/content/voxforge-v2/eval_frozen` reproduces the pinned `probes.json` and `spotcheck_probes.json` hashes and config binding, but its `freeze_sha256` differs because `exclusions.json` / `freeze_manifest.json` embed regeneration timestamps; the pinned `validate-asr` binding intentionally refuses it. Pins and gates were not edited or weakened.

## Runtime check

Command: `python train/asr_cublas_runtime.py check` with `PYTHONPATH=/content/voxforge-asr/pydeps`.

| Item | Result |
|---|---|
| Runtime | Colab CPU-only, Python `3.13.18`, `torch 2.14.1+cpu`, `cuda_device_count=0` |
| Versions | `ctranslate2 4.9.5`, `faster-whisper 1.2.1`, `nvidia-cublas-cu12 12.9.3.13` |
| Libraries | `libcublas.so.12` (105,140,976 B), `libcublasLt.so.12` (749,169,616 B) under `.../nvidia/cublas/lib` |
| Probe with `LD_LIBRARY_PATH` | `ok=true`; both libs loaded; `ctranslate2` version matches |
| Probe without `LD_LIBRARY_PATH` | `ok=false` — `OSError: libcublas.so.12: cannot open shared object file: No such file or directory` (`loader_fix_needed=true`) |

## Real-audio validation

Launched via `train/asr_cublas_runtime.py run -- ... standalone_validate_asr.py` on CPU (`--asr-device cpu --asr-compute-type int8`, beam 5), using pinned `v3_asr.RoutedASRBackend` and pinned `v3_eval.run_asr_validation` + `gates.asr_validation` thresholds (`min_clips=4`, `max_probes_per_language=4`, `min_script_ok_rate=0.8`, `max_mean_cer=0.35`). Combined probes: 184 Malayalam fresh probes + 50 other-language spotcheck probes across 11 languages = 234 probes; 4 probes (8 clips) per language graded. Elapsed: **10,724.8 s (~2 h 59 min)**, `n_errors=0` for all 11 languages (the `libcublas.so.12` error no longer occurs).

**Trusted (4/11): `hi`, `ml`, `or`, `ta`.** **Untrusted (7/11): `as`, `bn`, `gu`, `kn`, `mr`, `pa`, `te`.**

| Lang | Engine | Clips | Errors | Script ok | Mean CER | Max CER | Trusted | Reason |
|---|---|---:|---:|---:|---:|---:|---|---|
| `as` | `systran_ct2` | 8 | 0 | 0.0 | 1.1177 | 1.5606 | no | `script_ok_rate(0.0<0.8); mean_cer(1.1177>0.35)` |
| `bn` | `systran_ct2` | 8 | 0 | 0.125 | 1.4222 | 4.4286 | no | `script_ok_rate(0.125<0.8); mean_cer(1.4222>0.35)` |
| `gu` | `systran_ct2` | 8 | 0 | 0.0 | 1.0 | 1.0 | no | `script_ok_rate(0.0<0.8); mean_cer(1.0>0.35)` |
| `hi` | `systran_ct2` | 8 | 0 | 1.0 | 0.1575 | 0.3158 | **yes** | `ok` |
| `kn` | `systran_ct2` | 8 | 0 | 1.0 | 0.5729 | 1.381 | no | `mean_cer(0.5729>0.35)` |
| `ml` | `vegam_ct2` | 8 | 0 | 1.0 | 0.0613 | 0.1458 | **yes** | `ok` |
| `mr` | `systran_ct2` | 8 | 0 | 0.75 | 0.4419 | 1.0 | no | `script_ok_rate(0.75<0.8); mean_cer(0.4419>0.35)` |
| `or` | `aksabar_hf` | 8 | 0 | 1.0 | 0.0478 | 0.1702 | **yes** | `ok` |
| `pa` | `systran_ct2` | 8 | 0 | 0.0 | 1.0041 | 1.0185 | no | `script_ok_rate(0.0<0.8); mean_cer(1.0041>0.35)` |
| `ta` | `systran_ct2` | 8 | 0 | 1.0 | 0.1931 | 0.449 | **yes** | `ok` |
| `te` | `systran_ct2` | 8 | 0 | 0.125 | 0.9908 | 1.0678 | no | `script_ok_rate(0.125<0.8); mean_cer(0.9908>0.35)` |

Untrusted failures are ASR model quality/script-coverage issues, not loader errors: e.g. `gu`/`pa` were transcribed in Devanagari instead of Gujarati/Gurmukhi, `as`/`bn`/`te` produced mixed or wrong scripts, `kn` had correct script but high CER, and `mr` had one empty transcript plus mixed script.

## Binding and limits

- Config file pins: verified 27 pinned files unchanged at commit `6383521`.
- Frozen eval binding checks: `audit_ok=true`, `v2_config_sha_matches_pin=true`, `manifest_config_bound=true`, `probes_sha_matches_pin=true`, `spotcheck_probes_sha_matches_pin=true`, `freeze_sha_matches_pin=false` (actual `10c088ba...b451` vs pinned `f2c2cafc...0c25c`; timestamp-only difference).
- CPU-only run proves loader resolution and CPU CTranslate2 inference; **CUDA kernel execution with `--asr-device cuda` on a T4 is still unproven**.
- v3 result stays unchanged (`keep_base_rnd_only`; no candidate promoted). v4 pre-registration remains gated on a clean-license base/tokenizer decision and on ASR validation coverage across all required probe languages (only 4/11 trusted here, even though the cuBLAS blocker is fixed).
