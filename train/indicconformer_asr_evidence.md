# IndicConformer ASR coverage evidence — standalone CPU validation (1 Jan 2027)

*Machine-readable summary: `train/indicconformer_asr_evidence.json`. Related: `train/indicconformer_asr.py`, `train/indicconformer_validate_asr.py`, `train/requirements-asr-indicconformer.txt`, `train/asr_runtime_evidence_cpu.md`. Run on a free Colab T4 runtime with CPU-only inference, repo clone at `43448c7`; no weights or audio committed or uploaded.*

## Scope

Standalone R&D evidence only. This verifies that the non-pinned IndicConformer CTC int8 backend can validate real reference/target audio for **all 11 VoxForge languages** under the pinned v3 ASR validation thresholds. It is **not** a pinned v3 `validate-asr` gate pass, does **not** alter the v3 routed Whisper backend or verdict (`keep_base_rnd_only`, `candidate_selected=false`, `release_ready=false`), and does **not** claim TTS quality, native-listener approval, or release clearance.

## Runtime and snapshot

- Runtime: free Colab T4 attached; inference executed on **CPU** (`sherpa-onnx`, no CUDA/cuBLAS). Python `3.13.18`, `sherpa_onnx 2.0.4`, `numpy 2.4.6`, `scipy 1.16.3`, `soundfile 0.14.0`, `torch 2.14.1+cu130`. CPU quota: 2 cores (`num_threads=4` requested; sherpa-onnx clamped to 2 with a warning only).
- Engine: `sherpa_onnx.OfflineRecognizer.from_nemo_ctc`, greedy search.
- Snapshot: `parismitaglobalsolutions/indicconformer-sherpa-onnx@9721eb71eea141fae0982cfcdb9dd2e3d4953c4a` — **12/12 files verified** (byte size + SHA-256): `tokens.txt` and `<lang>/model.int8.onnx` for all 11 languages.
- Dependency pin: `sherpa-onnx==2.0.4` (`train/requirements-asr-indicconformer.txt`).
- Synthetic self-test: `python train/indicconformer_asr.py --self-test` — CPU-only, synthetic, no-network, passes.

## Real-audio validation

Command (Colab, after rebuilding the frozen eval at `/content/voxforge-v2/eval_frozen`):

```bash
python train/indicconformer_validate_asr.py \
  --repo-dir /content/VoxForge-TTS-model \
  --eval-dir /content/voxforge-v2/eval_frozen \
  --model-root /content/voxforge-asr/indicconformer \
  --out /content/voxforge-asr/indicconformer_validation_all11.json \
  --num-threads 4 \
  --combined-probes-out /content/voxforge-asr/combined_probes.json
```

Pinned thresholds (`gates.asr_validation`): `min_clips=4`, `max_probes_per_language=4`, `min_script_ok_rate=0.8`, `max_mean_cer=0.35`. Combined probes: 184 Malayalam fresh probes + 50 other-language spotcheck probes = 234 probes; 4 probes (8 clips) per language graded. Validation elapsed **60.4 s** (process wall **71.0 s**), `n_errors=0` for every language.

**Trusted (11/11): `as`, `bn`, `gu`, `hi`, `kn`, `ml`, `mr`, `or`, `pa`, `ta`, `te`.** **Untrusted: none.**

| Lang | Engine | Clips | Errors | Script ok | Mean CER | Max CER | Trusted |
|---|---|---:|---:|---:|---:|---:|---|
| `as` | `indicconformer_ctc_int8` | 8 | 0 | 1.0 | 0.0844 | 0.2353 | **yes** |
| `bn` | `indicconformer_ctc_int8` | 8 | 0 | 1.0 | 0.0153 | 0.0500 | **yes** |
| `gu` | `indicconformer_ctc_int8` | 8 | 0 | 1.0 | 0.0503 | 0.1667 | **yes** |
| `hi` | `indicconformer_ctc_int8` | 8 | 0 | 1.0 | 0.0282 | 0.1228 | **yes** |
| `kn` | `indicconformer_ctc_int8` | 8 | 0 | 1.0 | 0.0516 | 0.1622 | **yes** |
| `ml` | `indicconformer_ctc_int8` | 8 | 0 | 1.0 | 0.0453 | 0.0938 | **yes** |
| `mr` | `indicconformer_ctc_int8` | 8 | 0 | 1.0 | 0.0155 | 0.0500 | **yes** |
| `or` | `indicconformer_ctc_int8` | 8 | 0 | 1.0 | 0.0000 | 0.0000 | **yes** |
| `pa` | `indicconformer_ctc_int8` | 8 | 0 | 1.0 | 0.0156 | 0.0408 | **yes** |
| `ta` | `indicconformer_ctc_int8` | 8 | 0 | 1.0 | 0.0809 | 0.1250 | **yes** |
| `te` | `indicconformer_ctc_int8` | 8 | 0 | 1.0 | 0.0702 | 0.1333 | **yes** |

For comparison, the pinned routed Whisper stack on real audio (`train/asr_runtime_evidence_cpu.md`) had 0 loader errors after the cuBLAS fix but validated only 4/11 languages (`hi`, `ml`, `or`, `ta`), taking 10,724.8 s on CPU. That result is unchanged; IndicConformer is a separate standalone backend proposal, not a v3 edit.

## Binding and limits

- v3 config pins: verified **27 pinned files** unchanged at commit `43448c7`.
- Frozen eval binding checks: `audit_ok=true`, `v2_config_sha_matches_pin=true`, `manifest_config_bound=true`, `probes_sha_matches_pin=true`, `spotcheck_probes_sha_matches_pin=true`, `freeze_sha_matches_pin=false` (actual `599d68d556d39c0b...` vs pinned `f2c2cafc3a14f890...`; timestamp-bound `exclusions.json`/`freeze_manifest.json` difference only). Pinned `probes.json` SHA `3f2302e3...` and `spotcheck_probes.json` SHA `f7b012fe...` match; combined probes SHA `6d3a865a...`.
- Pinned `validate-asr` intentionally remains fail-closed on a fresh freeze. Never weaken or re-pin gates post hoc; use this report as standalone R&D evidence only.
- v3 verdict stays unchanged (`keep_base_rnd_only`; no candidate promoted); v4 pre-registration still requires a clean-license base/tokenizer path and reviewed pinning, not just ASR coverage.
- License metadata: official AI4Bharat per-language IndicConformer CTC repos (`ai4bharat/indicconformer_stt_<lang>_hybrid_ctc_rnnt_large`) are gated-auto and card-licensed MIT; the public int8 conversion snapshot is card-licensed Apache-2.0 at the pinned revision; `sherpa-onnx` is Apache-2.0. Retain attribution; no ASR/TTS weights are committed or uploaded; no release clearance implied.
