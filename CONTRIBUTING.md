# Contributing

Thanks for helping improve open-source Indian-language TTS fine-tuning.

## What Makes a Great PR

- **New language recipes & benchmarks**: Reproduce `train/slice_manifest.json` + Stage A/B training on another IndicF5 language (`as`, `bn`, `gu`, `hi`, `kn`, `mr`, `or`, `pa`, `ta`, `te`) and submit honest JSON/Markdown metrics (including flat or negative deltas).
- **Better evaluation**: Language-specific ASR graders (like Vegam for Malayalam), emotion/style classifiers, or blinded native-listener A/B protocols.
- **Colab & GPU optimizations**: Measured VRAM/throughput improvements verified with `nonfinite_losses == 0` and exact resume checks.
- **Docs & reproducibility**: Clear fixes for Windows, Linux, or Colab setup hurdles.

## Rules

1. **No weights, audio, or dataset shards** in git. Keep `.wav`, `.parquet`, `.pt`, and `.safetensors` ignored.
2. **No secrets or tokens**. Never commit Hugging Face tokens or signed URLs.
3. **Honest reporting**. Document hardware, step count, dataset slice size, confidence intervals, and negative findings alongside wins.
4. **Respect license & consent gates**. Cite CC-BY-4.0 datasets and never redistribute unverified model weights or non-consented voices.

## Before Opening a PR

Run the lightweight checks locally:

```bash
python train/colab_smoke.py --dry-run
python -m py_compile train/*.py train/eval_v2/*.py pilot/*.py
```
