## Summary

Describe the change and which pipeline stage it affects.

## Checklist

- [ ] No model weights, `.wav` audio, dataset shards, or tokens committed
- [ ] `python train/colab_smoke.py --dry-run` passes
- [ ] All modified `.py` files pass `python -m py_compile`
- [ ] Any reported metrics include hardware, step count, dataset size, and honest limits
- [ ] Attribution & license gates respected (`THIRD_PARTY_LICENSES.md`)
