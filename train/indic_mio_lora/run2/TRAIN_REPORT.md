# Indic-Mio LoRA SFT Run Report

- Status: `ok` | GPU: `Tesla T4`
- Base: `SPRINGLab/Indic-Mio@25feace00ca76c71c40b1e8d921fd3c2943c545e` (bf16, frozen) + LoRA r=32 α=64 dropout=0.05
- Train rows: 2310 raw, 2707 effective (emotion-repeat=2); dev rows: 115
- Token-cap filter: input 2881 rows, dropped 456 rows above 384 prompt+target tokens
- Trainable params: 20,185,088 / 629,080,064
- Optimizer steps: 678 / 678 planned | epochs completed: 2 | bs=4 x accum=2 | lr=0.0002 | amp=bf16
- Best epoch: 2 | best dev loss: 5.445525
- Non-finite losses: 0 | optimizer skipped: 0
- Elapsed: 1753.11 s | s/optimizer-step: 2.5857 | peak VRAM: 9.558 / 10.799 GiB
- Features SHA-256: `4d6e8ac45bae41a1b2e804fed03e93f205d6b893e4391467a47323573ee8eda2`

## Epoch history

| Epoch | Step | Dev loss | Dev ppl | Best | Elapsed s | Peak alloc GiB |
| ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| 1 | 339 | 5.448697 | 232.455 | yes | 864.61 | 9.558 |
| 2 | 678 | 5.445525 | 231.719 | yes | 1752.1 | 9.558 |
