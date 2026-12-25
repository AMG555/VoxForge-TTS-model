# Indic-Mio LoRA SFT Run Report

- Status: `ok` | GPU: `Tesla T4`
- Base: `SPRINGLab/Indic-Mio@25feace00ca76c71c40b1e8d921fd3c2943c545e` (bf16, frozen) + LoRA r=32 α=64 dropout=0.05
- Train rows: 1998 raw, 2290 effective (emotion-repeat=2); dev rows: 100
- Token-cap filter: input 2881 rows, dropped 783 rows above 320 prompt+target tokens
- Trainable params: 20,185,088 / 629,080,064
- Optimizer steps: 287 / 287 planned | epochs completed: 1 | bs=4 x accum=2 | lr=0.0002 | amp=bf16
- Best epoch: 1 | best dev loss: 5.464906
- Non-finite losses: 0 | optimizer skipped: 0
- Elapsed: 645.0 s | s/optimizer-step: 2.2474 | peak VRAM: 8.076 / 9.115 GiB
- Features SHA-256: `4d6e8ac45bae41a1b2e804fed03e93f205d6b893e4391467a47323573ee8eda2`

## Epoch history

| Epoch | Step | Dev loss | Dev ppl | Best | Elapsed s | Peak alloc GiB |
| ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| 1 | 287 | 5.464906 | 236.2537 | yes | 643.53 | 8.076 |
