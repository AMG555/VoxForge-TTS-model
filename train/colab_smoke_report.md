# IndicF5 Colab T4 smoke report

- GPU: Tesla T4 (14.6 GiB)
- Base model: Aditya02/IndicF5 sha256 `ba7f3671180fb778...`
- Train clips: 12 (0.0169 h), eval clips: 4
- Phase 1: step 0→2 (max_steps)
- Phase 2 resume: step 2→4 (max_steps)
- Resume verified: True
- Final step: 4, sec/step: 88.7
- AMP: bf16, nonfinite micro-batches: phase1=0 phase2=0
- Peak VRAM allocated: 7.581 GiB (reserved 7.732 GiB)
- Losses phase 1: [0.4393789768218994, 0.4277441203594208]
- Losses phase 2: [1.5280168056488037, 0.7939170002937317]
- Export: /content/voxforge-smoke/export (online weights, 447 tensors)
- Total elapsed: 532.2 s
- Report: /content/voxforge-smoke/smoke_report.json

No uploads were performed. Do not release weights until IndicF5 provenance is cleared.
