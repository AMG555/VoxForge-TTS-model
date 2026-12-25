# Shoot-Out: SPRINGLab/Indic-Mio vs AI4Bharat/IndicF5 Base (48 Malayalam Probes)

- **GPU:** Tesla T4 | **Peak VRAM:** 2.377 / 2.703 GiB
- **Indic-Mio RTF (mean / median):** 1.2746 / 1.2784 | **Probes ok:** 48/48
- **Indic-Mio rev:** `25feace00ca76c71c40b1e8d921fd3c2943c545e` | **Codec:** `Aratako/MioCodec-25Hz-24kHz@3a737f0de2c6324cb2fe40c1fbd1056c7add423d` (`24000 Hz`)

## Aggregate Metrics (IndicF5 Base → Indic-Mio)

| Split | n | ASR CER ↓ | Char-Sim ↑ | Spk Cos gen↔ref ↑ | F0 SD dev (st) ↓ | F0 Mean dev (st) ↓ | Energy SD dev (dB) ↓ | Clipped |
| --- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **All** | 48 | `0.0897 → 0.1458` | `0.9442 → 0.9192` | `0.8826 → 0.8773` | `0.6465 → 0.3625` | `1.1904 → 0.354` | `0.5783 → 0.5481` | 0 |
| **Style** | 48 | `0.0897 → 0.1458` | `0.9442 → 0.9192` | `0.8826 → 0.8773` | `0.6465 → 0.3625` | `1.1904 → 0.354` | `0.5783 → 0.5481` | 0 |

## Paired Deltas (Indic-Mio − IndicF5 Base, 95% Bootstrap CI, 5,000 resamples)

| Metric | All Δ [95% CI] | Clone Δ [95% CI] | Style Δ [95% CI] |
| --- | :---: | :---: | :---: |
| `asr_cer` | `+0.0562 [+0.0067, +0.1312]` | — | `+0.0562 [+0.0075, +0.1295]` |
| `asr_char_sim` | `-0.0250 [-0.0581, -0.0034]` | — | `-0.0250 [-0.0583, -0.0032]` |
| `speaker_cos_gen_ref` | `-0.0053 [-0.0193, +0.0080]` | — | `-0.0053 [-0.0191, +0.0077]` |
| `style_abs_f0_std_st` | `-0.2840 [-0.4258, -0.1485]` | — | `-0.2840 [-0.4200, -0.1421]` |
| `style_abs_f0_mean_st` | `-0.8365 [-1.1087, -0.5494]` | — | `-0.8365 [-1.1106, -0.5644]` |
| `style_abs_energy_std_db` | `-0.0302 [-0.2090, +0.2131]` | — | `-0.0302 [-0.2102, +0.1985]` |
| `style_rate_rel_err` | `-0.0753 [-0.1447, -0.0148]` | — | `-0.0753 [-0.1415, -0.0175]` |
