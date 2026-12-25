# Shoot-Out: SPRINGLab/Indic-Mio vs AI4Bharat/IndicF5 Base (48 Malayalam Probes)

- **GPU:** Tesla T4 | **Peak VRAM:** 2.377 / 2.709 GiB
- **Indic-Mio RTF (mean / median):** 1.294 / 1.2869 | **Probes ok:** 48/48
- **Indic-Mio rev:** `25feace00ca76c71c40b1e8d921fd3c2943c545e` | **Codec:** `Aratako/MioCodec-25Hz-24kHz@3a737f0de2c6324cb2fe40c1fbd1056c7add423d` (`24000 Hz`)

## Aggregate Metrics (IndicF5 Base → Indic-Mio)

| Split | n | ASR CER ↓ | Char-Sim ↑ | Spk Cos gen↔ref ↑ | F0 SD dev (st) ↓ | F0 Mean dev (st) ↓ | Energy SD dev (dB) ↓ | Clipped |
| --- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **All** | 48 | `0.0897 → 0.1273` | `0.9442 → 0.9276` | `0.8826 → 0.8654` | `0.6465 → 0.4369` | `1.1904 → 0.2792` | `0.5783 → 0.4342` | 0 |
| **Style** | 48 | `0.0897 → 0.1273` | `0.9442 → 0.9276` | `0.8826 → 0.8654` | `0.6465 → 0.4369` | `1.1904 → 0.2792` | `0.5783 → 0.4342` | 0 |

## Paired Deltas (Indic-Mio − IndicF5 Base, 95% Bootstrap CI, 5,000 resamples)

| Metric | All Δ [95% CI] | Clone Δ [95% CI] | Style Δ [95% CI] |
| --- | :---: | :---: | :---: |
| `asr_cer` | `+0.0376 [-0.0096, +0.1087]` | — | `+0.0376 [-0.0095, +0.1101]` |
| `asr_char_sim` | `-0.0166 [-0.0504, +0.0062]` | — | `-0.0166 [-0.0508, +0.0065]` |
| `speaker_cos_gen_ref` | `-0.0171 [-0.0323, -0.0023]` | — | `-0.0171 [-0.0321, -0.0023]` |
| `style_abs_f0_std_st` | `-0.2096 [-0.3573, -0.0685]` | — | `-0.2096 [-0.3529, -0.0625]` |
| `style_abs_f0_mean_st` | `-0.9113 [-1.1731, -0.6506]` | — | `-0.9113 [-1.1742, -0.6569]` |
| `style_abs_energy_std_db` | `-0.1442 [-0.2883, +0.0073]` | — | `-0.1442 [-0.2869, +0.0017]` |
| `style_rate_rel_err` | `-0.0193 [-0.0768, +0.0353]` | — | `-0.0193 [-0.0753, +0.0344]` |
