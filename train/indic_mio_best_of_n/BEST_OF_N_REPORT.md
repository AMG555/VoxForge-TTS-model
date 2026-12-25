# Indic-Mio Best-of-N Candidate Rerank Report

- Candidate pool: 2 (`t04_tagged, t08_baseline`)
- Deployable policy: `balanced = speaker_cos_gen_ref - 0.5*asr_cer - 0.02*clipped - 0.05*non_ml_script`
- Selection uses only target text (ASR CER), reference audio (speaker cosine), and audio health (clipping/script); target real audio is never used.
- Mean candidate-pool generation time per probe: `13.369` s (single-candidate RTF is reported in each arm's report)

## Selected Balanced Policy vs Pool (All 112 Probes)

| Model | n | CER ↓ | Char-Sim ↑ | Spk Cos ↑ | F0 SD dev ↓ | F0 Mean dev ↓ | Energy SD dev ↓ | Clipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IndicF5 base | 112 | `0.0861` | `0.9419` | `0.8709` | `0.6712` | `1.0474` | `0.6772` | 0 |
| Indic-Mio `t04_tagged` single | 112 | `0.0923` | `0.9403` | `0.8521` | `0.4585` | `0.2493` | `0.5178` | 1 |
| Indic-Mio `t08_baseline` single | 112 | `0.1018` | `0.9348` | `0.8497` | `0.4264` | `0.2708` | `0.5529` | 1 |
| Indic-Mio Best-of-2 `balanced` (deployed) | 112 | `0.0818` | `0.9462` | `0.857` | `0.4713` | `0.2643` | `0.5259` | 1 |
| Indic-Mio Best-of-2 `min_cer` | 112 | `0.0777` | `0.9497` | `0.8507` | `0.4494` | `0.2661` | `0.5508` | 1 |
| Indic-Mio Best-of-2 `max_spk` | 112 | `0.093` | `0.9392` | `0.8586` | `0.4609` | `0.2578` | `0.5139` | 1 |
| Oracle min-CER per probe (upper bound) | 112 | `0.0777` | `0.9497` | `0.8504` | `0.4685` | `0.2685` | `0.5357` | 1 |
| Oracle max-SpK per probe (upper bound) | 112 | `0.093` | `0.9392` | `0.8586` | `0.4609` | `0.2578` | `0.5139` | 1 |

## Clone (n=32)

| Model | n | CER ↓ | Char-Sim ↑ | Spk Cos ↑ | F0 SD dev ↓ | F0 Mean dev ↓ | Energy SD dev ↓ | Clipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IndicF5 base | 32 | `0.1119` | `0.9167` | `0.8358` | `0.7666` | `0.8166` | `0.8541` | 0 |
| Indic-Mio `t04_tagged` single | 32 | `0.0792` | `0.9464` | `0.7885` | `0.6494` | `0.3053` | `0.7122` | 1 |
| Indic-Mio `t08_baseline` single | 32 | `0.0918` | `0.9374` | `0.7862` | `0.6909` | `0.3403` | `0.7584` | 1 |
| Indic-Mio Best-of-2 `balanced` | 32 | `0.0752` | `0.9483` | `0.795` | `0.6984` | `0.3172` | `0.7066` | 1 |
| Oracle min-CER per probe | 32 | `0.0704` | `0.9533` | `0.7876` | `0.6953` | `0.3266` | `0.735` | 1 |
| Oracle max-SpK per probe | 32 | `0.0809` | `0.9442` | `0.7961` | `0.6884` | `0.2925` | `0.6934` | 1 |

## Style (n=80)

| Model | n | CER ↓ | Char-Sim ↑ | Spk Cos ↑ | F0 SD dev ↓ | F0 Mean dev ↓ | Energy SD dev ↓ | Clipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IndicF5 base | 80 | `0.0758` | `0.952` | `0.8849` | `0.6331` | `1.1397` | `0.6065` | 0 |
| Indic-Mio `t04_tagged` single | 80 | `0.0976` | `0.9378` | `0.8776` | `0.3821` | `0.2269` | `0.44` | 0 |
| Indic-Mio `t08_baseline` single | 80 | `0.1057` | `0.9337` | `0.8751` | `0.3206` | `0.243` | `0.4706` | 0 |
| Indic-Mio Best-of-2 `balanced` | 80 | `0.0844` | `0.9454` | `0.8818` | `0.3805` | `0.2431` | `0.4536` | 0 |
| Oracle min-CER per probe | 80 | `0.0806` | `0.9482` | `0.8756` | `0.3777` | `0.2453` | `0.456` | 0 |
| Oracle max-SpK per probe | 80 | `0.0979` | `0.9372` | `0.8837` | `0.3699` | `0.2439` | `0.4421` | 0 |

## Balanced Selection Counts (All 112)

| Candidate | Selected probes |
| --- | ---: |
| `t04_tagged` | 57 |
| `t08_baseline` | 55 |

## Clone Speaker Top-1 (n=32)

| Model | Top-1 correct | Top-1 margin |
| --- | ---: | ---: |
| IndicF5 base | 14/32 | `0.0468` |
| Indic-Mio `t04_tagged` single | 11/32 | `0.0328` |
| Indic-Mio `t08_baseline` single | 14/32 | `0.0312` |
| Indic-Mio Best-of-2 `balanced` | 12/32 | `0.032` |

## Paired Bootstrap (balanced Best-of-N − IndicF5 base)

| Split | Metric | Δ mean | 95% CI low | 95% CI high | n |
| --- | --- | ---: | ---: | ---: | ---: |
| all | asr_cer | `-0.0043` | `-0.0181` | `0.0074` | 112 |
| all | asr_char_sim | `0.0043` | `-0.0046` | `0.0148` | 112 |
| all | speaker_cos_gen_ref | `-0.0139` | `-0.0229` | `-0.0051` | 112 |
| all | speaker_cos_gen_target_real | `-0.0389` | `-0.0484` | `-0.03` | 112 |
| all | style_abs_f0_std_st | `-0.1999` | `-0.3048` | `-0.0899` | 112 |
| all | style_abs_f0_mean_st | `-0.7831` | `-0.9506` | `-0.6282` | 112 |
| all | style_abs_energy_std_db | `-0.1513` | `-0.2429` | `-0.0621` | 112 |
| all | style_rate_rel_err | `-0.0717` | `-0.1305` | `-0.0193` | 112 |
| clone | asr_cer | `-0.0367` | `-0.0763` | `0.0002` | 32 |
| clone | asr_char_sim | `0.0316` | `0.0054` | `0.0616` | 32 |
| clone | speaker_cos_gen_ref | `-0.0407` | `-0.062` | `-0.0209` | 32 |
| clone | speaker_cos_gen_target_real | `-0.0642` | `-0.0828` | `-0.0457` | 32 |
| clone | style_abs_f0_std_st | `-0.0681` | `-0.3063` | `0.18` | 32 |
| clone | style_abs_f0_mean_st | `-0.4994` | `-0.7091` | `-0.2956` | 32 |
| clone | style_abs_energy_std_db | `-0.1475` | `-0.3981` | `0.0969` | 32 |
| clone | style_rate_rel_err | `-0.1488` | `-0.3162` | `-0.0048` | 32 |
| style | asr_cer | `0.0086` | `0.0011` | `0.016` | 80 |
| style | asr_char_sim | `-0.0066` | `-0.0119` | `-0.0011` | 80 |
| style | speaker_cos_gen_ref | `-0.0031` | `-0.0122` | `0.0056` | 80 |
| style | speaker_cos_gen_target_real | `-0.0288` | `-0.0387` | `-0.019` | 80 |
| style | style_abs_f0_std_st | `-0.2526` | `-0.3592` | `-0.1384` | 80 |
| style | style_abs_f0_mean_st | `-0.8966` | `-1.1002` | `-0.7017` | 80 |
| style | style_abs_energy_std_db | `-0.1529` | `-0.2354` | `-0.0736` | 80 |
| style | style_rate_rel_err | `-0.0408` | `-0.0852` | `0.0018` | 80 |

## Paired Bootstrap (balanced Best-of-N − single t0.4 tagged)

| Split | Metric | Δ mean | 95% CI low | 95% CI high | n |
| --- | --- | ---: | ---: | ---: | ---: |
| all | asr_cer | `-0.0105` | `-0.0205` | `-0.0037` | 112 |
| all | asr_char_sim | `0.006` | `0.0022` | `0.0106` | 112 |
| all | speaker_cos_gen_ref | `0.0049` | `0.0029` | `0.007` | 112 |
| all | speaker_cos_gen_target_real | `0.0021` | `0.0002` | `0.004` | 112 |
| all | style_abs_f0_std_st | `0.0129` | `-0.0298` | `0.0556` | 112 |
| all | style_abs_f0_mean_st | `0.015` | `-0.013` | `0.0451` | 112 |
| all | style_abs_energy_std_db | `0.0081` | `-0.022` | `0.0375` | 112 |
| all | style_rate_rel_err | `-0.0129` | `-0.024` | `-0.0035` | 112 |
| clone | asr_cer | `-0.004` | `-0.0131` | `0.0029` | 32 |
| clone | asr_char_sim | `0.0019` | `-0.0038` | `0.0088` | 32 |
| clone | speaker_cos_gen_ref | `0.0065` | `0.0025` | `0.0107` | 32 |
| clone | speaker_cos_gen_target_real | `0.0045` | `0.001` | `0.0085` | 32 |
| clone | style_abs_f0_std_st | `0.0491` | `-0.0509` | `0.1581` | 32 |
| clone | style_abs_f0_mean_st | `0.0119` | `-0.0334` | `0.0772` | 32 |
| clone | style_abs_energy_std_db | `-0.0056` | `-0.0737` | `0.0591` | 32 |
| clone | style_rate_rel_err | `-0.0047` | `-0.0144` | `0.0037` | 32 |
| style | asr_cer | `-0.0131` | `-0.0264` | `-0.0042` | 80 |
| style | asr_char_sim | `0.0076` | `0.003` | `0.0135` | 80 |
| style | speaker_cos_gen_ref | `0.0042` | `0.002` | `0.0066` | 80 |
| style | speaker_cos_gen_target_real | `0.0012` | `-0.001` | `0.0033` | 80 |
| style | style_abs_f0_std_st | `-0.0016` | `-0.049` | `0.042` | 80 |
| style | style_abs_f0_mean_st | `0.0163` | `-0.0164` | `0.0501` | 80 |
| style | style_abs_energy_std_db | `0.0136` | `-0.0193` | `0.0464` | 80 |
| style | style_rate_rel_err | `-0.0162` | `-0.0308` | `-0.0038` | 80 |

## Notes

- Best-of-N improves objective selection metrics by spending N× generation compute; it does not add model capacity.
- Native-listener preference and emotion/style naturalness still require a blind listening pass.
