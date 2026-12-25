# Indic-Mio Best-of-N Candidate Rerank Report

- Candidate pool: 5 (`base, lora_r1, lora_r2, t04_tagged, t08_baseline`)
- Deployable policy: `pareto` gate: keep IndicF5 base unless a candidate has strictly lower ASR CER and higher reference-speaker cosine; among dominators pick the best balanced score; `clone` probes always keep base (clone guard).
- Selection uses only target text (ASR CER), reference audio (speaker cosine), and audio health (clipping/script); target real audio is never used.
- Mean candidate-pool generation time per probe: `39.793` s (single-candidate RTF is reported in each arm's report)

## Selected pareto Policy vs Pool (All 112 Probes)

| Model | n | CER ↓ | Char-Sim ↑ | Spk Cos ↑ | F0 SD dev ↓ | F0 Mean dev ↓ | Energy SD dev ↓ | Clipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IndicF5 base | 112 | `0.0861` | `0.9419` | `0.8709` | `0.6712` | `1.0474` | `0.6772` | 0 |
| Indic-Mio `lora_r1` single | 112 | `0.0904` | `0.9429` | `0.8481` | `0.5197` | `0.2858` | `0.4954` | 2 |
| Indic-Mio `lora_r2` single | 112 | `0.0959` | `0.939` | `0.8517` | `0.4848` | `0.2727` | `0.4771` | 1 |
| Indic-Mio `t04_tagged` single | 112 | `0.0923` | `0.9403` | `0.8521` | `0.4585` | `0.2493` | `0.5178` | 1 |
| Indic-Mio `t08_baseline` single | 112 | `0.1018` | `0.9348` | `0.8497` | `0.4264` | `0.2708` | `0.5529` | 1 |
| Indic-Mio Best-of-5 `balanced` | 112 | `0.0831` | `0.9437` | `0.8832` | `0.555` | `0.7129` | `0.6181` | 0 |
| Indic-Mio Best-of-5 `min_cer` | 112 | `0.0759` | `0.9487` | `0.866` | `0.5337` | `0.6031` | `0.5921` | 0 |
| Indic-Mio Best-of-5 `max_spk` | 112 | `0.0952` | `0.9359` | `0.8847` | `0.5479` | `0.6442` | `0.6175` | 0 |
| Indic-Mio Best-of-5 `pareto` (deployed) | 112 | `0.0804` | `0.9453` | `0.8743` | `0.6237` | `0.894` | `0.6643` | 0 |
| Oracle min-CER per probe (upper bound) | 112 | `0.0587` | `0.9621` | `0.8588` | `0.597` | `0.7283` | `0.6319` | 1 |
| Oracle max-SpK per probe (upper bound) | 112 | `0.0931` | `0.9365` | `0.8871` | `0.5619` | `0.5908` | `0.5984` | 1 |

## Clone (n=32)

| Model | n | CER ↓ | Char-Sim ↑ | Spk Cos ↑ | F0 SD dev ↓ | F0 Mean dev ↓ | Energy SD dev ↓ | Clipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IndicF5 base | 32 | `0.1119` | `0.9167` | `0.8358` | `0.7666` | `0.8166` | `0.8541` | 0 |
| Indic-Mio `lora_r1` single | 32 | `0.0898` | `0.9415` | `0.786` | `0.7816` | `0.3022` | `0.6481` | 2 |
| Indic-Mio `lora_r2` single | 32 | `0.0917` | `0.938` | `0.7902` | `0.7694` | `0.325` | `0.5759` | 1 |
| Indic-Mio `t04_tagged` single | 32 | `0.0792` | `0.9464` | `0.7885` | `0.6494` | `0.3053` | `0.7122` | 1 |
| Indic-Mio `t08_baseline` single | 32 | `0.0918` | `0.9374` | `0.7862` | `0.6909` | `0.3403` | `0.7584` | 1 |
| Indic-Mio Best-of-5 `pareto` | 32 | `0.1119` | `0.9167` | `0.8358` | `0.7666` | `0.8166` | `0.8541` | 0 |
| Oracle min-CER per probe | 32 | `0.0515` | `0.9639` | `0.8123` | `0.7619` | `0.5062` | `0.7778` | 1 |
| Oracle max-SpK per probe | 32 | `0.1047` | `0.9187` | `0.8442` | `0.8153` | `0.6297` | `0.7872` | 1 |

## Style (n=80)

| Model | n | CER ↓ | Char-Sim ↑ | Spk Cos ↑ | F0 SD dev ↓ | F0 Mean dev ↓ | Energy SD dev ↓ | Clipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IndicF5 base | 80 | `0.0758` | `0.952` | `0.8849` | `0.6331` | `1.1397` | `0.6065` | 0 |
| Indic-Mio `lora_r1` single | 80 | `0.0907` | `0.9435` | `0.8729` | `0.415` | `0.2792` | `0.4344` | 0 |
| Indic-Mio `lora_r2` single | 80 | `0.0976` | `0.9393` | `0.8763` | `0.371` | `0.2518` | `0.4375` | 0 |
| Indic-Mio `t04_tagged` single | 80 | `0.0976` | `0.9378` | `0.8776` | `0.3821` | `0.2269` | `0.44` | 0 |
| Indic-Mio `t08_baseline` single | 80 | `0.1057` | `0.9337` | `0.8751` | `0.3206` | `0.243` | `0.4706` | 0 |
| Indic-Mio Best-of-5 `pareto` | 80 | `0.0678` | `0.9568` | `0.8897` | `0.5665` | `0.925` | `0.5884` | 0 |
| Oracle min-CER per probe | 80 | `0.0615` | `0.9614` | `0.8774` | `0.531` | `0.8171` | `0.5735` | 0 |
| Oracle max-SpK per probe | 80 | `0.0885` | `0.9436` | `0.9043` | `0.4605` | `0.5752` | `0.5229` | 0 |

## pareto Selection Counts (All 112)

| Candidate | Selected probes |
| --- | ---: |
| `base` | 96 |
| `lora_r1` | 1 |
| `lora_r2` | 9 |
| `t04_tagged` | 3 |
| `t08_baseline` | 3 |

## Clone Speaker Top-1 (n=32)

| Model | Top-1 correct | Top-1 margin |
| --- | ---: | ---: |
| IndicF5 base | 14/32 | `0.0468` |
| Indic-Mio `lora_r1` single | 12/32 | `0.0321` |
| Indic-Mio `lora_r2` single | 12/32 | `0.0293` |
| Indic-Mio `t04_tagged` single | 11/32 | `0.0328` |
| Indic-Mio `t08_baseline` single | 14/32 | `0.0312` |
| Indic-Mio Best-of-5 `pareto` | 14/32 | `0.0468` |

## Paired Bootstrap (pareto Best-of-N − IndicF5 base)

| Split | Metric | Δ mean | 95% CI low | 95% CI high | n |
| --- | --- | ---: | ---: | ---: | ---: |
| all | asr_cer | `-0.0057` | `-0.0115` | `-0.0019` | 112 |
| all | asr_char_sim | `0.0034` | `0.0012` | `0.0064` | 112 |
| all | speaker_cos_gen_ref | `0.0034` | `0.0017` | `0.0054` | 112 |
| all | speaker_cos_gen_target_real | `-0.0023` | `-0.0051` | `0.0001` | 112 |
| all | style_abs_f0_std_st | `-0.0476` | `-0.0877` | `-0.013` | 112 |
| all | style_abs_f0_mean_st | `-0.1534` | `-0.2558` | `-0.0701` | 112 |
| all | style_abs_energy_std_db | `-0.0129` | `-0.0534` | `0.0222` | 112 |
| all | style_rate_rel_err | `-0.0157` | `-0.0358` | `-0.0003` | 112 |
| clone | asr_cer | `0.0` | `0.0` | `0.0` | 32 |
| clone | asr_char_sim | `0.0` | `0.0` | `0.0` | 32 |
| clone | speaker_cos_gen_ref | `0.0` | `0.0` | `0.0` | 32 |
| clone | speaker_cos_gen_target_real | `0.0` | `0.0` | `0.0` | 32 |
| clone | style_abs_f0_std_st | `0.0` | `0.0` | `0.0` | 32 |
| clone | style_abs_f0_mean_st | `0.0` | `0.0` | `0.0` | 32 |
| clone | style_abs_energy_std_db | `0.0` | `0.0` | `0.0` | 32 |
| clone | style_rate_rel_err | `0.0` | `0.0` | `0.0` | 32 |
| style | asr_cer | `-0.008` | `-0.0161` | `-0.0027` | 80 |
| style | asr_char_sim | `0.0048` | `0.0017` | `0.009` | 80 |
| style | speaker_cos_gen_ref | `0.0047` | `0.0024` | `0.0075` | 80 |
| style | speaker_cos_gen_target_real | `-0.0032` | `-0.0071` | `0.0002` | 80 |
| style | style_abs_f0_std_st | `-0.0666` | `-0.1237` | `-0.0187` | 80 |
| style | style_abs_f0_mean_st | `-0.2148` | `-0.3508` | `-0.0981` | 80 |
| style | style_abs_energy_std_db | `-0.0181` | `-0.0741` | `0.0321` | 80 |
| style | style_rate_rel_err | `-0.022` | `-0.05` | `-0.0005` | 80 |

## Paired Bootstrap (pareto Best-of-N − single t0.4 tagged)

| Split | Metric | Δ mean | 95% CI low | 95% CI high | n |
| --- | --- | ---: | ---: | ---: | ---: |
| all | asr_cer | `-0.0119` | `-0.027` | `0.0035` | 112 |
| all | asr_char_sim | `0.0051` | `-0.0054` | `0.0145` | 112 |
| all | speaker_cos_gen_ref | `0.0222` | `0.0136` | `0.0309` | 112 |
| all | speaker_cos_gen_target_real | `0.0388` | `0.0298` | `0.0485` | 112 |
| all | style_abs_f0_std_st | `0.1652` | `0.0582` | `0.274` | 112 |
| all | style_abs_f0_mean_st | `0.6447` | `0.4979` | `0.8049` | 112 |
| all | style_abs_energy_std_db | `0.1465` | `0.0645` | `0.2279` | 112 |
| all | style_rate_rel_err | `0.0431` | `-0.0085` | `0.1015` | 112 |
| clone | asr_cer | `0.0327` | `-0.0029` | `0.0712` | 32 |
| clone | asr_char_sim | `-0.0297` | `-0.0589` | `-0.0047` | 32 |
| clone | speaker_cos_gen_ref | `0.0473` | `0.0274` | `0.0682` | 32 |
| clone | speaker_cos_gen_target_real | `0.0687` | `0.0495` | `0.0881` | 32 |
| clone | style_abs_f0_std_st | `0.1172` | `-0.1259` | `0.3628` | 32 |
| clone | style_abs_f0_mean_st | `0.5112` | `0.3078` | `0.7225` | 32 |
| clone | style_abs_energy_std_db | `0.1419` | `-0.0875` | `0.3813` | 32 |
| clone | style_rate_rel_err | `0.1441` | `0.0` | `0.3127` | 32 |
| style | asr_cer | `-0.0297` | `-0.0443` | `-0.018` | 80 |
| style | asr_char_sim | `0.019` | `0.0128` | `0.0259` | 80 |
| style | speaker_cos_gen_ref | `0.0121` | `0.0038` | `0.0205` | 80 |
| style | speaker_cos_gen_target_real | `0.0268` | `0.0175` | `0.0365` | 80 |
| style | style_abs_f0_std_st | `0.1844` | `0.075` | `0.2934` | 80 |
| style | style_abs_f0_mean_st | `0.6981` | `0.5108` | `0.8947` | 80 |
| style | style_abs_energy_std_db | `0.1484` | `0.0788` | `0.2207` | 80 |
| style | style_rate_rel_err | `0.0027` | `-0.0359` | `0.0425` | 80 |

## Notes

- Best-of-N improves objective selection metrics by spending N× generation compute; it does not add model capacity.
- Native-listener preference and emotion/style naturalness still require a blind listening pass.
- The base-in-pool / guarded policy options were specified after inspecting these same 112 probes; treat the result as exploratory until confirmed on fresh held-out probes and a native-listener pass.
