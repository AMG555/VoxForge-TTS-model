# Indic-Mio Best-of-N Candidate Rerank Report

- Candidate pool: 4 (`lora_r1, lora_r2, t04_tagged, t08_baseline`)
- Deployable policy: `balanced = speaker_cos_gen_ref - 0.5*asr_cer - 0.02*clipped - 0.05*non_ml_script`
- Selection uses only target text (ASR CER), reference audio (speaker cosine), and audio health (clipping/script); target real audio is never used.
- Mean candidate-pool generation time per probe: `28.621` s (single-candidate RTF is reported in each arm's report)

## Selected Balanced Policy vs Pool (All 112 Probes)

| Model | n | CER ↓ | Char-Sim ↑ | Spk Cos ↑ | F0 SD dev ↓ | F0 Mean dev ↓ | Energy SD dev ↓ | Clipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IndicF5 base | 112 | `0.0861` | `0.9419` | `0.8709` | `0.6712` | `1.0474` | `0.6772` | 0 |
| Indic-Mio `lora_r1` single | 112 | `0.0904` | `0.9429` | `0.8481` | `0.5197` | `0.2858` | `0.4954` | 2 |
| Indic-Mio `lora_r2` single | 112 | `0.0959` | `0.939` | `0.8517` | `0.4848` | `0.2727` | `0.4771` | 1 |
| Indic-Mio `t04_tagged` single | 112 | `0.0923` | `0.9403` | `0.8521` | `0.4585` | `0.2493` | `0.5178` | 1 |
| Indic-Mio `t08_baseline` single | 112 | `0.1018` | `0.9348` | `0.8497` | `0.4264` | `0.2708` | `0.5529` | 1 |
| Indic-Mio Best-of-4 `balanced` (deployed) | 112 | `0.0712` | `0.954` | `0.8616` | `0.4682` | `0.2856` | `0.5037` | 1 |
| Indic-Mio Best-of-4 `min_cer` | 112 | `0.0656` | `0.9586` | `0.8508` | `0.4545` | `0.2678` | `0.5359` | 1 |
| Indic-Mio Best-of-4 `max_spk` | 112 | `0.0921` | `0.9394` | `0.8643` | `0.4607` | `0.2781` | `0.4889` | 1 |
| Oracle min-CER per probe (upper bound) | 112 | `0.0656` | `0.9587` | `0.8507` | `0.4594` | `0.2691` | `0.5177` | 1 |
| Oracle max-SpK per probe (upper bound) | 112 | `0.0921` | `0.9394` | `0.8643` | `0.4607` | `0.2781` | `0.4889` | 1 |

## Clone (n=32)

| Model | n | CER ↓ | Char-Sim ↑ | Spk Cos ↑ | F0 SD dev ↓ | F0 Mean dev ↓ | Energy SD dev ↓ | Clipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IndicF5 base | 32 | `0.1119` | `0.9167` | `0.8358` | `0.7666` | `0.8166` | `0.8541` | 0 |
| Indic-Mio `lora_r1` single | 32 | `0.0898` | `0.9415` | `0.786` | `0.7816` | `0.3022` | `0.6481` | 2 |
| Indic-Mio `lora_r2` single | 32 | `0.0917` | `0.938` | `0.7902` | `0.7694` | `0.325` | `0.5759` | 1 |
| Indic-Mio `t04_tagged` single | 32 | `0.0792` | `0.9464` | `0.7885` | `0.6494` | `0.3053` | `0.7122` | 1 |
| Indic-Mio `t08_baseline` single | 32 | `0.0918` | `0.9374` | `0.7862` | `0.6909` | `0.3403` | `0.7584` | 1 |
| Indic-Mio Best-of-4 `balanced` | 32 | `0.0719` | `0.9529` | `0.8013` | `0.7375` | `0.3384` | `0.645` | 1 |
| Oracle min-CER per probe | 32 | `0.0637` | `0.9593` | `0.7865` | `0.7453` | `0.3147` | `0.7122` | 1 |
| Oracle max-SpK per probe | 32 | `0.0888` | `0.9384` | `0.8036` | `0.7081` | `0.3228` | `0.6109` | 1 |

## Style (n=80)

| Model | n | CER ↓ | Char-Sim ↑ | Spk Cos ↑ | F0 SD dev ↓ | F0 Mean dev ↓ | Energy SD dev ↓ | Clipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IndicF5 base | 80 | `0.0758` | `0.952` | `0.8849` | `0.6331` | `1.1397` | `0.6065` | 0 |
| Indic-Mio `lora_r1` single | 80 | `0.0907` | `0.9435` | `0.8729` | `0.415` | `0.2792` | `0.4344` | 0 |
| Indic-Mio `lora_r2` single | 80 | `0.0976` | `0.9393` | `0.8763` | `0.371` | `0.2518` | `0.4375` | 0 |
| Indic-Mio `t04_tagged` single | 80 | `0.0976` | `0.9378` | `0.8776` | `0.3821` | `0.2269` | `0.44` | 0 |
| Indic-Mio `t08_baseline` single | 80 | `0.1057` | `0.9337` | `0.8751` | `0.3206` | `0.243` | `0.4706` | 0 |
| Indic-Mio Best-of-4 `balanced` | 80 | `0.0709` | `0.9544` | `0.8857` | `0.3605` | `0.2645` | `0.4471` | 0 |
| Oracle min-CER per probe | 80 | `0.0663` | `0.9585` | `0.8764` | `0.345` | `0.2509` | `0.4399` | 0 |
| Oracle max-SpK per probe | 80 | `0.0935` | `0.9398` | `0.8885` | `0.3617` | `0.2602` | `0.4401` | 0 |

## Balanced Selection Counts (All 112)

| Candidate | Selected probes |
| --- | ---: |
| `lora_r1` | 26 |
| `lora_r2` | 37 |
| `t04_tagged` | 21 |
| `t08_baseline` | 28 |

## Clone Speaker Top-1 (n=32)

| Model | Top-1 correct | Top-1 margin |
| --- | ---: | ---: |
| IndicF5 base | 14/32 | `0.0468` |
| Indic-Mio `lora_r1` single | 12/32 | `0.0321` |
| Indic-Mio `lora_r2` single | 12/32 | `0.0293` |
| Indic-Mio `t04_tagged` single | 11/32 | `0.0328` |
| Indic-Mio `t08_baseline` single | 14/32 | `0.0312` |
| Indic-Mio Best-of-4 `balanced` | 12/32 | `0.0323` |

## Paired Bootstrap (balanced Best-of-N − IndicF5 base)

| Split | Metric | Δ mean | 95% CI low | 95% CI high | n |
| --- | --- | ---: | ---: | ---: | ---: |
| all | asr_cer | `-0.0149` | `-0.0284` | `-0.0028` | 112 |
| all | asr_char_sim | `0.0121` | `0.0037` | `0.0219` | 112 |
| all | speaker_cos_gen_ref | `-0.0093` | `-0.0186` | `-0.0005` | 112 |
| all | speaker_cos_gen_target_real | `-0.0353` | `-0.0444` | `-0.0265` | 112 |
| all | style_abs_f0_std_st | `-0.203` | `-0.313` | `-0.0946` | 112 |
| all | style_abs_f0_mean_st | `-0.7618` | `-0.9287` | `-0.6044` | 112 |
| all | style_abs_energy_std_db | `-0.1736` | `-0.2748` | `-0.0801` | 112 |
| all | style_rate_rel_err | `-0.0708` | `-0.1262` | `-0.0199` | 112 |
| clone | asr_cer | `-0.04` | `-0.0787` | `-0.0042` | 32 |
| clone | asr_char_sim | `0.0362` | `0.0109` | `0.0647` | 32 |
| clone | speaker_cos_gen_ref | `-0.0344` | `-0.0552` | `-0.0156` | 32 |
| clone | speaker_cos_gen_target_real | `-0.0586` | `-0.0757` | `-0.0413` | 32 |
| clone | style_abs_f0_std_st | `-0.0291` | `-0.2778` | `0.2428` | 32 |
| clone | style_abs_f0_mean_st | `-0.4781` | `-0.7153` | `-0.2475` | 32 |
| clone | style_abs_energy_std_db | `-0.2091` | `-0.4844` | `0.0459` | 32 |
| clone | style_rate_rel_err | `-0.1569` | `-0.3172` | `-0.0204` | 32 |
| style | asr_cer | `-0.0049` | `-0.0145` | `0.0031` | 80 |
| style | asr_char_sim | `0.0024` | `-0.0025` | `0.0077` | 80 |
| style | speaker_cos_gen_ref | `0.0007` | `-0.0086` | `0.0099` | 80 |
| style | speaker_cos_gen_target_real | `-0.0259` | `-0.0358` | `-0.0159` | 80 |
| style | style_abs_f0_std_st | `-0.2726` | `-0.3741` | `-0.1716` | 80 |
| style | style_abs_f0_mean_st | `-0.8752` | `-1.0769` | `-0.6801` | 80 |
| style | style_abs_energy_std_db | `-0.1594` | `-0.2457` | `-0.0751` | 80 |
| style | style_rate_rel_err | `-0.0364` | `-0.081` | `0.0056` | 80 |

## Paired Bootstrap (balanced Best-of-N − single t0.4 tagged)

| Split | Metric | Δ mean | 95% CI low | 95% CI high | n |
| --- | --- | ---: | ---: | ---: | ---: |
| all | asr_cer | `-0.0211` | `-0.0317` | `-0.0126` | 112 |
| all | asr_char_sim | `0.0137` | `0.009` | `0.0189` | 112 |
| all | speaker_cos_gen_ref | `0.0095` | `0.0072` | `0.0118` | 112 |
| all | speaker_cos_gen_target_real | `0.0058` | `0.0031` | `0.0088` | 112 |
| all | style_abs_f0_std_st | `0.0097` | `-0.0658` | `0.0863` | 112 |
| all | style_abs_f0_mean_st | `0.0363` | `0.001` | `0.0736` | 112 |
| all | style_abs_energy_std_db | `-0.0141` | `-0.0593` | `0.031` | 112 |
| all | style_rate_rel_err | `-0.0121` | `-0.0287` | `0.0045` | 112 |
| clone | asr_cer | `-0.0074` | `-0.0168` | `0.0005` | 32 |
| clone | asr_char_sim | `0.0065` | `-0.0002` | `0.014` | 32 |
| clone | speaker_cos_gen_ref | `0.0128` | `0.0076` | `0.0181` | 32 |
| clone | speaker_cos_gen_target_real | `0.0101` | `0.0028` | `0.0182` | 32 |
| clone | style_abs_f0_std_st | `0.0881` | `-0.1331` | `0.3134` | 32 |
| clone | style_abs_f0_mean_st | `0.0331` | `-0.0388` | `0.12` | 32 |
| clone | style_abs_energy_std_db | `-0.0672` | `-0.1741` | `0.0331` | 32 |
| clone | style_rate_rel_err | `-0.0129` | `-0.0424` | `0.0189` | 32 |
| style | asr_cer | `-0.0266` | `-0.0406` | `-0.0157` | 80 |
| style | asr_char_sim | `0.0166` | `0.0107` | `0.0233` | 80 |
| style | speaker_cos_gen_ref | `0.0081` | `0.0059` | `0.0105` | 80 |
| style | speaker_cos_gen_target_real | `0.0041` | `0.0015` | `0.0067` | 80 |
| style | style_abs_f0_std_st | `-0.0216` | `-0.0798` | `0.0345` | 80 |
| style | style_abs_f0_mean_st | `0.0376` | `-0.0009` | `0.0772` | 80 |
| style | style_abs_energy_std_db | `0.0071` | `-0.0403` | `0.0531` | 80 |
| style | style_rate_rel_err | `-0.0117` | `-0.032` | `0.0084` | 80 |

## Notes

- Best-of-N improves objective selection metrics by spending N× generation compute; it does not add model capacity.
- Native-listener preference and emotion/style naturalness still require a blind listening pass.
