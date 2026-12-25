# Local-Only Artifact Manifest (Indic-Mio LoRA, Colab T4, 25 Dec 2026)

Committed reports/JSON are in git; the binary/heavy files below are intentionally ignored by
`.gitignore` (`*.safetensors`, `*.zip`, `*.wav`, `*.log`) and exist only in this local working
copy (and in the temporary Colab runtime, which was wiped/reset after transfer). SHA-256 values
were recomputed from the local copies.

## Adapters

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `train/indic_mio_lora/run1/best/adapter_model.safetensors` | 80,792,456 | `49f826c711dbc953c8ca65105ca3e666b8c231bcca43d94bd54185b85d6ac9ff` |
| `train/indic_mio_lora/run2/best/adapter_model.safetensors` | 80,792,456 | `6c3070c77835239b09574f59a2f17ad320c72667538da985398e5f4fc3c30b51` |

Both are PEFT LoRA `r=32, alpha=64, dropout=0.05` on `SPRINGLab/Indic-Mio@25feace0…`
(`Qwen3ForCausalLM`, Q/K/V/O/gate/up/down). Not uploaded to Hugging Face; not committed.
Run1 is the better single adapter (all-112 CER `0.0904`); neither beats `IndicF5` base.

## Transfer bundles (zip)

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `train/indic_mio_lora/run1/indic_mio_run1_bundle.zip` | 74,725,199 | `8ad7ca68e5a8388e8e447a2c887293ca980a04ff7afdc164f537122d2b283e85` |
| `train/indic_mio_lora/run1/indic_mio_eval_best_bundle.zip` | 20,998,800 | `3b903353b4794ecc9533f71ea6b435821b76266914bbd28082587f7298e638e5` |
| `train/indic_mio_lora/run2/indic_mio_run2_bundle.zip` | 74,614,287 | `23ce66b40d6fd616e6ce54eca6fda4f7dc48e2f3321114187f9ec97cc694444a` |
| `train/indic_mio_lora/run2/indic_mio_eval_best_r2_bundle.zip` | 21,020,915 | `0318c1e4383fb905a2192c08f101368f83e6d0321c99ba7abc2b7f9c98f0b67f` |

Both transfer zips passed `zipfile.testzip()` on receipt; extracted adapter hashes match the
bundle copies. Eval bundles contain reports, `run_meta.json`, `shootout_results.json`,
`shootout_summary.json`, `shootout_paired_bootstrap.json` and 112 generated WAVs each.

## Locally present generated audio (gitignored)

| Directory | WAVs | Bytes | Purpose |
| --- | ---: | ---: | --- |
| `train/indic_mio_lora/run1/eval_best/outputs/indic_mio/` | 112 | 26,441,408 | LoRA run1 outputs |
| `train/indic_mio_lora/run2/eval_best/outputs/indic_mio/` | 112 | 26,566,208 | LoRA run2 outputs |
| `train/stage_ab_expanded_evidence/current_run/eval/outputs/base/` | 112 | (existing) | IndicF5 base outputs (for listening kit) |
| `train/indic_mio_lora/listening/base_vs_lora_run1/wav/` | 224 | 51,641,248 | blind A/B kit (base vs run1) |
| `train/indic_mio_lora/listening/base_vs_best_of_4_available/wav/` | 126 | 29,111,688 | blind A/B kit (base vs 63 selected) |
| `train/indic_mio_lora/listening/base_vs_pareto_guarded_swaps/wav/` | 20 | 4,909,024 | blind A/B kit (base vs 10 local swaps of 16) |

No reference/target-real probe audio or `t04_tagged`/`t08_baseline` generated WAVs are stored
locally. Best-of-4 listening kit is therefore 63/112 (the probes selected to `lora_r1`/`lora_r2`);
the Pareto-guarded swap kit is 10/16 (all style; 1 `lora_r1` + 9 `lora_r2`; 6 `t04`/`t08` swaps
lack local WAVs).

## Re-verify

```powershell
Get-ChildItem train\indic_mio_lora\run1\best\adapter_model.safetensors, train\indic_mio_lora\run2\best\adapter_model.safetensors | Get-FileHash -Algorithm SHA256
```

```bash
# After a listener fills a copy of ab_rating_sheet.csv:
python eval_indic_mio/analyze_ab_ratings.py --ab-dir train/indic_mio_lora/listening/base_vs_best_of_4_available --out /tmp/ANALYSIS.md
```

The blank listening sheets have no ratings yet (running the analyzer on a blank sheet exits with
"no rated or preferred rows found"); opening `ab_answer_key.json` before listening spoils the
blind test.
