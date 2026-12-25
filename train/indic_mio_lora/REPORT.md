# Indic-Mio LoRA SFT on Malayalam Rasa — Run Report (Incomplete: Artifacts Lost to Colab Runtime Reset)

> **Status: training completed cleanly, held-out evaluation did not finish, and the
> adapter/eval artifacts were lost when the Colab T4 runtime reset (~10:20 UTC).**
> No LoRA quality claim is made. All numbers below are copied from the live run logs;
> nothing was fabricated or reconstructed from memory.

## 1. Data prep (completed)

- Source: cached `ai4bharat/Rasa` Malayalam **test** shards (`7` parquet shards). No network fetch.
- Guard: excluded all 160 Rasa source clip IDs used by style probes, all rows whose normalized
  transcript matched any probe `target_text`/`ref_text` (5 additional rows), and duration
  outside `0.8–12.0 s` (339 rows). Empty text: 0. Decode failures: 0.
- IndicVoices-R cached test: 397 rows, all 397 excluded by clone-probe speaker overlap
  (`16/16` speakers are clone-probe speakers); `0` IVR rows used.
- Usable rows: **2,881** = train 2,738 + dev 143 (stratified by source/style/gender, seed `20261225`).
- Audio: **4.025 h**; MioCodec encode took **117.5 s** (`~0.04 s/clip` on T4).
- Codec token length min/median/max: **20 / 116 / 300**.
- `features.jsonl` SHA-256: `739166e0a907c01658fd73fb441a2b37e18e44448c32e1375c0352ab533726fd`
- Train style counts: ALEXA 61, ANGER 94, BB 39, BOOK 264, CONV 642, DIGI 18, DISGUST 76,
  FEAR 93, HAPPY 62, INDIC 123, NEWS 246, PROPER NOUN 317, SAD 89, SURPRISE 92, UMANG 18, WIKI 504.
- Dev style counts: ALEXA 4, ANGER 4, BB 2, BOOK 14, CONV 34, DISGUST 4, FEAR 4, HAPPY 3,
  INDIC 6, NEWS 13, PROPER NOUN 17, SAD 4, SURPRISE 5, UMANG 2, WIKI 26, DIGI 1.
- Prompt: Qwen ChatML `<|im_start|>user\n{text}[ {tag}]<|im_end|>\n<|im_start|>assistant\n`
  with Ekman tags only for HAPPY/SAD/ANGER/DISGUST/FEAR/SURPRISE. Target: 25 Hz MioCodec speech
  tokens `151669 + code` plus EOS `151645`.

## 2. T4 trainer iteration

| Run | Cap tokens | GC | Rows (train eff / dev) | Steps | Peak alloc GiB | Result |
| --- | ---: | :---: | --- | ---: | ---: | --- |
| smoke 1 | none | on | 2,738 / 3,244 / 143 | 4 | 4.58 | finite loss ~5.4–5.6, ~3.5–5.0 s/step |
| smoke 2 | none | off | same | 4 | 9.31 | ~2.4–3.7 s/step |
| run A (abandoned) | 224 | off | 1,364 / 1,441 / 78 | 181 | 5.64 | cap too tight: 50% rows dropped, only 77 emotion rows kept; restarted |
| **run 1 (final)** | **320** | **off** | **1,998 / 2,290 / 100** | **287** | **8.08** | **status `ok`** |

- An uncapped gc-off attempt OOM'd at step 37 on a longest-sequence batch (`~12.7 GiB` request);
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` + token cap `320` made it fit.
- Final run config: LoRA `r=32, alpha=64, dropout=0.05` on Qwen3 `q/k/v/o/gate/up/down` projections;
  `20,185,088` trainable / `629,080,064` params (3.209%); `bf16`, no grad checkpointing;
  `bs=4 × accum=2`, `lr=2e-4`, `warmup=28`, cosine to 5%, 1 epoch, emotion-row repeat 2×
  (`1,998 → 2,290` effective rows; 783 of 2,881 rows dropped by the 320-token cap; dev 100 rows);
  length-bucketed shuffle blocks for padding efficiency.
- Final run result: **287/287 optimizer steps**, epoch 1 dev loss **5.47247** (ppl 238.0475,
  8,745 dev target tokens), `0` non-finite losses, `0` skipped optimizer steps,
  elapsed **714.96 s** (`2.4911 s/optimizer step`), peak VRAM **8.076 / 9.115 GiB**,
  adapter saved at `/content/indic-mio-train/run1/best` (`adapter_model.safetensors` 80,792,456 B).
- **Artifact loss:** adapter and `trainer_state.json` were not downloaded before the Colab
  runtime reset; they are gone. Re-run the exact command below (~12 min).

## 3. Held-out evaluation (did not finish)

- Eval: `run_indic_mio.py` with `--adapter-dir .../run1/best --temperature 0.4 --top-p 0.9 --seed 1234`
  on the same 112 Malayalam probes, emotion tags ON.
- Issue found: unmerged PEFT adapter made generation ~4× slower (~26 s/probe). Fixed in
  `eval_indic_mio/run_indic_mio.py` by calling `merge_and_unload()` after loading.
- A second issue: the old watcher-spawned eval process was not killed and competed for the GPU,
  halving throughput; killed at 10:08 UTC. After that, probes ran at RTF `1.25–1.45`.
- Progress when the runtime reset: **80/112 probes synthesized, 0 failures**, logs reached
  `[80/112] style_book_male_03 ok=True dur=6.68s t=8.346s rtf=1.2494 codes=167 tag=-`.
- **No LoRA `shootout_results.json` / `run_meta.json` / grade exists.** No CER, speaker-cosine,
  F0, or blind-listening comparison for the LoRA adapter can be reported.

## 4. Exact rerun recipe

On a fresh Colab T4 with the Rasa/Indic-Mio/MioCodec caches and `/content/indic-mio-eval/probes_local.json`:

```bash
cd /content
python -u indic_mio_prepare_data.py \
  --probes /content/indic-mio-eval/probes_local.json \
  --out-dir /content/indic-mio-train

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -u indic_mio_lora_sft.py \
  --out-dir /content/indic-mio-train/run1 --epochs 1 --batch-size 4 --grad-accum 2 \
  --lr 2e-4 --warmup-steps 30 --emotion-repeat 2 --log-every 10 --save-epochs 1 \
  --grad-checkpointing off --amp bf16 --max-total-tokens 320

# Immediately download run1/best before long evaluation:
python -u eval_indic_mio/run_indic_mio.py \
  --probes /content/indic-mio-eval/probes_local.json \
  --out-dir /content/indic-mio-train/eval_best \
  --temperature 0.4 --top-p 0.9 --seed 1234 \
  --adapter-dir /content/indic-mio-train/run1/best

python -u eval_indic_mio/grade_shootout.py \
  --probes /content/indic-mio-eval/probes_local.json \
  --eval-dir /content/indic-mio-train/eval_best \
  --base-results /content/VoxForge-TTS-model/train/stage_ab_expanded_evidence/current_run/eval/grade_results.json
```

Operational rules for the rerun: use `merge_and_unload()` (already in the script); ensure no
duplicate eval processes hold the GPU; zip and transfer `best/` + `eval_best/` reports as soon
as each stage finishes (do not wait for the 4 h 20 min runtime limit).
