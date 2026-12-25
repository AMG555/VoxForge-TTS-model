# Indic-Mio LoRA SFT on Malayalam Rasa — Completed Run Report (Run 1 + Run 2, 112-Probe Grade)

> **Status: completed and graded. Both adapters evaluated on 112 held-out Malayalam probes.**
> **Verdict: single LoRA adapters do NOT beat `IndicF5` base or `Indic-Mio t0.4 tagged` on the
> objective suite. Do not promote a LoRA adapter as serving default.** LoRA candidates do add
> useful diversity to best-of-N rerank: a 4-candidate pool (two LoRA checkpoints + `t0.4 tagged`
> + `t0.8 baseline`) improves all-112 CER to `0.0712`, but speaker cosine/top-1 remain below base.
> Adding `IndicF5` base itself to the pool with a strict Pareto gate + clone guard gives a
> **system-level** (not fine-tuning-only) win: 16 style swaps to candidate arms, all 32 clone
> probes stay on base, CER `0.0804` vs base `0.0861`, ref-speaker cosine `0.8743` vs `0.8709`,
> target-real speaker cosine `0.8458` vs `0.8481` (n.s.) and top-1 tied `14/32`; at 5× candidate
> generation cost (~33.08 s/probe effective with clone guard). No native-listener pass exists yet.

## 1. Data prep (completed on fresh Colab T4 runtime)

- Sources: cached `ai4bharat/Rasa` Malayalam **test** shards (`7` parquet shards) and cached
  `ai4bharat/IndicVoices-R` test; no full-dataset downloads.
- Guards: excluded all 160 Rasa source clip IDs used by style probes, all rows whose normalized
  transcript matched any probe `target_text`/`ref_text` (5 additional rows), and duration
  outside `0.8–12.0 s` (339 rows). Empty text: 0. Decode failures: 0.
- IndicVoices-R: 397 cached rows, **all 397 excluded** by clone-probe speaker overlap
  (`16/16` speakers are clone-probe speakers); `0` IVR rows used.
- Usable rows: **2,881** = train 2,738 + dev 143 (stratified by source/style/gender, seed `20261225`).
- Audio: **4.025 h**; MioCodec encode 106.75 s wall 138.62 s (`~0.04 s/clip` on T4).
- Codec token length min/median/max: **20 / 116 / 300**.
- Features: `features.jsonl` (7,991,068 bytes, SHA-256
  `4d6e8ac45bae41a1b2e804fed03e93f205d6b893e4391467a47323573ee8eda2`; differs from the earlier
  transient prep hash `739166e0…` while all counts/stats are identical).
- Prompt: Qwen ChatML `<|im_start|>user\n{text}[ {tag}]<|im_end|>\n<|im_start|>assistant\n`
  with Ekman tags only for HAPPY/SAD/ANGER/DISGUST/FEAR/SURPRISE. Target: 25 Hz MioCodec speech
  tokens `151669 + code` plus EOS `151645`.
- Prep reports: [`run1/prep/PREP_REPORT.md`](run1/prep/PREP_REPORT.md),
  [`run1/prep/prep_meta.json`](run1/prep/prep_meta.json),
  [`run2/PREP_REPORT.md`](run2/PREP_REPORT.md), [`run2/prep_meta.json`](run2/prep_meta.json).

## 2. Training runs

LoRA `r=32, alpha=64, dropout=0.05` on Qwen3 `q/k/v/o/gate/up/down` projections
(`20,185,088 / 629,080,064` params, 3.209%); base frozen; `bf16`; no grad checkpointing;
`bs=4 × accum=2`; `lr=2e-4`; cosine to 5%; emotion rows repeated 2×; dev-loss checkpoint select.
Both ran sequentially on one fresh Tesla T4 (torch `2.14.1+cu130`).

| Run | Cap tokens | Epochs | Train rows (raw / effective) | Dev rows | Dropped by cap | Steps | Dev loss (best) | Elapsed | Peak VRAM alloc/reserved |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **run1** | 320 | 1 | 1,998 / 2,290 | 100 | 783 | 287 | `5.464906` (ppl 236.2537) | 645.0 s (`2.2474 s/step`) | 8.076 / 9.115 GiB |
| **run2** | 384 | 2 | 2,310 / 2,707 | 115 | 456 | 678 | `5.445525` (ppl 231.719) | 1753.11 s (`2.5857 s/step`) | 9.558 / 10.799 GiB |

- Run1: 0 non-finite losses, 0 skipped steps; 221,992 tokens seen; best epoch 1.
- Run2: 0 non-finite losses, 0 skipped steps; 599,972 tokens seen; dev loss epoch 1 `5.448697`,
  epoch 2 `5.445525` (best); best epoch 2. Both epoch checkpoints saved; `best/` selected at end.
- Adapter artifacts saved and transferred:
  - `run1/best/adapter_model.safetensors` — 80,792,456 B, SHA-256
    `49f826c711dbc953c8ca65105ca3e666b8c231bcca43d94bd54185b85d6ac9ff`
  - `run2/best/adapter_model.safetensors` — 80,792,456 B, SHA-256
    `6c3070c77835239b09574f59a2f17ad320c72667538da985398e5f4fc3c30b51`
  - Local paths: `train/indic_mio_lora/run1/best/`, `train/indic_mio_lora/run2/best/` (binaries
    excluded from git by `.gitignore`; full bundles `indic_mio_run{1,2}_bundle.zip` kept locally).
- Reports: [`run1/TRAIN_REPORT.md`](run1/TRAIN_REPORT.md), [`run2/TRAIN_REPORT.md`](run2/TRAIN_REPORT.md).

## 3. Held-out 112-probe evaluation

Both adapters were merged via `merge_and_unload()` and evaluated with `run_indic_mio.py`
(`--temperature 0.4 --top-p 0.9 --seed 1234`, emotion tags ON, same 112 probes as the shoot-out),
then graded with `grade_shootout.py` (Vegam CUDA int8 ASR, Resemblyzer CUDA speaker encoder,
`librosa` F0/RMS, 5,000-resample paired bootstrap). Required `nvidia-cublas-cu12` /
`nvidia-cudnn-cu12` + `LD_LIBRARY_PATH` for CTranslate2; fixed in the sweep notebook install cell.

- Run1 eval: **112/112 ok, 0 failed**, RTF mean/median `1.5509 / 1.532`, elapsed `851.49 s`,
  peak VRAM `2.085 / 2.203 GiB`, adapter SHA recorded in `run1/eval_best/run_meta.json`.
- Run2 eval: **112/112 ok, 0 failed**, RTF mean/median `1.5491 / 1.5518`, elapsed `856.78 s`,
  peak VRAM `2.085 / 2.203 GiB`, adapter SHA recorded in `run2/eval_best/run_meta.json`.
- Outputs: `run1/eval_best/` and `run2/eval_best/` (reports, per-probe `shootout_results.json`,
  paired bootstrap, `run_meta.json`, plus 112 generated WAVs each under `outputs/indic_mio/`).

### Objective results (all 112 Malayalam probes)

| Arm | Split | n | ASR CER ↓ | Char-Sim ↑ | Spk Cos ↑ | F0 SD dev (st) ↓ | F0 Mean dev (st) ↓ | Energy SD dev (dB) ↓ | Clipped | Clone top-1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `IndicF5` base | All | 112 | `0.0861` | `0.9419` | `0.8709` | `0.6713` | `1.0474` | `0.6772` | 0 | `14/32` |
| `Indic-Mio` `t0.8` baseline | All | 112 | `0.1018` | `0.9348` | `0.8497` | `0.4264` | `0.2708` | `0.5529` | 1 | `14/32` |
| `Indic-Mio` `t0.4` tagged | All | 112 | `0.0923` | `0.9403` | `0.8521` | `0.4585` | `0.2493` | `0.5178` | 1 | `11/32` |
| **LoRA run1** (cap 320, 1 ep) | All | 112 | **`0.0904`** | `0.9429` | `0.8481` | `0.5197` | `0.2858` | `0.4954` | 2 | `12/32` |
| **LoRA run2** (cap 384, 2 ep) | All | 112 | `0.0959` | `0.9390` | `0.8517` | `0.4848` | `0.2727` | `0.4771` | 1 | `12/32` |
| `IndicF5` base | Clone | 32 | `0.1119` | `0.9167` | `0.8358` | `0.7666` | `0.8166` | `0.8541` | 0 | — |
| LoRA run1 | Clone | 32 | `0.0898` | `0.9415` | `0.7860` | `0.7816` | `0.3022` | `0.6481` | 2 | — |
| LoRA run2 | Clone | 32 | `0.0917` | `0.9380` | `0.7902` | `0.7694` | `0.3250` | `0.5759` | 1 | — |
| `IndicF5` base | Style | 80 | `0.0758` | `0.9520` | `0.8849` | `0.6331` | `1.1398` | `0.6065` | 0 | — |
| LoRA run1 | Style | 80 | `0.0907` | `0.9435` | `0.8729` | `0.4150` | `0.2792` | `0.4344` | 0 | — |
| LoRA run2 | Style | 80 | `0.0976` | `0.9393` | `0.8763` | `0.3710` | `0.2518` | `0.4375` | 0 | — |

### Paired bootstrap deltas (5,000 resamples, Δ = arm − reference)

| Comparison | Split | CER Δ [95% CI] | Spk Cos Δ [95% CI] | Notes |
| --- | --- | :---: | :---: | --- |
| run1 − base | All | `+0.0043 [-0.0109, +0.0198]` n.s. | `−0.0228 [-0.0325, −0.0135]` worse | F0 SD `−0.1515`, F0 Mean `−0.7616`, Energy `−0.1818`, rate `−0.0773` |
| run1 − base | Clone | `−0.0221 [-0.0637, +0.0177]` n.s. | `−0.0497 [-0.0703, −0.0304]` worse | clone quality not established |
| run1 − base | Style | `+0.0149 [+0.0047, +0.0291]` worse | `−0.0121 [-0.0221, −0.0024]` worse | |
| run1 − `t0.4` tagged | All | `−0.0019 [-0.0146, +0.0111]` n.s. | `−0.0040 [-0.0080, −0.0001]` tiny worse | F0/energy/rate neutral; no material win |
| run2 − base | All | `+0.0098 [-0.0093, +0.0310]` n.s. | `−0.0192 [-0.0290, −0.0096]` worse | F0 SD `−0.1864`, F0 Mean `−0.7747`, Energy `−0.2002`, rate `−0.0824` |
| run2 − base | Clone | `−0.0202 [-0.0592, +0.0175]` n.s. | `−0.0456 [-0.0670, −0.0254]` worse | |
| run2 − base | Style | `+0.0218 [+0.0024, +0.0467]` worse | `−0.0087 [-0.0190, +0.0013]` n.s. | |
| run2 − run1 | All | `+0.0055 [-0.0110, +0.0235]` n.s. | `+0.0036 [+0.0003, +0.0070]` tiny better | otherwise neutral; run1 remains best LoRA on CER |

Per-style CER for LoRA is worse than base on nearly every category; the largest regressions for
run2 are `CONV` (`0.048 → 0.148`) and `WIKI` (`0.087 → 0.134`), while `DISGUST` improves
(`0.199 → 0.163`). No single LoRA adapter is a clear win.

### Honest interpretation

- More capacity/epochs did not help: run2 (384 cap, 2 epochs, 2.1× training compute vs run1)
  is slightly worse on all-112 CER than run1 and only `+0.0036` speaker cosine.
- LoRA training on ~4 h / ~2.3k utterance Malayalam Rasa rows improves prosody deviation
  metrics (lower F0/energy deviation vs reference) and rate on clones, but degrades CER on
  styles and speaker cosine across the board. The base `Indic-Mio` prior is strong and the
  adapter is likely overfitting a narrow corpus; the Rasa **test** shards used for training
  do not transfer to the held-out probe distribution.
- Both adapters were evaluated only on 112 Malayalam probes; no 23-language spot-check was
  run after LoRA, so cross-lingual retention is unknown.
- Blind listening kits (no ratings yet; audio local-only/gitignored): [`listening/README.md`](listening/README.md)
  - `listening/base_vs_lora_run1/` — 112 items, `IndicF5` base vs LoRA run1.
  - `listening/base_vs_best_of_4_available/` — 63 items (16 clone, 47 style), base vs Best-of-4
    selected where the selected audio is local (`lora_r1` 26 + `lora_r2` 37); the other 49 probes
    selected `t04_tagged`/`t08_baseline`, whose audio was not downloaded before the runtime reset.
  - Kits have no reference or target-real audio (gated source clips not in repo); rate naturalness,
    emotion/style, intelligibility and preference from A/B only. Answer key withheld; blank CSV.
- Local-only binary/audio manifest + SHA-256s: [`ARTIFACTS.md`](ARTIFACTS.md).

## 4. LoRA candidates as Best-of-N rerank pool (Best-of-4)

Running [`eval_indic_mio/best_of_n_select.py`](../../eval_indic_mio/best_of_n_select.py) with
pool `{lora_r1, lora_r2, t04_tagged, t08_baseline}` gives a deployable selection result
(uses target text ASR CER, reference speaker cosine, audio health; never target real audio):
[`best_of_4/BEST_OF_N_REPORT.md`](best_of_4/BEST_OF_N_REPORT.md).

- Balanced selection counts: `lora_r1` 26, `lora_r2` 37, `t04_tagged` 21, `t08_baseline` 28;
  mean candidate-pool synthesis time `28.62 s/probe` (4× single-candidate cost).
- **All 112:** CER **`0.0712`**, Char-Sim `0.9540`, Spk Cos `0.8616`, F0 SD `0.4682 st`,
  F0 Mean `0.2856 st`, Energy SD `0.5037 dB`, 1 clipped.
- **Clone (n=32):** CER **`0.0719`**, Spk Cos `0.8013`, top-1 `12/32` (base `14/32`).
- Vs best-of-2 (`0.0818` CER): all CER `−0.0106 [-0.0166, −0.0054]` significant, speaker cos
  `+0.0046 [+0.0025, +0.0067]` significant; clone CER `−0.0033` n.s.
- Vs `IndicF5` base: all CER `−0.0149 [-0.0284, −0.0028]` significant; clone CER
  `−0.0400 [-0.0787, −0.0042]` significant; but speaker cos all `−0.0093 [-0.0186, −0.0005]`
  and clone `−0.0344 [-0.0552, −0.0156]` remain below base; top-1 below base.
- **Takeaway:** LoRA adapters do not win alone, but add useful candidate diversity to rerank,
  improving intelligibility past Best-of-2 at 4× generation cost. Still not a substitute for
  a native-listener pass and not a speaker-faithfulness win.

## 5. Base-in-pool Pareto-guarded rerank (system-level win over base)

What if the serving base model is itself a selectable candidate? Running
[`eval_indic_mio/best_of_n_select.py`](../../eval_indic_mio/best_of_n_select.py) with
`--include-base-in-pool --policies balanced,min_cer,max_spk,pareto --deployed-policy pareto
--guard-clone-base` over pool `{base, lora_r1, lora_r2, t04_tagged, t08_baseline}` gives
[`best_of_5_pareto_guarded/BEST_OF_N_REPORT.md`](best_of_5_pareto_guarded/BEST_OF_N_REPORT.md).

Policy: on clone probes keep `base` (clone guard). On style probes keep `base` unless a candidate
has **strictly lower ASR CER and strictly higher reference-speaker cosine** than `base`; among such
dominators pick the best balanced score. Selection still uses only target text, reference audio,
and audio health (never target-real audio).

- Selection counts: `base` 96 (32 clone + 64 style), `lora_r2` 9, `t04_tagged` 3,
  `t08_baseline` 3, `lora_r1` 1 — 16/112 probes swap, all style.
- **All 112:** CER **`0.0804`** (base `0.0861`, Δ `−0.0057 [-0.0115, −0.0019]`), Char-Sim
  `0.9453`, Spk Cos `0.8743` (base `0.8709`, Δ `+0.0034 [+0.0017, +0.0054]`), F0 SD `0.6237 st`,
  F0 Mean `0.8940 st`, Energy SD `0.6643 dB`, 0 clipped.
- **Target-real speaker fidelity (not used for selection):** `0.8458` vs base `0.8481`,
  Δ `−0.0023 [-0.0051, +0.0001]` n.s.; clone top-1 `14/32` tied with base (clone probes are
  identical because of the clone guard); clone CER/spk identical to base.
- **Style (n=80):** CER `0.0678` vs `0.0758` (Δ `−0.0080 [-0.0161, −0.0027]`), Spk Cos `0.8897`
  vs `0.8849` (Δ `+0.0047 [+0.0024, +0.0075]`), target-real `0.8779` vs `0.8811` n.s.
  (`−0.0032 [-0.0071, +0.0002]`).
- **Cost:** full 5-candidate pool `39.79 s/probe`; with clone guard, clone probes generate only
  base, so effective mean `33.08 s/probe` measured by keeping base-only timing on clone probes (vs base `11.17 s`).
- **Cheap alternative:** pool `{base, t04_tagged}` only with the same Pareto gate + clone guard:
  6/112 style swaps, all CER `0.0847`, Spk Cos `0.8721`, target-real Δ `−0.0002
  [-0.0014, +0.0008]` n.s., top-1 `14/32`, `17.93 s/probe` (≈ `16.26 s` effective with guard).
  Needs no LoRA adapters; gains are much smaller.
- **Caveats:** this is a rerank/system-level win over the base checkpoint, **not** evidence that
  fine-tuning alone improved the model. The Pareto gate and clone guard were chosen after
  inspecting these same 112 probes, so treat the policy comparison as exploratory until confirmed
  on fresh held-out probes and a native-listener pass. In the committed report, `balanced`,
  `min_cer`, and `max_spk` rows are also clone-guarded (the flag applies to every policy):
  clone-guarded `balanced` gets all CER `0.0831`, ref-spk `0.8832`, target-real `0.8442`, top-1
  `14/32`. Earlier unguarded pool-of-5 exploration (no clone guard, not committed) reached CER
  `0.0685`, ref-spk `0.8831`, but target-real fell significantly (`−0.0097
  [-0.0163, −0.0035]`) and clone top-1 dropped to `12/32`; unguarded is not recommended as a
  clone-faithful serving policy.
- Blind kit for the locally available 10/16 swaps:
  [`listening/base_vs_pareto_guarded_swaps/`](listening/base_vs_pareto_guarded_swaps/)
  (all style; `lora_r1` 1 + `lora_r2` 9; the 6 `t04`/`t08` swaps lack local WAVs).

## 6. Exact rerun recipe (fresh Colab T4)

```bash
cd /content
python -u indic_mio_prepare_data.py \
  --probes /content/indic-mio-eval/probes_local.json \
  --out-dir /content/indic-mio-train

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -u indic_mio_lora_sft.py \
  --out-dir /content/indic-mio-train/run1 --epochs 1 --batch-size 4 --grad-accum 2 \
  --lr 2e-4 --warmup-steps 30 --emotion-repeat 2 --log-every 10 --save-epochs 1 \
  --grad-checkpointing off --amp bf16 --max-total-tokens 320

# Run 2 variant: --epochs 2 --max-total-tokens 384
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

Operational notes for reruns:
- `run_indic_mio.py` must call `merge_and_unload()` after loading the PEFT adapter (already
  patched); unmerged PEFT was ~4× slower per probe.
- Install `nvidia-cublas-cu12 nvidia-cudnn-cu12` and prepend all
  `nvidia/*/lib` directories to `LD_LIBRARY_PATH` before grading; otherwise CTranslate2 fails
  with `RuntimeError: Library libcublas.so.12 is not found`.
- Check `proc.poll()` / `trainer_state.json`, not `os.kill(pid, 0)`, when watching subprocesses.
- Zip and download `best/`, reports, and generated WAVs as each stage finishes; do not wait
  for the ~4 h 20 min Colab expiry.
- Rotate/revoke any HF token pasted in chat; prefer Colab Secrets and keep tokens out of
  notebook cells. The temporary sync gist and Colab notebook token cell were removed after
  this run.

## 7. Files

- Training/eval reports and per-probe metrics:
  `run1/eval_best/{SHOOTOUT_REPORT.md,shootout_summary.json,shootout_paired_bootstrap.json,shootout_results.json,run_meta.json}`,
  same layout under `run2/eval_best/`; 112 WAVs each under `outputs/indic_mio/`.
- Adapter bundles (binary, local only): `run1/indic_mio_run1_bundle.zip`,
  `run2/indic_mio_run2_bundle.zip`; extracted `run1/best/`, `run2/best/`.
- Best-of-4 rerank: [`best_of_4/BEST_OF_N_REPORT.md`](best_of_4/BEST_OF_N_REPORT.md) plus
  JSON summaries/bootstrap/selection/results.
- Base-in-pool Pareto-guarded rerank:
  [`best_of_5_pareto_guarded/BEST_OF_N_REPORT.md`](best_of_5_pareto_guarded/BEST_OF_N_REPORT.md)
  plus JSON summaries/bootstrap/selection/results; listening kit for 10 local swaps:
  [`listening/base_vs_pareto_guarded_swaps/`](listening/base_vs_pareto_guarded_swaps/).
- Scripts: [`train/indic_mio_prepare_data.py`](../indic_mio_prepare_data.py),
  [`train/indic_mio_lora_sft.py`](../indic_mio_lora_sft.py),
  [`eval_indic_mio/run_indic_mio.py`](../../eval_indic_mio/run_indic_mio.py),
  [`eval_indic_mio/grade_shootout.py`](../../eval_indic_mio/grade_shootout.py),
  [`eval_indic_mio/best_of_n_select.py`](../../eval_indic_mio/best_of_n_select.py).
