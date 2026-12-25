# Blind A/B Listening Kits (Malayalam) — No Listener Ratings Yet

These kits implement the missing native-listener check for the `Indic-Mio` LoRA experiments.
They contain **zero human ratings so far**; `ab_rating_sheet.csv` is blank and must be filled by
a native Malayalam listener (preferably 2+ listeners) before making any naturalness/emotion claim.

**Do not open `ab_answer_key.json` before completing ratings.** A/B order is randomized per item
with a deterministic salt; the public HTML/manifest never reveal model labels.

## Kits

| Kit | Directory | Items | Arms | Audio locally |
| --- | --- | ---: | --- | --- |
| Base vs LoRA run1 | [`base_vs_lora_run1/`](base_vs_lora_run1/) | 112 (32 clone, 80 style) | `IndicF5` base vs `Indic-Mio` LoRA run1 | 224 WAVs (`wav/`), ~51.6 MB, **gitignored** |
| Base vs Best-of-4 selected (available subset) | [`base_vs_best_of_4_available/`](base_vs_best_of_4_available/) | 63 (16 clone, 47 style) | `IndicF5` base vs the candidate chosen by `Best-of-4 balanced` | 126 WAVs (`wav/`), ~29.1 MB, **gitignored** |

Limitations:
- **Best-of-4 kit is 63/112, not full coverage.** Best-of-4 balanced picked `lora_r1` on 26 probes
  and `lora_r2` on 37 probes; those 63 selected WAVs are local. The other 49 probes selected
  `t04_tagged` (21) or `t08_baseline` (28), whose generated WAVs were not downloaded before the
  Colab runtime reset. Missing coverage is recorded in
  [`base_vs_best_of_4_available/build_report.json`](base_vs_best_of_4_available/build_report.json).
- **No reference or target-real clips** are included locally (gated Rasa/IndicVoices-R source audio
  is not stored in the repo). Listeners should rate naturalness, emotion/style match, intelligibility
  and overall preference from A/B; leave speaker-similarity columns blank. If reference clips are
  available, rebuild with `--refs-dir` and `--target-real-dir` to add those players.
- Generated WAVs are **not committed** (`*.wav` in `.gitignore`), consistent with the repo's
  no-audio-redistribution policy. Manifests, HTML, blank CSV, answer key, build reports and this
  README are committed. On a clean clone, materialize WAVs by running the build commands below
  from the artifact folder, or copy the local `wav/` directories over.

## How to run a listener session

1. Open `ab_listen.html` in a browser (all players are local files; no server needed).
2. Fill `ab_rating_sheet.csv` (1–5 scales; `preferred (A/B/tie)`); keep one copy per listener.
3. After all ratings are complete, analyze:

```bash
python eval_indic_mio/analyze_ab_ratings.py \
  --ab-dir train/indic_mio_lora/listening/base_vs_best_of_4_available \
  --out train/indic_mio_lora/listening/base_vs_best_of_4_available/ANALYSIS.md \
  --json-out train/indic_mio_lora/listening/base_vs_best_of_4_available/analysis.json
```

The analyzer maps A/B scores through `ab_answer_key.json`, reports tag means, paired bootstrap
CIs, preference win/tie counts, per-kind breakdowns, and skips blank ratings explicitly.

## Rebuild commands (repo root)

```bash
python eval_indic_mio/make_ab_sheet.py \
  --probes train/stage_ab_expanded_evidence/current_run/eval/probes.json \
  --arm-a "base=train/stage_ab_expanded_evidence/current_run/eval/outputs/base" \
  --arm-b "lora_run1=train/indic_mio_lora/run1/eval_best/outputs/indic_mio" \
  --out-dir train/indic_mio_lora/listening/base_vs_lora_run1 --force \
  --title "VoxForge Malayalam blind A/B: IndicF5 base vs Indic-Mio LoRA run1" \
  --salt voxforge-ml-lora-run1-ab

python eval_indic_mio/make_ab_sheet.py \
  --probes train/stage_ab_expanded_evidence/current_run/eval/probes.json \
  --arm-a "base=train/stage_ab_expanded_evidence/current_run/eval/outputs/base" \
  --selection-json train/indic_mio_lora/best_of_4/best_of_n_selection.json \
  --candidate "lora_r1=train/indic_mio_lora/run1/eval_best/outputs/indic_mio" \
  --candidate "lora_r2=train/indic_mio_lora/run2/eval_best/outputs/indic_mio" \
  --b-label best_of_4_selected_available \
  --out-dir train/indic_mio_lora/listening/base_vs_best_of_4_available --force \
  --title "VoxForge Malayalam blind A/B: IndicF5 base vs Best-of-4 selected (63-probe local subset)" \
  --salt voxforge-ml-best-of-4-ab
```

## Verification done locally

- Both kits: manifest/key/CSV/build-report item counts match; every HTML audio `src` exists,
  is > 1 KB, and has a RIFF/WAVE header; A/B WAV SHA-256 matches the arm named in the answer key.
- Swap balance: kit 1 has 56/112 swapped (`lora_run1` is A on 56), kit 2 has 28/63 swapped.
- Public manifest/HTML contain no arm-label leaks; answer key is not embedded in HTML.
- Opened both `ab_listen.html` pages in the in-app browser: cards/audio counts match (kit 1: 112/224,
  kit 2: 63/126), each player is labelled `A`/`B`, and the first WAV in each kit fires
  `loadedmetadata` with a non-zero duration (kit 1: 5.92 s, kit 2: 8.029 s; no media error).
- `analyze_ab_ratings.py` smoke-tested on a synthetic filled copy (not the real blank sheet) in
  the temp directory; scores and preference counts computed correctly.
