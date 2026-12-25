# IndicF5 × VoxForge zero-shot pilot report

*24 December 2026. Local CPU reproduction against the live VoxForge neural
sidecar. Raw per-clip metrics: `pilot/out/grade_report.json`. Rendered tables:
`pilot/out/pilot_summary.md`.*

## 1. Verdict

- **Sidecar integration works.** Unmodified live `scripts/neural_sidecar.py`
  loaded the local IndicF5 checkpoint via `INDICF5_MODEL`, reported
  `backend=indicf5`, `cloning_capable=true`, `languages_supported=11`, and
  produced 24 kHz mono WAVs for all 15 requests (HTTP 200).
- **Zero-shot coverage is real for all 11 IndicF5 languages.** Every output is
  non-silent, unclipped, 1.98-3.69 s long, and has a speaker embedding closer to
  its own reference than to most other references: cosine **0.784-0.909**
  (mean **0.843**), own reference ranked first among the 11 references for
  **10/11** outputs. Telugu ranked second, just behind Tamil (margin 0.055).
- **Intelligibility is good but ASR-dependent.** Malayalam (coverage + three
  styles) transcribes **exactly** (script similarity 1.000, CER 0.000) with
  VoxForge's fine-tuned Malayalam ASR (`smcproject/vegam-whisper-medium-ml-int8`).
  The other ten languages score **0.659-0.885** on script/IAST-phonetic
  similarity with Whisper `small` (CER 0.129-0.459). Those ASR transcripts are
  visibly phonetic matches, but Whisper `small` mis-scripts several low-resource
  languages, so these numbers are directional, not a human listening pass.
- **Expressive style control is NOT established.** All four Malayalam style
  clips (CONV/HAPPY/ANGER/SAD) are intelligible and clone the female reference
  timbre, but acoustic prosody tracks the style references inconsistently:
  F0-median Spearman **0.20**, F0-spread **0.74**, RMS-spread **-0.80** across
  only four points; durations vary only 2.05-2.32 s. Treat the style probe as a
  smoke test needing fine-tuning plus listener/classifier evaluation.
- **Dialect/regional accent was not graded.** Rasa has no district/state labels.
- **CPU cost:** 160-490 s per short clip (32 NFE steps, 6 CPU threads). Fine-tune
  and full evaluation need a GPU runtime such as Colab T4.

## 2. Setup

- Repo: `amg555/voxforge` v0.14.2, commit `7091fc8`, cloned to
  `C:\Windows\Temp\opencode\voxforge-repo`; no repo files modified.
- Sidecar: `pilot/run_sidecar_soundfile_shim.py` (soundfile-backed
  `torchaudio.load` shim for missing shared FFmpeg DLLs), ports 9011 and 9012.
  Port 9000 belonged to the installed VoxForge OmniVoice sidecar and was left
  untouched.
- Model: local `models/indicf5-base` from `Aditya02/IndicF5` revision
  `2e5d2a01831de19cad0255fb4ce89e0fcd2c377e`; `model.safetensors` 1,402,789,408
  bytes, SHA-256 `ba7f3671180fb7784e24bd1dafc96e729a38ce02e7f6d3877cdef32525a1865c`.
  Vocos pinned `charactr/vocos-mel-24khz` revision
  `0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21`.
- Runtime: Windows, Python 3.13, `torch 2.15.0+cpu`, AMD Ryzen 5 4600H (12
  logical CPUs); IndicF5 sidecar uses 6 threads.
- Data: `ai4bharat/Rasa` test rows fetched via authenticated datasets-server
  rows API, plus one local Malayalam parquet shard for style prompts. Native
  reference manifest: `pilot/refs/native/manifest.json`; Malayalam style
  manifest: `pilot/refs/manifest.json`.
- Grading models:
  - `faster-whisper` `small`, int8 CPU, for the ten non-Malayalam languages.
  - `smcproject/vegam-whisper-medium-ml-int8` (VoxForge's Malayalam ASR
    default, 784,900,980-byte `model.bin`) for Malayalam.
  - `resemblyzer` `VoiceEncoder` on CPU for speaker embeddings.
  - `librosa.pyin` for F0/RMS prosody; `indic-transliteration` for IAST
    phonetic scoring when scripts differ.

## 3. Smoke test (PAN female Punjabi prompt → Hindi text)

- Output: `pilot/out/smoke_hi.wav` (5.917 s, 24 kHz mono, peak -1.0 dBFS,
  RMS -18.82 dBFS, 0 clipped samples, elapsed 490.39 s).
- Expected Hindi: `नमस्ते! संगीत की तरह जीवन भी खूबसूरत होता है, बस इसे सही ताल में जीना आना चाहिए.`
- Whisper `small` (forced `hi`): `नमस्ते, संगीट की तरह जीवन भी खुबसुरत होता है, बस इसे सही ताल में जीना आना चाहीए.`
  - Script similarity **0.934**, CER **0.066** (minor spelling variants only).
- Speaker cosine to own PAN reference: **0.8587** (other tested references:
  MAR 0.7081, ML_HAPPY 0.6536, ML_ANGER 0.6306; PAN-MAR ref-pair baseline 0.8012).
- Prosody: output F0 median 240.50 Hz / SD 3.23 st vs reference 218.63 Hz / 3.58 st.

## 4. 11-language coverage

One native Rasa reference per language (mostly HAPPY; Malayalam CONV) and one
held-out target sentence. Full per-language ASR transcripts and prosody are in
`pilot/out/pilot_summary.md` and `pilot/out/grade_report.json`.

| Language | Ref style/gender | Out s | ASR score | CER | Speaker cos own | Pool rank | Pool margin |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Assamese | HAPPY/M | 2.92 | 0.750 phon/auto | 0.286 | 0.867 | 1 | 0.172 |
| Bengali | HAPPY/M | 2.60 | 0.769 phon/forced | 0.274 | 0.828 | 1 | 0.061 |
| Gujarati | HAPPY/M | 3.13 | 0.857 phon/forced | 0.215 | 0.909 | 1 | 0.172 |
| Hindi | HAPPY/M | 3.04 | 0.885 script/forced | 0.129 | 0.864 | 1 | 0.071 |
| Kannada | HAPPY/F | 2.73 | 0.809 phon/forced | 0.217 | 0.852 | 1 | 0.181 |
| Malayalam | CONV/F | 2.05 | 1.000 script/vegam | 0.000 | 0.824 | 1 | 0.167 |
| Marathi | HAPPY/M | 2.54 | 0.676 script/forced | 0.459 | 0.808 | 1 | 0.057 |
| Odia | HAPPY/F | 3.69 | 0.659 phon/auto | 0.413 | 0.810 | 1 | 0.042 |
| Punjabi | HAPPY/M | 3.64 | 0.853 phon/auto | 0.212 | 0.868 | 1 | 0.149 |
| Tamil | HAPPY/F | 1.98 | 0.765 script/forced | 0.342 | 0.855 | 1 | 0.172 |
| Telugu | HAPPY/F | 2.85 | 0.685 phon/forced | 0.370 | 0.784 | 2 | 0.055 |

**Summary:** ASR score mean **0.792**, min **0.659**, max **1.000**; CER mean
**0.265**, min **0.000**, max **0.459**. Speaker cosine own-reference mean
**0.843**, min **0.784**, max **0.909**. Own-reference retrieval top-1 **10/11**;
mean top-1 margin **0.118**.

Output artifacts: `pilot/out/cov_<language>.wav` and `.json` (Assamese, Bengali,
Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu).
Elapsed per clip ranged 160.48-382.97 s on CPU.

### ASR caveats

- Whisper `small` has no Odia language code (`or`), so Odia uses auto-detect,
  which returned Nepali (`ne`) written in Devanagari; phonetic score still 0.659.
- Assamese forced output was Devanagari; auto-detect guessed Bengali. The
  phonetic transcript matches the expected Assamese phrase (0.750).
- Malayalam Whisper-small output was garbage (Devanagari/Latin/Gurmukhi
  hallucinations), matching the repo's own warning. Vegam Malayalam ASR fixed
  it: all four Malayalam clips are exact matches (1.000 / CER 0.000).
- Raw forced/auto Whisper-small runs are preserved in `grade_report.json`
  alongside the Vegam result.

## 5. Malayalam style probe

Same held-out Malayalam target sentence (`ശരി. പാക്കേജിൽ ഞങ്ങൾക്ക് കിഴിവ് ലഭിക്കുമോ?`)
synthesized from CONV, HAPPY, ANGER and SAD references.

| Style | Ref clip | Out s | ASR (Vegam) | Speaker cos own | F0 out/ref Hz | F0 SD out/ref st | RMS SD out/ref dB |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| CONV | malayalam_ref.wav | 2.05 | 1.000 | 0.824 | 275.46/232.98 | 1.14/2.97 | 4.69/5.44 |
| HAPPY | ml_happy_MAL_F_HAPPY_00385.wav | 2.10 | 1.000 | 0.886 | 258.50/249.70 | 2.21/3.02 | 4.99/4.61 |
| ANGER | ml_anger_MAL_F_ANGER_00545.wav | 2.32 | 1.000 | 0.910 | 245.41/260.00 | 2.76/3.02 | 5.26/5.20 |
| SAD | ml_sad_MAL_F_SAD_00023.wav | 2.21 | 1.000 | 0.802 | 226.34/217.37 | 1.49/2.58 | 4.96/5.26 |

Interpretation:

- **Intelligibility passes** for all four styles (exact Malayalam ASR).
- **Identity/timbre** stays in the same Rasa female speaker cluster (own-ref
  cosine 0.802-0.910). Caveat: Rasa has only two voices per language, so these
  four female references are the same speaker profile; high cross-style
  similarity is expected and is **not** speaker-ID or style classification.
- **Acoustic style retention is mixed/weak.** Across four references, ref→output
  Spearman correlations: F0 median **0.200**, F0 SD **0.738**, RMS SD **-0.800**.
  Evidence is too thin to claim expressive control; it needs a larger style set,
  a trained emotion/style classifier or native listener panel, and fine-tuning.

## 6. Issues hit and resolutions

- `torchaudio.load` failed with `TorchCodec is required` because only a static
  FFmpeg exists on this PC. Resolved without editing VoxForge via
  `pilot/run_sidecar_soundfile_shim.py`.
- `faster-whisper` path input failed on `av` API `metadata_errors`; grader
  decodes WAV to 16 kHz numpy and passes waveform arrays.
- Whisper `small` script mismatch on low-resource languages; grader reports
  script-exact similarity and IAST phonetic similarity, and Malayalam switched
  to Vegam ASR.
- Malayalam chillu letters (`ൽ ൻ ർ ൾ ൺ`) were not handled by
  `indic-transliteration`; grader maps them to consonant+virama before IAST.
- HF single-stream download stalled (~0.3 MB/s); Vegam model fetched with a
  4-worker ranged downloader (`pilot/download_vegam_parallel.py`).

## 7. Remaining gaps / release gates

1. **Dialect and regional accent:** not measured. Rasa lacks district labels
   and has two voices/language. Need an IndicVoices or Vaani district/state
   slice manifest and native-listener/regional evaluation.
2. **Fine-tuned model:** this pilot evaluates the base IndicF5 zero-shot
   checkpoint, not a VoxForge fine-tune. No TTS training has run yet.
3. **IndicF5 weight license:** upstream `AI4Bharat/IndicF5` is gated MIT;
   the `Aditya02/IndicF5` mirror license is unverified. VoxForge correctly gates
   it as restricted/unknown. Resolve provenance with AI4Bharat before releasing
   fine-tuned weights.
4. **Coverage beyond 11 languages:** IndicF5 covers 11; Piper CPU/non-clone
   track is still needed for the remaining scheduled languages and 22-language
   coverage. OmniVoice stays non-commercial R&D only (CC-BY-NC weights).
5. **Temporary HF token:** token pasted in chat should be revoked/rotated after
   pilot use; uploads only from the real account.
6. **Native listening:** no human listening panel or spectrogram review was
   done. Audio files are in `pilot/out/` for listening.

## 8. Reproduce

See `pilot/README.md`. Key commands:

```powershell
python pilot\run_pilot_batch.py            # synthesis, resume-safe
python pilot\grade_pilot.py                 # Whisper small + Resemblyzer + prosody
python pilot\grade_malayalam_vegam.py       # Vegam Malayalam ASR regrade
python pilot\make_pilot_report.py           # markdown tables
```
