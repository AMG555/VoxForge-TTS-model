# IndicF5 × VoxForge zero-shot pilot

Local reproduction harness for testing the live VoxForge neural sidecar
(`scripts/neural_sidecar.py`) with IndicF5 on CPU. Everything here is pilot
scaffolding; no VoxForge repo files are modified.

## What ran

- Sidecar: `C:\Windows\Temp\opencode\voxforge-repo\scripts\neural_sidecar.py`
  launched through `run_sidecar_soundfile_shim.py` on port **9011**.
- Model: `models/indicf5-base` (public mirror `Aditya02/IndicF5`, revision
  `2e5d2a01831de19cad0255fb4ce89e0fcd2c377e`), `model.safetensors` 1,402,789,408
  bytes, SHA-256 `ba7f3671180fb7784e24bd1dafc96e729a38ce02e7f6d3877cdef32525a1865c`.
- Vocos: pinned `charactr/vocos-mel-24khz` snapshot
  `0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21` from the sidecar's cache.
- Device: CPU (`torch 2.15.0+cpu`), 6 threads; no CUDA available.

## Why port 9011 and the soundfile shim

- Port 9000 was already held by the installed VoxForge OmniVoice sidecar
  (`%APPDATA%\VoxForge\scripts\neural_sidecar.py --port 9000`). Port 9011 was
  used to avoid mixing backends.
- `torchaudio.load()` in torchaudio 2.11+ delegates to TorchCodec, which needs
  shared FFmpeg libraries. This machine only has a static `C:\ffmpeg\bin\ffmpeg.exe`,
  so the sidecar returned HTTP 500 `TorchCodec is required`.
  `run_sidecar_soundfile_shim.py` replaces `torchaudio.load` with a soundfile
  loader before running the unmodified sidecar.

## Data

- **Rasa** (`ai4bharat/Rasa`, gated CC-BY-4.0): accessed with the temporary
  read-only HF account. Only the Malayalam test shard
  (`data/rasa/Malayalam/test-00000-of-00007.parquet`, 242,576,080 bytes) was
  downloaded to disk. The other ten languages' short native references and
  held-out target sentences were fetched through the authenticated
  HuggingFace datasets-server rows API, avoiding multi-hundred-MB shards.
- **Native refs/targets**: `pilot/refs/native/manifest.json` (11 languages,
  one HAPPY/CONV reference each, held-out target sentence 28-55 chars).
- **Malayalam style refs**: `pilot/refs/manifest.json` (from the local Rasa
  Malayalam parquet; HAPPY/ANGER/SAD/WIKI/CONV/DISGUST/FEAR/SURPRISE).

## Commands

```powershell
# 1. Start sidecar (port 9011)
$env:VOXFORGE_ALLOW_INDICF5_REMOTE_CODE='1'
$env:INDICF5_MODEL='D:\PROJECTS\AI_BASED_PROJECTS\VoxForge-FineTuned-Model\models\indicf5-base'
$env:VOXFORGE_SIDECAR_DEVICE='cpu'
python pilot\run_sidecar_soundfile_shim.py --backend indicf5 --port 9011

# 2. Smoke synthesis (PAN prompt -> Hindi)
python pilot\run_indicf5_pilot.py --url http://127.0.0.1:9011 `
  --ref-audio models\indicf5-base\prompts\PAN_F_HAPPY_00001.wav `
  --ref-transcript "<Punjabi prompt transcript>" `
  --text "<Hindi sample text>" --language hi `
  --out pilot\out\smoke_hi.wav --result-json pilot\out\smoke_hi.json

# 3. Native Rasa reference fetch (datasets-server rows API)
python pilot\fetch_rasa_native_refs.py
python pilot\refine_targets.py

# 4. 11-language coverage + Malayalam style probe (resume-safe)
python pilot\run_pilot_batch.py

# 5. Grade outputs (Whisper small + Resemblyzer + prosody)
python pilot\grade_pilot.py

# 6. Regrade Malayalam with VoxForge's Vegam Malayalam ASR
#    (after downloading smcproject/vegam-whisper-medium-ml-int8 into
#     models\vegam-whisper-medium-ml-int8 with tokenizer.json copied from a
#     cached faster-whisper snapshot)
python pilot\grade_malayalam_vegam.py

# 7. Render markdown report
python pilot\make_pilot_report.py
```

Latest results are in `pilot/PILOT_REPORT.md` and `pilot/out/pilot_summary.md`.

## Notes

- IndicF5 in this sidecar hardcodes `nfe_step=32`; the request `num_step` field
  does not change IndicF5 sampling. Expect roughly 4-5 minutes per 3-6 s clip
  on 6 CPU threads.
- ASR grading uses `faster-whisper` `small` with numpy audio input (av 19 is
  incompatible with faster-whisper's path decoder `metadata_errors=`).
- Whisper `small` may write low-resource Indic languages in another Indic
  script (for example Assamese in Devanagari). The grader therefore reports
  script-exact similarity and, when scripts differ, IAST phonetic similarity.
- Whisper `small` is unreliable for Malayalam (it writes Devanagari or
  hallucinates). `grade_malayalam_vegam.py` regrades all four Malayalam clips
  with VoxForge's fine-tuned `smcproject/vegam-whisper-medium-ml-int8`, which
  transcribes them exactly.
- Dialect/regional accent cannot be graded from Rasa: Rasa has only
  language/gender/style metadata and two voices per language. District-level
  testing needs IndicVoices or Vaani slices.
