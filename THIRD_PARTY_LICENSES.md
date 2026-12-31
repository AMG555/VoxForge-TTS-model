# Third-Party Licenses & Attribution

This repository contains **scripts, manifests, evaluation code, and experiment logs only**.
No model weights, dataset shards, or audio files are redistributed here.

Users who download upstream models or datasets must accept the relevant gated
terms on Hugging Face and comply with every upstream license below.

## Base Model & Inference Dependencies

| Asset | Source | License / Status | Notes |
| --- | --- | --- | --- |
| IndicF5 (official upstream) | [`AI4Bharat/IndicF5`](https://huggingface.co/AI4Bharat/IndicF5) (rev `fb652a96...`) & [`ai4bharat/IndicF5`](https://github.com/ai4bharat/IndicF5) (commit `13f7c4d627cc10111aea8fe9c0039462cacacdc7`) | MIT per model card (gated-auto on Hugging Face) | Confirm exact weight provenance/license chain with AI4Bharat before releasing any fine-tuned checkpoint. |
| IndicF5 mirror (pilot only) | `Aditya02/IndicF5` (rev `2e5d2a01831de19cad0255fb4ce89e0fcd2c377e`) | Unverified / restricted | Used strictly for local CPU pilot smoke tests; **not cleared** for releasing derived weights. |
| Vocos 24 kHz vocoder | [`charactr/vocos-mel-24khz`](https://huggingface.co/charactr/vocos-mel-24khz) (rev `0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21`) | MIT | Pinned revision loaded by the VoxForge IndicF5 sidecar. |
| Vegam Malayalam ASR | [`smcproject/vegam-whisper-medium-ml-int8`](https://huggingface.co/smcproject/vegam-whisper-medium-ml-int8) | See upstream card | Used for Malayalam round-trip ASR evaluation. |
| IndicConformer ASR validation snapshot (standalone R&D only) | [`parismitaglobalsolutions/indicconformer-sherpa-onnx`](https://huggingface.co/parismitaglobalsolutions/indicconformer-sherpa-onnx) at rev `9721eb71...` (int8 ONNX conversion; card declares Apache-2.0); source per-language CTC models [`ai4bharat/indicconformer_stt_<lang>_hybrid_ctc_rnnt_large`](https://huggingface.co/ai4bharat) (gated-auto; cards declare MIT) | Source weights MIT per official cards; conversion snapshot Apache-2.0; `sherpa-onnx` Apache-2.0 | Used only by the non-pinned standalone ASR validation helper (`train/indicconformer_asr.py`). Official source repos are gated and were not downloaded; retain attribution. No ASR weights committed/uploaded; no release clearance implied. |
| VoxForge desktop studio & sidecar | [`AMG555/VoxForge`](https://github.com/AMG555/VoxForge) | AGPL-3.0 | Companion application that loads exported checkpoints through `scripts/neural_sidecar.py`. |

## Speech Datasets

| Dataset | Source | License | Attribution & Caveats |
| --- | --- | --- | --- |
| Rasa | [`ai4bharat/Rasa`](https://huggingface.co/datasets/ai4bharat/Rasa) (rev `632f55c7ac59`) | CC-BY-4.0 (gated) | Expressive styles across 22 Indian languages (2 voices/language). Attribution required. |
| IndicVoices-R | [`ai4bharat/indicvoices_r`](https://huggingface.co/datasets/ai4bharat/indicvoices_r) (rev `5f4495c91d50`) | CC-BY-4.0 (gated) | Multi-speaker read/extempore speech across 22 Indian languages. Attribution required. |
| IndicVoices | [`ai4bharat/IndicVoices`](https://huggingface.co/datasets/ai4bharat/IndicVoices) (rev `c96f9088f138`) | CC-BY-4.0 (gated) | District/state metadata used for evaluation prompt pools only. Attribution required. |
| Vaani | [`ARTPARK-IISc/Vaani`](https://huggingface.co/datasets/ARTPARK-IISc/Vaani) (rev `1beac5fa6a71`) | CC-BY-4.0 (gated) | Regional speech evaluation prompt pools only. Attribution required. |

Optional corpora mentioned in planning docs (LIMMITS / IndicTTS) carry IITM
terms rather than CC-BY-4.0 and are **not** used in any committed pipeline
manifest.

## Release decision (1 Jan 2027)

Current decision: **code + benchmark R&D release only; no VoxForge model/weights
release.** Base `AI4Bharat/IndicF5` remains the serving default; the completed v3
OmniVoice LoRA R&D run selected no candidate (`keep_base_rnd_only`).

| Asset | Release gate / decision |
| --- | --- |
| IndicF5 base (`MIT` per card, gated) | Serving default only. Written AI4Bharat confirmation of weight provenance and derivative-release terms is still pending; no IndicF5-derived checkpoint (v1/v2) is cleared for release. |
| OmniVoice weights (`CC-BY-NC`, Emilia-derived) | **Blocked.** Non-commercial license; no OmniVoice weights or derivatives (including LoRA adapters) will be released without permission or a clean replacement. R&D-only. |
| Higgs audio tokenizer (Boson Audio Higgs Audio 2 Community License) | **Blocked.** Bundled v3 dependency carries extra community-license constraints; no tokenizer/weights redistribution; a clean replacement is required for a permissive release path. |
| Routed ASR snapshots | Vegam Malayalam + Systran faster-whisper are MIT per upstream cards; Aksabar Odia is MIT with attribution required (SPRING Lab IIT Madras / SPRING-INX Odia CC BY 4.0, AI4Bharat IndicWhisper Odia/Kathbath, Mozilla Common Voice 27.0). Repo redistributes no ASR weights. |
| IndicConformer CTC int8 validation snapshot | Official AI4Bharat per-language CTC repos are gated-auto and card-licensed MIT; public conversion snapshot `parismitaglobalsolutions/indicconformer-sherpa-onnx@9721eb71...` card declares Apache-2.0; `sherpa-onnx` is Apache-2.0. Used for standalone R&D ASR validation only; no weights redistributed; retain attribution and do not treat as TTS weight clearance. |
| Datasets (Rasa, IndicVoices-R, IndicVoices, Vaani) | CC-BY-4.0, gated; attribution required. No audio or shards are committed or uploaded; derived audio stays local. |

**v4 pre-registration remains gated:** no v4 is pre-registered until a
clean-license base/tokenizer path is chosen and the ASR route is pinned/reviewed.
Standalone CPU real-audio evidence on 1 Jan 2027 validated all 11 probe languages
with the non-pinned IndicConformer CTC int8 helper (`train/indicconformer_asr_evidence.md`
/ `.json`; 0 errors, all 11 trusted), while the pinned v3 routed Whisper stack
still trusts only 4/11 languages (`hi`, `ml`, `or`, `ta`; `train/asr_runtime_evidence_cpu.md`).
The IndicConformer result is standalone R&D evidence only (not a pinned gate
pass, no candidate promotion, no v3 verdict change). Any non-releasable R&D-only
follow-up with OmniVoice/Higgs must be explicitly labeled R&D-only and cannot be
promoted or released as a VoxForge model.

## Responsible Voice Cloning

Only use reference audio from speakers who have explicitly consented or from
properly licensed datasets. Do not clone public figures or private individuals
without permission.
