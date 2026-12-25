# Indic-Mio Decoding & Emotion-Tag Sweep Report

## Full 112-Probe Comparison

| Model | n | CER ↓ | Char-Sim ↑ | Spk Cos ↑ | F0 SD dev ↓ | F0 Mean dev ↓ | Energy SD dev ↓ | Clipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IndicF5 base (All 112) | 112 | `0.0861` | `0.9419` | `0.8709` | `0.6712` | `1.0474` | `0.6772` | 0 |
| Indic-Mio t0.8 tagged (All 112) | 112 | `0.1018` | `0.9348` | `0.8497` | `0.4264` | `0.2708` | `0.5529` | 1 |
| Indic-Mio t0.4 tagged (All 112) | 112 | `0.0923` | `0.9403` | `0.8521` | `0.4585` | `0.2493` | `0.5178` | 1 |

## 48 Ekman-Emotion Style Probes (Tag & Temperature Isolation)

| Model | n | CER ↓ | Char-Sim ↑ | Spk Cos ↑ | F0 SD dev ↓ | F0 Mean dev ↓ | Energy SD dev ↓ | Clipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IndicF5 base | 48 | `0.0897` | `0.9442` | `0.8826` | `0.6465` | `1.1904` | `0.5783` | 0 |
| Indic-Mio t0.8 tagged | 48 | `0.1267` | `0.9229` | `0.8782` | `0.35` | `0.2779` | `0.46` | 0 |
| Indic-Mio t0.4 tagged | 48 | `0.1115` | `0.931` | `0.8769` | `0.3723` | `0.254` | `0.435` | 0 |
| Indic-Mio t0.4 untagged | 48 | `0.1273` | `0.9276` | `0.8654` | `0.4369` | `0.2792` | `0.4342` | 0 |
| Indic-Mio greedy tagged | 48 | `0.1458` | `0.9192` | `0.8773` | `0.3625` | `0.354` | `0.5481` | 0 |

## Per-Style Ekman CER (n=8 each)

| Style | base | t08_tagged | t04_tagged | t04_untagged_ekman | greedy_ekman |
| --- | ---: | ---: | ---: | ---: | ---: |
| ANGER | `0.0816` | `0.1792` | `0.1187` | `0.1715` | `0.1678` |
| DISGUST | `0.1993` | `0.1865` | `0.195` | `0.1481` | `0.1757` |
| FEAR | `0.0245` | `0.0841` | `0.0814` | `0.189` | `0.2487` |
| HAPPY | `0.0833` | `0.0876` | `0.0823` | `0.0812` | `0.0836` |
| SAD | `0.0578` | `0.0861` | `0.084` | `0.0749` | `0.0778` |
| SURPRISE | `0.0916` | `0.1368` | `0.1074` | `0.0988` | `0.1213` |

## 22-Language + English Directional ASR (faster-whisper-medium-cuda-int8)

| Code | Language | Status | CER ↓ | Char-Sim ↑ | Hypothesis |
| :---: | --- | --- | ---: | ---: | --- |
| `as` | Assamese | graded | 1.1667 | 0.0 | Namaskar! Azi Batur Bahut Dhuniya! |
| `bn` | Bengali | graded | 1.0 | 0.0 | नमश्कार। आजकेर अबुहावा खुप सुंदूर। |
| `brx` | Bodo | unsupported_by_whisper | None | None | — |
| `doi` | Dogri | unsupported_by_whisper | None | None | — |
| `gu` | Gujarati | graded | 1.04 | 0.0 | नमस्ते, आजे हवामान कौब सुंदर चेक। |
| `hi` | Hindi | graded | 0.0741 | 0.9259 | नमस्ते। आजका मौसम बहुत सूहाउना है। |
| `kn` | Kannada | graded | 0.3636 | 0.697 | ನಾಸ್ಕರಾ ಇಂದಿನ ಹಾವಾಸ್ ಟಿಂಬಾ ಚಿನ್ನ್ಗಿದೇ |
| `ks` | Kashmiri | unsupported_by_whisper | None | None | — |
| `kok` | Konkani | unsupported_by_whisper | None | None | — |
| `mai` | Maithili | unsupported_by_whisper | None | None | — |
| `ml` | Malayalam | graded | 1.1389 | 0.0 | NAMASKARAMיש் தீ காலாவாσத்து வாழ்றி நல்லதானம் |
| `mni` | Manipuri | unsupported_by_whisper | None | None | — |
| `mr` | Marathi | graded | 0.125 | 0.875 | नमस्कार। आज हवामान खुप चाना हे। |
| `ne` | Nepali | graded | 0.3077 | 0.807 | नमस्कार, आजगो को मौसम देरे ही रमाईलो छा। |
| `or` | Odia | unsupported_by_whisper | None | None | — |
| `pa` | Punjabi | graded | 1.0 | 0.0 | ৎੰhouette  afflicted ো্রୀ |
| `sa` | Sanskrit | graded | 0.1818 | 0.8529 | नमस्ते अध्यवातावर्णम् अतीवशोभणम् अस्ते |
| `sat` | Santali | unsupported_by_whisper | None | None | — |
| `sd` | Sindhi | graded | 1.9 | 0.0 | ੭ੀੱੱੱੀੱੱੱੱੱੱੱੱੱੱੱੱ and peace be upon you all. |
| `ta` | Tamil | graded | 0.0 | 1.0 | வணக்கம், இன்றைய வானிலை மிகவும் நன்றாக உள்ளது. |
| `te` | Telugu | graded | 1.0938 | 0.0 | नमस्कारम् ईरोजु वातवर्नम् चाले बागुन्धी। |
| `ur` | Urdu | graded | 0.1 | 0.9492 | اسلام علیکم آج موسم بہت خوشگاوار ہے |
| `en` | English | graded | 0.0 | 1.0 | Hello, the weather today is wonderfully pleasant. |
