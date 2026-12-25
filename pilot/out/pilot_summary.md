# IndicF5 × VoxForge zero-shot pilot — grade summary

Graded outputs: **15 / 15**

## Smoke: PAN female prompt → Hindi sample text

- Output: 24 kHz mono, 5.917 s, peak -1.0 dBFS, RMS -18.82 dBFS, clipped samples 0
- Generation time on CPU: 490.39 s
- ASR (`small`, forced hi): script/forced similarity **0.934**, CER **0.066**
- ASR transcript: `नमस्ते, संगीट की तरह जीवन भी खुबसुरत होता है, बस इसे सही ताल में जीना आना चाहीए.`
- Expected: `नमस्ते! संगीत की तरह जीवन भी खूबसूरत होता है, बस इसे सही ताल में जीना आना चाहिए.`
- Speaker cosine to own PAN ref: **0.8587**
- Prosody F0 median/std: out 240.50 Hz / 3.23 st vs ref 218.63 Hz / 3.58 st

## 11-language coverage (11/11 graded)

| Language | Ref style/gender | Out s | ASR score | CER | Speaker cos own | Pool rank | Pool margin | F0 out/ref Hz | F0 SD out/ref st | RMS SD out/ref dB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| Assamese | HAPPY/M | 2.92 | 0.750 phon/auto | 0.286 | 0.867 | 1 | 0.172 | 231.63/139.33 | 5.46/4.78 | 5.38/5.87 |
| Bengali | HAPPY/M | 2.60 | 0.769 phon/forced | 0.274 | 0.828 | 1 | 0.061 | 193.66/195.91 | 1.84/4.28 | 6.52/6.16 |
| Gujarati | HAPPY/M | 3.13 | 0.857 phon/forced | 0.215 | 0.909 | 1 | 0.172 | 153.26/164.74 | 3.96/6.12 | 5.94/5.22 |
| Hindi | HAPPY/M | 3.04 | 0.885 script/forced | 0.129 | 0.864 | 1 | 0.071 | 159.13/153.71 | 4.96/4.68 | 5.31/5.87 |
| Kannada | HAPPY/F | 2.73 | 0.809 phon/forced | 0.217 | 0.852 | 1 | 0.181 | 259.25/258.50 | 3.30/2.93 | 4.32/4.62 |
| Malayalam | CONV/F | 2.05 | 1.000 script/vegam | 0.000 | 0.824 | 1 | 0.167 | 275.46/232.98 | 1.14/2.97 | 4.69/5.44 |
| Marathi | HAPPY/M | 2.54 | 0.676 script/forced | 0.459 | 0.808 | 1 | 0.057 | 211.19/190.33 | 4.24/8.56 | 4.72/5.23 |
| Odia | HAPPY/F | 3.69 | 0.659 phon/auto | 0.413 | 0.810 | 1 | 0.042 | 266.08/230.97 | 3.79/9.52 | 5.51/6.54 |
| Punjabi | HAPPY/M | 3.64 | 0.853 phon/auto | 0.212 | 0.868 | 1 | 0.149 | 205.17/207.56 | 2.42/2.42 | 5.56/4.64 |
| Tamil | HAPPY/F | 1.98 | 0.765 script/forced | 0.342 | 0.855 | 1 | 0.172 | 261.51/249.70 | 2.46/9.10 | 5.48/5.14 |
| Telugu | HAPPY/F | 2.85 | 0.685 phon/forced | 0.370 | 0.784 | 2 | 0.055 | 269.17/278.66 | 2.85/11.44 | 5.30/5.67 |

## Malayalam style probe (4/4 graded, same target text)

| Style | Ref clip | Out s | ASR score | Speaker cos own | ML cos CONV/HAPPY/ANGER/SAD | F0 out/ref Hz | F0 SD out/ref st | RMS SD out/ref dB |
| --- | --- | ---: | ---: | ---: | --- | --- | --- | --- |
| CONV | malayalam_ref.wav | 2.05 | 1.000 script/vegam | 0.824 | 0.824/0.866/0.838/0.743 | 275.46/232.98 | 1.14/2.97 | 4.69/5.44 |
| HAPPY | ml_happy_MAL_F_HAPPY_00385.wav | 2.10 | 1.000 script/vegam | 0.886 | 0.791/0.886/0.832/0.745 | 258.50/249.70 | 2.21/3.02 | 4.99/4.61 |
| ANGER | ml_anger_MAL_F_ANGER_00545.wav | 2.32 | 1.000 script/vegam | 0.910 | 0.860/0.895/0.910/0.815 | 245.41/260.00 | 2.76/3.02 | 5.26/5.20 |
| SAD | ml_sad_MAL_F_SAD_00023.wav | 2.21 | 1.000 script/vegam | 0.802 | 0.774/0.804/0.786/0.802 | 226.34/217.37 | 1.49/2.58 | 4.96/5.26 |

Prosody correlation across styles (ref → output): F0 median Spearman **0.200**, F0 SD Spearman **0.738**, RMS SD Spearman **-0.800**.

## Summary metrics

- ASR score (coverage): mean **0.792**, min **0.659**, max **1.000**
- ASR CER (coverage): mean **0.265**, min **0.000**, max **0.459**
- Speaker cosine own ref: mean **0.843**, min **0.784**, max **0.909**
- Speaker retrieval among the 11 native refs: own ref top-1 in **10/11** outputs; mean top-1 margin **0.118**

## ASR transcript details

| ID | Expected | ASR transcript (best model/source) | Score | Forced / auto language |
| --- | --- | --- | ---: | --- |
| smoke_hi_pan | नमस्ते! संगीत की तरह जीवन भी खूबसूरत होता है, बस इसे सही ताल में जीना आना चाहिए. | नमस्ते, संगीट की तरह जीवन भी खुबसुरत होता है, बस इसे सही ताल में जीना आना चाहीए. | 0.934 script/forced | hi / hi |
| cov_assamese | মই তাইক ফূৰ্তিতে ৰাস্তাত নাচি থকা দেখিছিলোঁ | मैं ताएक फुर्टिते रस्तात नसी तोका देखिसिलू | 0.750 phon/auto | as / bn |
| cov_bengali | খুশির খবরটা শুনে তার চোখ দুটো জ্বলজ্বল করে উঠল। | खूशिर खवोट्टा सूने तार चोग दूतो जलजल करे उप्लो | 0.769 phon/forced | bn / bn |
| cov_gujarati | બસ ખૂબ જ આરામદાયક હતી અને હું બે કલાકમાં પહોંચી ગયો. | बस्खुज आराम्दायक हती आने हु बे कलाक्मा पहुची गयो | 0.857 phon/forced | gu / pa |
| cov_hindi | ठीक है, मैं ये बात दूसरों को भी बता दूँगी। | तीक है, मैं ये बात दुसरो को भी बता दूंगी | 0.885 script/forced | hi / hi |
| cov_kannada | ನಮಸ್ಕಾರ, ಖಂಡಿತಾ ನಾನು ನಿಮ್ಗೆ ಸಹಾಯ ಮಾಡ್ತೀನಿ. | नमस्कारा, कन्दिता नानु निम्गे सहायमार्तिनी | 0.809 phon/forced | kn / kn |
| cov_malayalam | ശരി. പാക്കേജിൽ ഞങ്ങൾക്ക് കിഴിവ് ലഭിക്കുമോ? | ശരി പാക്കേജിൽ ഞങ്ങൾക്ക് കിഴിവ് ലഭിക്കുമോ | 1.000 script/vegam | ml / ml |
| cov_marathi | डिस्कव्हरीवर ह्यांचंही चांगलं कलेक्शन आहे. | दिस्कव रिवर यहन्ते ही चांगल कलेक्ष्यन है | 0.676 script/forced | mr / mr |
| cov_odia | ମୁଁ ସନ୍ଧ୍ୟା ଛଅ ଟାରେ କାମରୁ ଅବ୍ୟାହତି ନେଇଥାଏ। | मु संद्या चाउ तारे कामरू अब्यहती नहीं ठाए | 0.659 phon/auto | — / ne |
| cov_punjabi | ਗੁਆਂਢੀ ਮਿਠਾਈ ਦੀ ਦੁਕਾਨ ਵਿੱਚ ਸਮੋਸੇ ਦੀ ਮਹਿਕ ਸਵਰ ਵਰਗੀ ਹੈ। | गवान्दी मिठाइदी दुकानविच, समोसे दी महेंक सवरवरगी है | 0.853 phon/auto | pa / hi |
| cov_tamil | போலீஸ் டிபார்ட்மெண்டில் வேலை கிடைச்சுச்சு. | போலிஸ் திப்பாட்டமேண்டில் வேலை கிடைத்துச் செய்து | 0.765 script/forced | ta / ta |
| cov_telugu | సలాడ్లో తాజా లెట్టుస్ కరకరలాడుతుంటే నాకు చాలా ఇష్టం. | सलाद लो ताजा लेट्ष करकर लडित। ती नको चाला इस्टम | 0.685 phon/forced | te / te |
| style_ml_happy | ശരി. പാക്കേജിൽ ഞങ്ങൾക്ക് കിഴിവ് ലഭിക്കുമോ? | ശരി പാക്കേജിൽ ഞങ്ങൾക്ക് കിഴിവ് ലഭിക്കുമോ | 1.000 script/vegam | ml / ml |
| style_ml_anger | ശരി. പാക്കേജിൽ ഞങ്ങൾക്ക് കിഴിവ് ലഭിക്കുമോ? | ശരി പാക്കേജിൽ ഞങ്ങൾക്ക് കിഴിവ് ലഭിക്കുമോ? | 1.000 script/vegam | ml / ml |
| style_ml_sad | ശരി. പാക്കേജിൽ ഞങ്ങൾക്ക് കിഴിവ് ലഭിക്കുമോ? | ശരി പാക്കേജിൽ ഞങ്ങൾക്ക് കിഴിവ് ലഭിക്കുമോ? | 1.000 script/vegam | ml / ml |

## Limits

- Rasa has no district/region labels; dialect and regional accent are **not graded** here. Use IndicVoices or Vaani slices for dialect tests.
- Rasa has two voices per language; this pilot measures zero-shot cloning of a Rasa reference, not fine-tuned model quality.
- Malayalam coverage and style outputs are graded with VoxForge's fine-tuned Malayalam ASR (`smcproject/vegam-whisper-medium-ml-int8`); all four transcribe exactly (script similarity 1.000, CER 0.000). Whisper `small` frequently mis-scripts or hallucinates on Malayalam and its raw runs are kept only as a negative comparison in `grade_report.json`.
- Whisper `small` may write other low-resource languages in a different Indic script (and has no Odia code); `phon` is IAST phonetic similarity from forced or auto-detect transcripts, not native-script CER. ASR headline uses the higher of forced-language and auto-detect scores; both raw runs remain in `grade_report.json`.
- Rasa has two voices per language; the Malayalam CONV/HAPPY/ANGER/SAD references are all the same Rasa female speaker profile. Cross-style speaker cosines (~0.77-0.89) mostly reflect that shared speaker, so they are not speaker-ID or style-classification evidence. For the other languages, own-reference cosine and 11-way retrieval are the cloning evidence.
- Malayalam style retention is **mixed, not established**: output F0 median does not rank with references (Spearman 0.20), F0 spread tracks weakly (0.738 on only four points), RMS spread anti-tracks (-0.80), and output duration only varies 2.05-2.32 s. Exact transcript only proves intelligibility, not style quality.
- Resemblyzer is an English-trained speaker encoder; cross-lingual cosine values are directional evidence, not a production speaker-verification score.
- Style probe uses 4 Malayalam references and acoustic prosody; no trained emotion classifier or native listener panel was run.

