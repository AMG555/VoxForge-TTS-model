# Indic-Mio LoRA SFT Data Prep

- Rasa rows total: 3385 (7 test shards, cached)
- Excluded source-overlap / text-overlap / duration: 160 / 5 / 339
- IndicVoices-R cached test rows: 397; excluded speaker-overlap: 397; used: 0
- Usable rows: 2881 = train 2738 + dev 143
- Audio hours: 4.025 h (encoded 106.75 s wall 138.62 s)
- Codec token length min/median/max: 20 / 116 / 300
- Features: `features.jsonl` (7991068 bytes, SHA-256 `4d6e8ac45bae41a1b2e804fed03e93f205d6b893e4391467a47323573ee8eda2`)

## Guard checks

- Probe style source IDs excluded: 160
- Probe target/ref texts excluded: 224
- Clone-probe speaker IDs excluded: 16
- Train/dev split is stratified by (source, style, gender).
