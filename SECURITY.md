# Security & Secret Hygiene

## Reporting Issues

If you discover a security vulnerability or accidentally exposed credential in
this repository, please open a private security advisory on GitHub or contact
the maintainer via GitHub (`@AMG555`) before posting publicly.

## Token & Data Safety

- Use a **read-only**, temporary Hugging Face token for downloading gated datasets (`ai4bharat/Rasa`, `ai4bharat/indicvoices_r`, `ai4bharat/IndicVoices`, `ARTPARK-IISc/Vaani`, `AI4Bharat/IndicF5`).
- In Google Colab, store your token in **Notebook Secrets** as `HF_TOKEN`. Never hardcode tokens in notebooks, scripts, issues, or PRs.
- Revoke/rotate any token that was ever pasted into logs or chat.
- Never commit `.wav` reference clips, dataset shards, model weights, or `.env` files.
