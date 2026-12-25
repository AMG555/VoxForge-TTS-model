#!/usr/bin/env python3
"""Convert IndicF5 model.safetensors to an F5 Trainer init checkpoint (model_last.pt).

The upstream IndicF5 finetune_cli.py accepts --pretrain but never loads it, and
Trainer only loads `model_last.pt` from --ckpt_dir. This tool writes the exact
EMAv2-style dict Trainer expects for a fresh fine-tune:

  {"ema_model_state_dict": {"ema_model.transformer.*": ..., "initted": true, "step": 0}}

No top-level "step" is written, so Trainer takes its initialisation branch and
loads the transformer weights into both online and EMA models at step 0.

Optionally verifies key names and shapes against a meta-device CFM built from the
pinned IndicF5 source without allocating the 1.3 GB model.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--safetensors", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--verify-f5-src", default=None, help="Pinned IndicF5 checkout for meta-device shape verification")
    parser.add_argument("--vocab", default=None, help="checkpoints/vocab.txt (needed with --verify-f5-src)")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    import torch
    from safetensors import safe_open

    src = Path(args.safetensors).resolve()
    out = Path(args.out).resolve()
    if not src.exists():
        raise SystemExit(f"ERROR: missing {src}")

    sd: dict[str, torch.Tensor] = {}
    skipped: dict[str, int] = {}
    with safe_open(str(src), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            if key.startswith("ema_model._orig_mod.transformer."):
                sd["ema_model." + key[len("ema_model._orig_mod.") :]] = handle.get_tensor(key)
            else:
                prefix = ".".join(key.split(".")[:2])
                skipped[prefix] = skipped.get(prefix, 0) + 1
    if not sd:
        raise RuntimeError("No ema_model._orig_mod.transformer.* tensors found")
    sd["initted"] = torch.tensor(True)
    sd["step"] = torch.tensor(0)

    verification = {"performed": False}
    if args.verify_f5_src:
        if not args.vocab:
            raise SystemExit("ERROR: --vocab required with --verify-f5-src")
        sys.path.insert(0, str(Path(args.verify_f5_src).resolve()))
        from f5_tts.model import CFM, DiT
        from f5_tts.model.utils import get_tokenizer

        vocab_char_map, vocab_size = get_tokenizer(str(Path(args.vocab).resolve()), "custom")
        mel_spec_kwargs = dict(
            n_fft=1024,
            hop_length=256,
            win_length=1024,
            n_mel_channels=100,
            target_sample_rate=24000,
            mel_spec_type="vocos",
        )
        with torch.device("meta"):
            meta_model = CFM(
                transformer=DiT(
                    dim=1024,
                    depth=22,
                    heads=16,
                    ff_mult=2,
                    text_dim=512,
                    conv_layers=4,
                    text_num_embeds=vocab_size,
                    mel_dim=100,
                ),
                mel_spec_kwargs=mel_spec_kwargs,
                vocab_char_map=vocab_char_map,
            )
        expected = {k: tuple(v.shape) for k, v in meta_model.state_dict().items()}
        got = {k[len("ema_model.") :]: tuple(v.shape) for k, v in sd.items() if k not in {"initted", "step"}}
        missing = sorted(set(expected) - set(got))
        unexpected = sorted(set(got) - set(expected))
        shape_mismatch = sorted(k for k in set(expected) & set(got) if expected[k] != got[k])
        if missing or unexpected or shape_mismatch:
            raise RuntimeError(
                f"Meta verification failed: missing={missing[:6]} ({len(missing)}), "
                f"unexpected={unexpected[:6]} ({len(unexpected)}), shape_mismatch={shape_mismatch[:6]}"
            )
        verification = {
            "performed": True,
            "expected_cfm_keys": len(expected),
            "matched_keys": len(got),
            "missing": 0,
            "unexpected": 0,
            "shape_mismatch": 0,
        }

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save({"ema_model_state_dict": sd}, str(tmp))
    os.replace(tmp, out)
    meta = {
        "source_safetensors": str(src),
        "output": str(out),
        "transformer_keys": len(sd) - 2,
        "skipped_prefix_counts": skipped,
        "verification": verification,
        "note": "Init checkpoint for upstream F5 Trainer (no top-level step -> step 0 init path).",
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size} bytes, {len(sd)-2} transformer keys); verification={verification}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
