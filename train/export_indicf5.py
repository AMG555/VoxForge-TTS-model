#!/usr/bin/env python3
"""Export a fine-tuned F5/IndicF5 checkpoint back to VoxForge's IndicF5 layout.

Reads:
  * training checkpoint (model_last.pt / model_*.pt) from train/indicf5_finetune.py
    or upstream F5 Trainer (model_state_dict / ema_model_state_dict + step)
  * base IndicF5 directory (config.json, checkpoints/vocab.txt, model.safetensors)
    used only for config/vocab and non-transformer weights (Vocos vocoder keys)

Writes:
  <out>/config.json
  <out>/checkpoints/vocab.txt
  <out>/model.safetensors   (transformers from checkpoint + original vocoder keys)
  <out>/export_manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_weights(ckpt: dict[str, Any], which: str) -> tuple[dict[str, Any], str]:
    if which == "ema":
        ema_sd = ckpt.get("ema_model_state_dict")
        if not ema_sd:
            raise RuntimeError("Checkpoint has no ema_model_state_dict; use --weights online")
        sd = {
            k[len("ema_model.") :]: v
            for k, v in ema_sd.items()
            if k.startswith("ema_model.") and k not in {"ema_model.initted", "ema_model.step"}
        }
        source = "ema_model_state_dict"
    elif which == "online":
        sd = ckpt.get("model_state_dict")
        if not sd:
            raise RuntimeError("Checkpoint has no model_state_dict")
        source = "model_state_dict"
    else:
        raise RuntimeError(f"unknown weights source: {which}")
    if not sd:
        raise RuntimeError(f"Selected weights source {source} is empty")
    return sd, source


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--base-dir", required=True, help="Base IndicF5 directory (config.json, checkpoints/vocab.txt, model.safetensors)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--weights", choices=["ema", "online"], default="ema")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    base_dir = Path(args.base_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    ckpt_path = Path(args.checkpoint).resolve()
    base_st = base_dir / "model.safetensors"
    base_cfg = base_dir / "config.json"
    base_vocab = base_dir / "checkpoints" / "vocab.txt"
    for required in (base_st, base_cfg, base_vocab, ckpt_path):
        if not required.exists():
            raise SystemExit(f"ERROR: missing required file: {required}")

    ckpt = __import__("torch").load(str(ckpt_path), map_location="cpu", weights_only=True)
    ckpt_sd, source = extract_weights(ckpt, args.weights)

    expected_prefix = "ema_model._orig_mod."
    output_tensors: dict[str, Any] = {}
    base_transformer_keys: set[str] = set()
    base_other_keys: set[str] = set()
    shapes: dict[str, tuple[int, ...] | None] = {}

    with safe_open(str(base_st), framework="pt", device="cpu") as base_handle:
        all_base_keys = list(base_handle.keys())
        for key in all_base_keys:
            if key.startswith(expected_prefix + "transformer."):
                base_transformer_keys.add(key[len(expected_prefix) :])
            elif key.startswith("ema_model.transformer.") or key.startswith("transformer."):
                # already unwrapped key naming; keep normalized
                stripped = key.split("transformer.", 1)[1]
                base_transformer_keys.add("transformer." + stripped)
            else:
                base_other_keys.add(key)
                output_tensors[key] = base_handle.get_tensor(key)
        for key in (expected_prefix + k for k in base_transformer_keys):
            if key in all_base_keys:
                shapes[key[len(expected_prefix) :]] = tuple(base_handle.get_slice(key).get_shape())

        ckpt_keys = set(ckpt_sd.keys())
        missing = sorted(base_transformer_keys - ckpt_keys)
        extra = sorted(ckpt_keys - base_transformer_keys)
        if missing or extra:
            raise RuntimeError(
                f"Checkpoint/base transformer key mismatch: missing={missing[:8]} ({len(missing)}), "
                f"extra={extra[:8]} ({len(extra)})"
            )
        for key in sorted(ckpt_keys):
            tensor = ckpt_sd[key]
            expected_shape = shapes.get(key)
            if expected_shape is not None and tuple(tensor.shape) != expected_shape:
                raise RuntimeError(f"Shape mismatch for {key}: checkpoint={tuple(tensor.shape)} base={expected_shape}")
            output_tensors[expected_prefix + key] = tensor.detach().to("cpu", dtype=tensor.dtype).contiguous()

    if len(base_transformer_keys) == 0:
        raise RuntimeError(f"No transformer keys found in base safetensors {base_st}")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    out_safetensors = out_dir / "model.safetensors"
    save_file(output_tensors, str(out_safetensors), metadata={"format": "pt"})
    shutil.copy2(base_cfg, out_dir / "config.json")
    shutil.copy2(base_vocab, out_dir / "checkpoints" / "vocab.txt")

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "exported_for": "VoxForge IndicF5 sidecar (config.json + checkpoints/vocab.txt + model.safetensors)",
        "base_dir": str(base_dir),
        "base_safetensors_sha256": sha256_file(base_st),
        "base_config_sha256": sha256_file(base_cfg),
        "base_vocab_sha256": sha256_file(base_vocab),
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "checkpoint_step": ckpt.get("step"),
        "checkpoint_train_elapsed_s": ckpt.get("train_elapsed_s"),
        "weights_source": source,
        "transformer_keys": len(base_transformer_keys),
        "non_transformer_keys_copied": len(base_other_keys),
        "total_output_keys": len(output_tensors),
        "output_safetensors_sha256": sha256_file(out_safetensors),
        "output_safetensors_bytes": out_safetensors.stat().st_size,
        "license_warning": (
            "Do not release weights until the IndicF5 weight license/provenance chain is confirmed with AI4Bharat; "
            "datasets Rasa/IndicVoices-R/IndicVoices/Vaani are CC-BY-4.0 and need attribution."
        ),
    }
    (out_dir / "export_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Exported {len(output_tensors)} tensors ({len(base_transformer_keys)} transformer + "
        f"{len(base_other_keys)} copied) from step={ckpt.get('step')} using {source} -> {out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
