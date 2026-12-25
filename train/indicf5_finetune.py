#!/usr/bin/env python3
"""IndicF5 / F5-TTS fine-tune loop for Colab T4 smoke tests and bounded slices.

Reuses the pinned upstream f5_tts model code (DiT + CFM) and IndicF5 vocab but
replaces the training driver with a measured, resumable loop:

  * initialises from IndicF5 `model.safetensors` directly (or an F5 checkpoint)
  * fp16/bf16 autocast with GradScaler (upstream Trainer never calls autocast)
  * optional gradient checkpointing on the 22 DiT blocks
  * dynamic frame batching or fixed sample batches with exact resume skip
  * saves F5-compatible checkpoints (model/ema/optimizer/scheduler/step)
  * stops on total steps or wall-clock budget, always writing model_last.pt
  * logs step loss/lr/throughput and CUDA VRAM to JSONL

CPU support is for small-architecture self-checks only; real training needs CUDA.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Dataset / batching
# --------------------------------------------------------------------------- #


def load_metadata(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        raise FileNotFoundError(f"metadata.jsonl not found: {path}")
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
    return rows


class SliceDataset(torch.utils.data.Dataset):
    """Loads prepared 24 kHz mono WAVs and returns mel spectrograms for CFM."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        mel_spec_module: torch.nn.Module,
        max_duration: float,
        min_duration: float = 0.4,
    ):
        self.rows: list[dict[str, Any]] = []
        self.dropped: dict[str, int] = {"missing_wav": 0, "duration_out_of_range": 0}
        for row in rows:
            wav_path = Path(row["wav_path"])
            if not wav_path.exists():
                self.dropped["missing_wav"] += 1
                continue
            duration = float(row["duration"])
            if not (min_duration <= duration <= max_duration):
                self.dropped["duration_out_of_range"] += 1
                continue
            self.rows.append(row)
        self.mel_spec = mel_spec_module
        self.target_sr = 24000
        self.hop_length = 256
        self.durations = [float(r["duration"]) for r in self.rows]

    def __len__(self) -> int:
        return len(self.rows)

    def get_frame_len(self, index: int) -> float:
        return self.durations[index] * self.target_sr / self.hop_length

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        audio, sr = sf.read(str(row["wav_path"]), dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
        if sr != self.target_sr:
            from scipy.signal import resample_poly

            g = math.gcd(sr, self.target_sr)
            mono = resample_poly(mono, self.target_sr // g, sr // g).astype(np.float32)
        tensor = torch.from_numpy(np.ascontiguousarray(mono)).float().unsqueeze(0)
        mel = self.mel_spec(tensor).squeeze(0)  # (n_mels, T)
        return {"mel_spec": mel, "text": row["text"], "duration": len(mono) / self.target_sr}


def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    mels = [item["mel_spec"].squeeze(0) for item in batch]
    mel_lengths = torch.LongTensor([spec.shape[-1] for spec in mels])
    max_len = int(mel_lengths.amax().item())
    padded = [F.pad(spec, (0, max_len - spec.size(-1)), value=0) for spec in mels]
    return {
        "mel": torch.stack(padded),
        "mel_lengths": mel_lengths,
        "text": [item["text"] for item in batch],
        "text_lengths": torch.LongTensor([len(item["text"]) for item in batch]),
    }


def make_batches(
    dataset: SliceDataset,
    *,
    mode: str,
    sample_batch_size: int,
    frames_threshold: int,
    max_samples: int,
    seed: int,
    epoch: int,
) -> list[list[int]]:
    if mode == "sample":
        gen = torch.Generator()
        gen.manual_seed(seed + epoch)
        order = torch.randperm(len(dataset), generator=gen).tolist()
        return [order[i : i + sample_batch_size] for i in range(0, len(order), sample_batch_size)]

    indexed = sorted((dataset.get_frame_len(i), i) for i in range(len(dataset)))
    batches: list[list[int]] = []
    current: list[int] = []
    current_frames = 0.0
    for frame_len, idx in indexed:
        if frame_len > frames_threshold:
            # Never create an over-budget single-item batch silently.
            print(f"WARN skipping clip idx={idx} frames={frame_len:.0f} > budget {frames_threshold}", flush=True)
            continue
        if current_frames + frame_len <= frames_threshold and (max_samples == 0 or len(current) < max_samples):
            current.append(idx)
            current_frames += frame_len
        else:
            if current:
                batches.append(current)
            current = [idx]
            current_frames = frame_len
    if current:
        batches.append(current)
    rng = random.Random(seed + epoch)
    rng.shuffle(batches)
    return batches


def iter_index_batches(dataset: SliceDataset, args: argparse.Namespace) -> Iterator[list[int]]:
    epoch = 0
    while True:
        batches = make_batches(
            dataset,
            mode=args.batch_size_type,
            sample_batch_size=args.sample_batch_size,
            frames_threshold=args.batch_frames,
            max_samples=args.max_samples,
            seed=args.seed,
            epoch=epoch,
        )
        if not batches:
            raise RuntimeError("Dataset produced no batches")
        for batch in batches:
            yield batch
        epoch += 1


# --------------------------------------------------------------------------- #
# Model helpers
# --------------------------------------------------------------------------- #


def build_model(args: argparse.Namespace, vocab_char_map: dict[str, int], vocab_size: int, CFM: Any, DiT: Any, mel_spec_kwargs: dict[str, Any]) -> torch.nn.Module:
    transformer = DiT(
        dim=args.dim,
        depth=args.depth,
        heads=args.heads,
        ff_mult=args.ff_mult,
        text_dim=args.text_dim,
        conv_layers=args.conv_layers,
        text_num_embeds=vocab_size,
        mel_dim=args.mel_dim,
    )
    return CFM(
        transformer=transformer,
        mel_spec_kwargs=mel_spec_kwargs,
        vocab_char_map=vocab_char_map,
    )


def load_safetensors_weights(model: torch.nn.Module, path: Path) -> dict[str, Any]:
    from safetensors import safe_open

    source_keys: list[str] = []
    sd: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        source_keys = list(handle.keys())
        for key in source_keys:
            if key.startswith("ema_model._orig_mod.transformer."):
                new_key = key[len("ema_model._orig_mod.") :]
                sd[new_key] = handle.get_tensor(key)
    expected = set(model.state_dict().keys())
    got = set(sd.keys())
    missing = sorted(expected - got)
    unexpected = sorted(got - expected)
    if missing or unexpected:
        raise RuntimeError(
            f"State dict mismatch loading {path}: missing={missing[:8]} ({len(missing)}), "
            f"unexpected={unexpected[:8]} ({len(unexpected)})"
        )
    model.load_state_dict(sd, strict=True)
    return {
        "path": str(path),
        "source_tensor_keys": len(source_keys),
        "loaded_transformer_keys": len(sd),
        "skipped_non_transformer_keys": len(source_keys) - len(sd),
    }


def load_f5_checkpoint_weights(model: torch.nn.Module, path: Path) -> dict[str, Any]:
    ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    if "model_state_dict" in ckpt and ckpt["model_state_dict"]:
        sd = ckpt["model_state_dict"]
        source = "model_state_dict"
    elif "ema_model_state_dict" in ckpt and ckpt["ema_model_state_dict"]:
        sd = {
            k[len("ema_model.") :]: v
            for k, v in ckpt["ema_model_state_dict"].items()
            if k.startswith("ema_model.") and k not in {"ema_model.initted", "ema_model.step"}
        }
        source = "ema_model_state_dict"
    else:
        raise RuntimeError(f"Checkpoint {path} has neither model_state_dict nor ema_model_state_dict")
    model.load_state_dict(sd, strict=True)
    return {"path": str(path), "source": source, "loaded_keys": len(sd), "source_step": ckpt.get("step")}


def enable_grad_checkpointing(model: torch.nn.Module) -> int:
    from torch.utils.checkpoint import checkpoint

    count = 0
    for block in model.transformer.transformer_blocks:
        orig = block.forward  # bound method: (x, t, mask=None, rope=None)

        def wrapped(*args: Any, __orig: Any = orig, **kwargs: Any) -> Any:
            if not torch.is_grad_enabled():
                return __orig(*args, **kwargs)
            return checkpoint(__orig, *args, use_reentrant=False, **kwargs)

        block.forward = wrapped
        count += 1
    return count


def make_lr_lambda(total_steps: int, warmup_steps: int, min_lr_ratio: float):
    warmup = max(0, min(warmup_steps, total_steps))
    decay_steps = max(1, total_steps - warmup)

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        progress = min(1.0, max(0.0, (step - warmup) / decay_steps))
        return float(1.0 - progress * (1.0 - min_lr_ratio))

    return lr_lambda


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--f5-src", required=True, help="Path to pinned ai4bharat/IndicF5 checkout")
    parser.add_argument("--data-dir", required=True, help="Prepared dataset directory with metadata.jsonl")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--vocab", required=True, help="checkpoints/vocab.txt from IndicF5")
    parser.add_argument("--init-safetensors", default=None, help="IndicF5 model.safetensors to initialise from")
    parser.add_argument("--init-ckpt", default=None, help="F5 checkpoint (model_last.pt / model_*.pt) to initialise from")
    parser.add_argument("--resume", action="store_true", help="Resume from <output-dir>/model_last.pt")
    parser.add_argument("--max-steps", type=int, required=True, help="Total planned optimizer steps (stop at this step)")
    parser.add_argument(
        "--schedule-steps",
        type=int,
        default=None,
        help="LR-schedule horizon (default: --max-steps). Set equal across stop/resume phases for exact continuation.",
    )
    parser.add_argument("--max-minutes", type=float, default=0.0, help="Wall-clock budget for this invocation (0 = none)")
    parser.add_argument("--save-every", type=int, default=10)

    parser.add_argument("--batch-size-type", choices=["sample", "frame"], default="sample")
    parser.add_argument("--sample-batch-size", type=int, default=2)
    parser.add_argument("--batch-frames", type=int, default=3200, help="Frame budget for dynamic batching")
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--max-batch-frames", type=int, default=38000, help="Skip batches with B*T above this (upstream guard)")
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--max-duration", type=float, default=8.0)
    parser.add_argument("--min-duration", type=float, default=0.4)

    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--amp", choices=["none", "fp16", "bf16"], default="none")
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--ema", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=666)

    # Architecture (defaults = IndicF5 F5TTS_Base; override only for local self-check)
    parser.add_argument("--dim", type=int, default=1024)
    parser.add_argument("--depth", type=int, default=22)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--ff-mult", type=int, default=2)
    parser.add_argument("--text-dim", type=int, default=512)
    parser.add_argument("--conv-layers", type=int, default=4)
    parser.add_argument("--mel-dim", type=int, default=100)
    parser.add_argument("--hop-length", type=int, default=256)
    parser.add_argument("--n-fft", type=int, default=1024)
    parser.add_argument("--win-length", type=int, default=1024)
    parser.add_argument("--sample-rate", type=int, default=24000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.max_steps <= 0:
        raise SystemExit("ERROR: --max-steps must be > 0")
    if args.grad_accum <= 0:
        raise SystemExit("ERROR: --grad-accum must be > 0")
    schedule_steps = args.schedule_steps if args.schedule_steps is not None else args.max_steps
    if schedule_steps < args.max_steps:
        raise SystemExit(f"ERROR: --schedule-steps ({schedule_steps}) must be >= --max-steps ({args.max_steps})")
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        if args.amp != "none":
            raise SystemExit("ERROR: --amp requires CUDA; pass --amp none for CPU self-checks")
    if args.amp == "bf16" and not torch.cuda.is_bf16_supported():
        raise SystemExit("ERROR: --amp bf16 not supported on this GPU")

    f5_src = Path(args.f5_src).resolve()
    if not (f5_src / "f5_tts").is_dir():
        raise SystemExit(f"ERROR: --f5-src does not look like an IndicF5 repo checkout: {f5_src}")
    sys.path.insert(0, str(f5_src))
    from f5_tts.model import CFM, DiT  # noqa: E402
    from f5_tts.model.modules import MelSpec  # noqa: E402
    from f5_tts.model.utils import get_tokenizer  # noqa: E402

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = output_dir / "model_last.pt"
    if last_ckpt.exists() and not args.resume:
        raise SystemExit(
            f"ERROR: {last_ckpt} already exists; pass --resume or use a fresh --output-dir (no silent overwrite)"
        )
    if args.resume and not last_ckpt.exists():
        raise SystemExit(f"ERROR: --resume requested but {last_ckpt} does not exist")
    if not args.resume and not args.init_safetensors and not args.init_ckpt:
        raise SystemExit("ERROR: fresh run needs --init-safetensors or --init-ckpt (never trains from random init silently)")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed % (2**32))
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True

    vocab_path = Path(args.vocab)
    if not vocab_path.exists():
        raise SystemExit(f"ERROR: vocab not found: {vocab_path}")
    vocab_char_map, vocab_size = get_tokenizer(str(vocab_path), "custom")
    if vocab_char_map.get(" ") != 0:
        raise RuntimeError("IndicF5 vocab must start with space at index 0")

    mel_spec_kwargs = dict(
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        win_length=args.win_length,
        n_mel_channels=args.mel_dim,
        target_sample_rate=args.sample_rate,
        mel_spec_type="vocos",
    )

    data_dir = Path(args.data_dir)
    all_rows = load_metadata(data_dir / "metadata.jsonl")
    mel_for_dataset = MelSpec(**mel_spec_kwargs)
    dataset = SliceDataset(all_rows, mel_for_dataset, max_duration=args.max_duration, min_duration=args.min_duration)
    if len(dataset) == 0:
        raise SystemExit(f"ERROR: no usable rows in {data_dir} (dropped={dataset.dropped})")
    data_stats = {
        "rows_metadata": len(all_rows),
        "rows_usable": len(dataset),
        "dropped": dataset.dropped,
        "total_hours": round(sum(dataset.durations) / 3600, 4),
        "unique_speakers": len({r.get("speaker_id") for r in dataset.rows if r.get("speaker_id")}),
        "unique_styles": len({r.get("style") for r in dataset.rows if r.get("style")}),
        "unique_languages": len({r.get("language") for r in dataset.rows if r.get("language")}),
    }

    print(f"Building model (dim={args.dim}, depth={args.depth}, heads={args.heads}, vocab={vocab_size})...", flush=True)
    model = build_model(args, vocab_char_map, vocab_size, CFM, DiT, mel_spec_kwargs)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  params={n_params/1e6:.2f}M dtype=float32 device={device}", flush=True)

    init_info: dict[str, Any]
    start_step = 0
    resumed_from = None
    prev_elapsed_s = 0.0
    start_micro_batches = 0
    resume_scaler_state = None
    resume_rng_state = None
    if args.resume:
        ckpt = torch.load(str(last_ckpt), map_location="cpu", weights_only=True)
        start_step = int(ckpt.get("step", 0))
        start_micro_batches = int(ckpt.get("micro_batches_consumed", start_step * args.grad_accum))
        prev_elapsed_s = float(ckpt.get("train_elapsed_s", 0.0))
        resume_scaler_state = ckpt.get("scaler_state_dict")
        resume_rng_state = ckpt.get("rng_state")
        if start_step >= args.max_steps:
            print(f"Resume checkpoint already at step {start_step} >= --max-steps {args.max_steps}; nothing to do.", flush=True)
            return 0
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        init_info = {"resumed_from": str(last_ckpt), "resume_step": start_step}
        resumed_from = str(last_ckpt)
    elif args.init_safetensors:
        init_info = load_safetensors_weights(model, Path(args.init_safetensors))
    else:
        init_info = load_f5_checkpoint_weights(model, Path(args.init_ckpt))
    print(f"Weights init: {json.dumps(init_info)}", flush=True)

    model.to(device)
    if args.grad_checkpointing:
        n_blocks = enable_grad_checkpointing(model)
        print(f"Enabled gradient checkpointing on {n_blocks} DiT blocks", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    total_steps = schedule_steps
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=make_lr_lambda(total_steps, args.warmup_steps, args.min_lr_ratio)
    )

    ema = None
    if args.ema:
        from ema_pytorch import EMA

        # Responsive EMA for short fine-tunes: update every optimizer step from step 0.
        ema = EMA(model, include_online_model=False, update_after_step=0, update_every=1)
        ema.to(device)

    if args.resume:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ema is not None:
            if not ckpt.get("ema_model_state_dict"):
                raise RuntimeError("Resume requested with --ema but checkpoint has no ema_model_state_dict")
            ema.load_state_dict(ckpt["ema_model_state_dict"])
        if resume_rng_state:
            torch.set_rng_state(resume_rng_state["cpu"])
            if torch.cuda.is_available() and resume_rng_state.get("cuda"):
                torch.cuda.set_rng_state_all(resume_rng_state["cuda"])
        else:
            print("WARN checkpoint has no rng_state; resumed run will not be bitwise reproducible", flush=True)
        del ckpt

    use_scaler = args.amp == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    if args.resume and resume_scaler_state:
        scaler.load_state_dict(resume_scaler_state)
    autocast_dtype = torch.float16 if args.amp == "fp16" else (torch.bfloat16 if args.amp == "bf16" else None)
    run_start = time.monotonic()
    train_elapsed_before = prev_elapsed_s

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        gpu_name = torch.cuda.get_device_name(0)
        total_vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    else:
        gpu_name = None
        total_vram = None

    config_record = {
        "args": vars(args),
        "device": str(device),
        "gpu_name": gpu_name,
        "total_vram_gb": round(total_vram, 2) if total_vram else None,
        "n_params": n_params,
        "vocab_size": vocab_size,
        "init": init_info,
        "data": data_stats,
        "resumed_from": resumed_from,
        "start_step": start_step,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }
    config_path = output_dir / "run_config.json"
    if not args.resume or not config_path.exists():
        config_path.write_text(json.dumps(config_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    log_path = output_dir / "train_log.jsonl"

    micro_batches_consumed = start_micro_batches

    def save_checkpoint(step: int, label: str) -> Path:
        payload: dict[str, Any] = {
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "ema_model_state_dict": (
                {k: v.detach().cpu() for k, v in ema.state_dict().items()} if ema is not None else None
            ),
            "step": step,
            "micro_batches_consumed": micro_batches_consumed,
            "train_elapsed_s": train_elapsed_before + (time.monotonic() - run_start),
            "scaler_state_dict": scaler.state_dict() if use_scaler else None,
            "rng_state": {
                "cpu": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
            "config": vars(args),
        }
        target = output_dir / label
        tmp = output_dir / (label + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, target)
        return target

    def append_log(entry: dict[str, Any]) -> None:
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # Exact resume skip: index batches are cheap; do not decode skipped audio.
    # Use the recorded micro-batch counter so dropped non-finite/large batches do
    # not shift the data cursor on resume. Older checkpoints fall back to step*accum.
    batches_to_skip = start_micro_batches
    index_iter = iter_index_batches(dataset, args)
    for skipped in range(batches_to_skip):
        try:
            next(index_iter)
        except StopIteration as exc:
            raise RuntimeError("Dataset exhausted while skipping batches for resume") from exc
    if batches_to_skip:
        print(
            f"Skipped {batches_to_skip} micro-batches to resume at optimizer step {start_step} "
            f"(recorded cursor={start_micro_batches})",
            flush=True,
        )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = start_step
    micro_in_step = 0
    stop_reason = "max_steps"
    nonfinite_losses = 0
    amp_skipped_steps = 0
    skipped_large_batches = 0
    step_losses: list[float] = []
    invocation_start = time.monotonic()
    step_begin = invocation_start

    try:
        while global_step < args.max_steps:
            if args.max_minutes and (time.monotonic() - invocation_start) >= args.max_minutes * 60:
                stop_reason = "time_budget"
                break
            if micro_in_step == 0:
                # Include data loading and all accumulation micro-batches in step_time_s.
                step_begin = time.monotonic()
            try:
                indices = next(index_iter)
            except StopIteration:
                raise RuntimeError("Index batch iterator ended unexpectedly")
            micro_batches_consumed += 1
            batch_items = [dataset[i] for i in indices]
            batch = collate_fn(batch_items)
            batch_size = batch["mel"].shape[0]
            seq_len = batch["mel"].shape[-1]
            if batch_size * seq_len > args.max_batch_frames:
                skipped_large_batches += 1
                append_log(
                    {
                        "event": "skip_large_batch",
                        "step": global_step,
                        "batch_size": batch_size,
                        "frames": seq_len,
                        "limit": args.max_batch_frames,
                    }
                )
                continue

            mel = batch["mel"].permute(0, 2, 1).to(device, non_blocking=True)  # (B, T, n_mels)
            lens = batch["mel_lengths"].to(device)
            texts = batch["text"]
            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                loss_raw, _cond, _pred = model(mel, text=texts, lens=lens)
            finite = bool(torch.isfinite(loss_raw).item())
            if not finite:
                nonfinite_losses += 1
                append_log({"event": "nonfinite_loss", "step": global_step, "loss": str(float(loss_raw.item()))})
                optimizer.zero_grad(set_to_none=True)
                micro_in_step = 0
                # Drop this microbatch and advance the stream; do not corrupt weights.
                continue
            loss = loss_raw / args.grad_accum
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            micro_in_step += 1
            if micro_in_step < args.grad_accum:
                continue

            if args.max_grad_norm > 0:
                if use_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            amp_skipped = False
            if use_scaler:
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                # GradScaler silently skips optimizer.step() on inf/nan grads and lowers scale.
                amp_skipped = scaler.get_scale() < scale_before
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            micro_in_step = 0
            if amp_skipped:
                amp_skipped_steps += 1
                append_log(
                    {
                        "event": "amp_skipped_step",
                        "step": global_step,
                        "loss": round(float(loss_raw.item()), 6),
                        "new_scale": scaler.get_scale(),
                        "batch_size": batch_size,
                        "frames": seq_len,
                    }
                )
                print(f"WARN AMP skipped optimizer step at next step {global_step + 1}; scale lowered to {scaler.get_scale()}", flush=True)
                continue
            scheduler.step()
            if ema is not None:
                ema.update()
            global_step += 1
            loss_value = float(loss_raw.item())
            step_losses.append(loss_value)
            lr_now = float(optimizer.param_groups[0]["lr"])
            elapsed_run = time.monotonic() - run_start
            vram_alloc = torch.cuda.memory_allocated() / (1024**3) if torch.cuda.is_available() else None
            vram_reserved = torch.cuda.memory_reserved() / (1024**3) if torch.cuda.is_available() else None
            entry = {
                "event": "step",
                "step": global_step,
                "loss": round(loss_value, 6),
                "lr": lr_now,
                "batch_size": batch_size,
                "frames": seq_len,
                "step_time_s": round(time.monotonic() - step_begin, 3),
                "run_elapsed_s": round(elapsed_run, 2),
                "vram_alloc_gb": round(vram_alloc, 3) if vram_alloc is not None else None,
                "vram_reserved_gb": round(vram_reserved, 3) if vram_reserved is not None else None,
            }
            append_log(entry)
            print(
                f"step {global_step}/{args.max_steps} loss={loss_value:.4f} lr={lr_now:.2e} "
                f"bs={batch_size} T={seq_len} dt={entry['step_time_s']}s "
                + (f"vram_alloc={vram_alloc:.2f}GB" if vram_alloc is not None else "cpu"),
                flush=True,
            )
            if args.save_every > 0 and global_step % args.save_every == 0:
                save_checkpoint(global_step, f"model_{global_step}.pt")
                save_checkpoint(global_step, "model_last.pt")
    except KeyboardInterrupt:
        stop_reason = "interrupted"
        print("Interrupted; saving checkpoint before exit...", flush=True)

    # Always refresh model_last.pt so it reflects the final partial phase too.
    save_checkpoint(global_step, "model_last.pt")

    run_elapsed = time.monotonic() - run_start
    new_steps = global_step - start_step
    peak_vram = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else None
    peak_reserved = torch.cuda.max_memory_reserved() / (1024**3) if torch.cuda.is_available() else None
    summary = {
        "status": "interrupted" if stop_reason == "interrupted" else "ok",
        "stop_reason": stop_reason,
        "device": str(device),
        "gpu_name": gpu_name,
        "total_vram_gb": round(total_vram, 2) if total_vram else None,
        "start_step": start_step,
        "end_step": global_step,
        "start_micro_batches": start_micro_batches,
        "end_micro_batches": micro_batches_consumed,
        "new_steps": new_steps,
        "max_steps": args.max_steps,
        "schedule_steps": schedule_steps,
        "invocation_elapsed_s": round(run_elapsed, 2),
        "cumulative_train_elapsed_s": round(prev_elapsed_s + run_elapsed, 2),
        "sec_per_step": round(run_elapsed / new_steps, 3) if new_steps > 0 else None,
        "peak_vram_alloc_gb": round(peak_vram, 3) if peak_vram is not None else None,
        "peak_vram_reserved_gb": round(peak_reserved, 3) if peak_reserved is not None else None,
        "first_step_loss": step_losses[0] if step_losses else None,
        "last_step_loss": step_losses[-1] if step_losses else None,
        "losses": step_losses,
        "nonfinite_losses": nonfinite_losses,
        "amp_skipped_steps": amp_skipped_steps,
        "skipped_large_batches": skipped_large_batches,
        "amp": args.amp,
        "grad_checkpointing": args.grad_checkpointing,
        "ema": args.ema,
        "init": init_info,
        "resumed_from": resumed_from,
        "data": data_stats,
        "checkpoint": str(output_dir / "model_last.pt"),
        "config": vars(args),
    }
    summary_path = output_dir / "run_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    history_path = output_dir / f"run_summary_{start_step}_to_{global_step}.json"
    history_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Done: step {start_step}->{global_step} reason={stop_reason} elapsed={run_elapsed:.1f}s "
        f"peak_vram={summary['peak_vram_alloc_gb']}GB ckpt={summary['checkpoint']}",
        flush=True,
    )
    if stop_reason == "interrupted":
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
