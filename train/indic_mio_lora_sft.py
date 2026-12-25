#!/usr/bin/env python3
"""Bounded LoRA conditional-SFT trainer for SPRINGLab/Indic-Mio (Qwen3-0.6B).

Each example is ChatML prompt (text + optional emotion tag at sentence end)
followed by 25 Hz MioCodec speech token IDs (`151669 + code`) and EOS
(`<|im_end|>` = 151645). Loss is masked to the speech-token/EOS completion
only. Base weights stay frozen; LoRA adapters are saved per epoch and for the
best dev-loss checkpoint.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import pathlib
import random
import time

import torch

MIO_MODEL_ID = "SPRINGLab/Indic-Mio"
MIO_MODEL_REV = "25feace00ca76c71c40b1e8d921fd3c2943c545e"
SPEECH_OFFSET = 151669
NUM_SPEECH_CODES = 12800
EOS_ID = 151645
TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_features(path: pathlib.Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"ERROR: no features in {path}")
    return rows


def validate_row(r: dict) -> None:
    p, t = r["prompt_ids"], r["target_ids"]
    if not p or not t:
        raise SystemExit(f"ERROR: empty prompt/target for {r.get('id')}")
    if t[-1] != EOS_ID:
        raise SystemExit(f"ERROR: target does not end with EOS for {r.get('id')}")
    for tid in t[:-1]:
        if not (SPEECH_OFFSET <= tid < SPEECH_OFFSET + NUM_SPEECH_CODES):
            raise SystemExit(f"ERROR: target token {tid} out of speech range for {r.get('id')}")
    if any(SPEECH_OFFSET <= tid < SPEECH_OFFSET + NUM_SPEECH_CODES for tid in p):
        raise SystemExit(f"ERROR: prompt contains speech target token for {r.get('id')}")
    if p[-1] != 198 or 151644 not in p:
        raise SystemExit(
            f"ERROR: prompt does not end with ChatML assistant generation header for {r.get('id')}: tail={p[-4:]}"
        )


def make_batch(batch: list[dict], pad_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    lengths = [len(r["prompt_ids"]) + len(r["target_ids"]) for r in batch]
    max_len = max(lengths)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    target_tokens = 0
    for i, r in enumerate(batch):
        p, t = r["prompt_ids"], r["target_ids"]
        n = len(p) + len(t)
        input_ids[i, :n] = torch.tensor(p + t, dtype=torch.long)
        attention_mask[i, :n] = 1
        labels[i, len(p) : n] = torch.tensor(t, dtype=torch.long)
        target_tokens += len(t)
    return input_ids, attention_mask, labels, target_tokens


def make_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.inference_mode()
def eval_loss(model, rows: list[dict], pad_id: int, batch_size: int, device: str, amp_dtype) -> dict:
    model.eval()
    ordered = sorted(rows, key=lambda r: len(r["prompt_ids"]) + len(r["target_ids"]))
    total_nll = 0.0
    total_tokens = 0
    batches = 0
    for i in range(0, len(ordered), batch_size):
        batch = ordered[i : i + batch_size]
        input_ids, attention_mask, labels, ntok = make_batch(batch, pad_id)
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = out.loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite dev loss at batch {batches}")
        total_nll += float(loss.detach().float().item()) * ntok
        total_tokens += ntok
        batches += 1
    mean_loss = total_nll / max(1, total_tokens)
    return {
        "loss": round(mean_loss, 6),
        "ppl": round(math.exp(min(20.0, mean_loss)), 4),
        "target_tokens": total_tokens,
        "batches": batches,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="/content/indic-mio-train/features.jsonl")
    ap.add_argument("--out-dir", default="/content/indic-mio-train/run1")
    ap.add_argument("--model-id", default=MIO_MODEL_ID)
    ap.add_argument("--model-rev", default=MIO_MODEL_REV)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=0, help="Override optimizer steps (smoke/pilot)")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=30)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--emotion-repeat", type=int, default=2, help="1=no repeat, 2=2x copies of emotion-tagged rows in train")
    ap.add_argument("--dev-batch-size", type=int, default=8)
    ap.add_argument(
        "--max-total-tokens",
        type=int,
        default=320,
        help="Drop rows whose prompt+target exceeds this token cap (T4 memory safety; 320 kept peak 8.1 GiB with expandable_segments); 0 disables",
    )
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--save-epochs", default="1,2")
    ap.add_argument("--amp", choices=["bf16", "none"], default="bf16")
    ap.add_argument("--grad-checkpointing", choices=["on", "off"], default="on")
    ap.add_argument("--no-save-optimizer", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("ERROR: CUDA GPU required for Indic-Mio LoRA training.")
    if args.epochs < 1 or args.batch_size < 1 or args.grad_accum < 1:
        raise SystemExit("ERROR: invalid epochs/batch/accum values.")

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    features_path = pathlib.Path(args.features)
    rows = load_features(features_path)
    for r in rows:
        validate_row(r)
    rows_input = len(rows)
    rows_dropped_cap = 0
    if args.max_total_tokens > 0:
        kept = [
            r for r in rows
            if len(r["prompt_ids"]) + len(r["target_ids"]) <= args.max_total_tokens
        ]
        rows_dropped_cap = len(rows) - len(kept)
        rows = kept
        if not rows:
            raise SystemExit("ERROR: all rows dropped by --max-total-tokens cap.")

    train_rows = [r for r in rows if r["split"] == "train"]
    dev_rows = [r for r in rows if r["split"] == "dev"]
    if not train_rows or not dev_rows:
        raise SystemExit(f"ERROR: split empty train={len(train_rows)} dev={len(dev_rows)}")

    emotion_styles = {"HAPPY", "SAD", "ANGER", "DISGUST", "FEAR", "SURPRISE"}
    effective_train = list(train_rows)
    if args.emotion_repeat > 1:
        for _ in range(args.emotion_repeat - 1):
            effective_train.extend(r for r in train_rows if r["style"].upper() in emotion_styles)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=args.model_rev)
    pad_id = int(tokenizer.pad_token_id)
    if pad_id != 151643:
        pad_id = int(tokenizer.eos_token_id)
    speech_id_check = tokenizer.convert_tokens_to_ids("<|s_0|>")
    if int(speech_id_check) != SPEECH_OFFSET:
        raise SystemExit(f"ERROR: speech token layout mismatch: {speech_id_check}")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.reset_peak_memory_stats()
    t_load = time.time()
    base = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        revision=args.model_rev,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    base.config.use_cache = False
    if args.grad_checkpointing == "on":
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(base, lora_cfg)
    if args.grad_checkpointing == "on":
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:
            base.enable_input_require_grads()
    model.config.use_cache = False
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    trainable_params = sum(p.numel() for _, p in trainable)
    total_params = sum(p.numel() for p in model.parameters())
    if trainable_params == 0:
        raise SystemExit("ERROR: zero trainable LoRA parameters.")
    load_s = round(time.time() - t_load, 2)
    print(
        f"Loaded {args.model_id}@{args.model_rev[:8]} in {load_s}s | trainable={trainable_params:,} "
        f"({100.0 * trainable_params / total_params:.3f}% of {total_params:,}) | "
        f"train={len(train_rows)} effective={len(effective_train)} dev={len(dev_rows)} "
        f"(rows_input={rows_input}, dropped_by_token_cap={rows_dropped_cap}, cap={args.max_total_tokens})",
        flush=True,
    )
    print("Sample trainable parameter tensors:", [n for n, _ in trainable[:8]], flush=True)

    amp_dtype = torch.bfloat16 if args.amp == "bf16" else None
    optimizer = torch.optim.AdamW(
        [p for _, p in trainable],
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )
    steps_per_epoch = math.ceil(len(effective_train) / (args.batch_size * args.grad_accum))
    plan_total_steps = steps_per_epoch * args.epochs
    total_steps = args.max_steps if args.max_steps > 0 else plan_total_steps
    warmup = min(args.warmup_steps, max(1, total_steps // 10))
    scheduler = make_scheduler(optimizer, total_steps, warmup)
    print(
        f"Plan: {steps_per_epoch} opt steps/epoch x {args.epochs} = {plan_total_steps}; "
        f"running {total_steps} steps | bs={args.batch_size} accum={args.grad_accum} lr={args.lr} "
        f"warmup={warmup} amp={args.amp} gc={args.grad_checkpointing}",
        flush=True,
    )

    save_epochs = {int(x) for x in args.save_epochs.split(",") if x.strip()}
    rng = random.Random(args.seed)
    history: list[dict] = []
    step = 0
    micro = 0
    epoch = 0
    train_start = time.time()
    nonfinite = 0
    amp_skipped = 0
    opt_skipped = 0
    tokens_seen = 0
    last_log_time = time.time()
    last_log_step = 0
    best_dev = float("inf")
    best_epoch = None

    train_lengths = [len(r["prompt_ids"]) + len(r["target_ids"]) for r in effective_train]
    while step < total_steps:
        epoch += 1
        if epoch > args.epochs and args.max_steps == 0:
            break
        # Length-bucketed batching: sort by length, shuffle blocks and within
        # blocks, so padding waste is small while sample order stays random.
        order_by_len = sorted(range(len(effective_train)), key=lambda i: train_lengths[i])
        window = args.batch_size * 8
        blocks = [order_by_len[i : i + window] for i in range(0, len(order_by_len), window)]
        rng.shuffle(blocks)
        order = []
        for blk in blocks:
            rng.shuffle(blk)
            order.extend(blk)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        pending = 0
        batches_total = math.ceil(len(order) / args.batch_size)
        batches_done = 0
        for start in range(0, len(order), args.batch_size):
            if step >= total_steps:
                break
            batches_done += 1
            batch = [effective_train[i] for i in order[start : start + args.batch_size]]
            input_ids, attention_mask, labels, ntok = make_batch(batch, pad_id)
            input_ids = input_ids.to("cuda", non_blocking=True)
            attention_mask = attention_mask.to("cuda", non_blocking=True)
            labels = labels.to("cuda", non_blocking=True)
            try:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                    out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    loss = out.loss
                if not torch.isfinite(loss):
                    nonfinite += 1
                    print(f"WARN non-finite loss at step {step + 1} micro {micro}; skipping", flush=True)
                    optimizer.zero_grad(set_to_none=True)
                    pending = 0
                    micro += 1
                    continue
                (loss / args.grad_accum).backward()
                pending += 1
                micro += 1
                tokens_seen += ntok
            except torch.cuda.OutOfMemoryError as exc:
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                raise SystemExit(f"ERROR: CUDA OOM at step {step + 1}: {exc}") from exc
            if pending < args.grad_accum:
                continue

            grad_norm = torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
            if not torch.isfinite(grad_norm):
                opt_skipped += 1
                nonfinite += 1
                print(f"WARN non-finite grad norm at step {step + 1}; skipping optimizer step", flush=True)
                optimizer.zero_grad(set_to_none=True)
                pending = 0
                step += 1
                scheduler.step()
                continue
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            pending = 0
            if step % args.log_every == 0 or step == 1 or step == total_steps:
                now = time.time()
                elapsed_window = max(1e-6, now - last_log_time)
                steps_window = max(1, step - last_log_step)
                lr_now = optimizer.param_groups[0]["lr"]
                peak = torch.cuda.max_memory_allocated() / (1024**3)
                print(
                    f"step {step}/{total_steps} epoch {epoch} loss={float(loss.detach().float().item()):.4f} "
                    f"lr={lr_now:.3e} s/step={elapsed_window / steps_window:.3f} "
                    f"tokens={tokens_seen} peak_alloc={peak:.2f}GiB grad_norm={float(grad_norm):.3f}",
                    flush=True,
                )
                last_log_time = now
                last_log_step = step
        # Flush a partial gradient-accumulation tail at epoch end so a whole
        # epoch always consumes all of its batches.
        if pending > 0 and step < total_steps:
            grad_norm = torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
            if not torch.isfinite(grad_norm):
                opt_skipped += 1
                nonfinite += 1
                print(f"WARN non-finite grad norm at tail step {step + 1}; skipping optimizer step", flush=True)
                optimizer.zero_grad(set_to_none=True)
                pending = 0
                step += 1
                scheduler.step()
            else:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                pending = 0
                step += 1
                print(
                    f"step {step}/{total_steps} epoch {epoch} tail-flush lr={optimizer.param_groups[0]['lr']:.3e} "
                    f"peak_alloc={torch.cuda.max_memory_allocated() / (1024**3):.2f}GiB grad_norm={float(grad_norm):.3f}",
                    flush=True,
                )
        if step >= total_steps and batches_done < batches_total:
            break

        dev = eval_loss(model, dev_rows, pad_id, args.dev_batch_size, "cuda", amp_dtype)
        is_best = dev["loss"] < best_dev
        if is_best:
            best_dev = dev["loss"]
            best_epoch = epoch
        hist = {
            "epoch": epoch,
            "opt_step": step,
            "dev_loss": dev["loss"],
            "dev_ppl": dev["ppl"],
            "dev_tokens": dev["target_tokens"],
            "best": bool(is_best),
            "elapsed_s": round(time.time() - train_start, 2),
            "peak_vram_alloc_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
            "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / (1024**3), 3),
        }
        history.append(hist)
        print(f"EPOCH {epoch} DONE dev: {json.dumps(hist)}", flush=True)
        if epoch in save_epochs or is_best or epoch == args.epochs or args.max_steps > 0:
            ckpt_dir = out_dir / f"checkpoint-epoch-{epoch}"
            model.save_pretrained(str(ckpt_dir))
            (ckpt_dir / "dev_metrics.json").write_text(
                json.dumps(hist, indent=2) + "\n", encoding="utf-8"
            )
            print(f"Saved adapter checkpoint -> {ckpt_dir}", flush=True)
            if is_best:
                best_dir = out_dir / "best"
                model.save_pretrained(str(best_dir))
                (best_dir / "best_metrics.json").write_text(
                    json.dumps(hist, indent=2) + "\n", encoding="utf-8"
                )
                print(f"Saved new best adapter -> {best_dir}", flush=True)
        # If max_steps stopped mid-epoch, do not loop into another epoch.
        if args.max_steps > 0:
            break

    # Guarantee a best adapter exists even if a checkpoint save was skipped.
    if not (out_dir / "best").exists():
        model.save_pretrained(str(out_dir / "best"))
        (out_dir / "best" / "best_metrics.json").write_text(
            json.dumps(history[-1] if history else {}, indent=2) + "\n", encoding="utf-8"
        )

    elapsed = round(time.time() - train_start, 2)
    state = {
        "schema": "indic_mio_lora_sft_state_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "ok" if nonfinite == 0 and opt_skipped == 0 and step > 0 else "degraded",
        "model_id": args.model_id,
        "model_rev": args.model_rev,
        "features_path": str(features_path),
        "features_sha256": sha256_file(features_path),
        "args": vars(args),
        "train_rows": len(train_rows),
        "effective_train_rows": len(effective_train),
        "dev_rows": len(dev_rows),
        "rows_input": rows_input,
        "rows_dropped_by_token_cap": rows_dropped_cap,
        "max_total_tokens_cap": args.max_total_tokens,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "plan_total_steps": plan_total_steps,
        "total_steps_run": step,
        "epochs_completed": history[-1]["epoch"] if history else 0,
        "history": history,
        "best_epoch": best_epoch,
        "best_dev_loss": round(best_dev, 6) if best_epoch is not None else None,
        "nonfinite_losses": nonfinite,
        "amp_skipped": amp_skipped,
        "optimizer_skipped": opt_skipped,
        "tokens_seen": tokens_seen,
        "train_elapsed_s": elapsed,
        "seconds_per_optimizer_step": round(elapsed / max(1, step), 4),
        "peak_vram_alloc_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
        "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / (1024**3), 3),
        "load_elapsed_s": load_s,
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
    }
    (out_dir / "trainer_state.json").write_text(
        json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Indic-Mio LoRA SFT Run Report",
        "",
        f"- Status: `{state['status']}` | GPU: `{state['gpu_name']}`",
        f"- Base: `{args.model_id}@{args.model_rev}` (bf16, frozen) + LoRA r={args.lora_r} α={args.lora_alpha} dropout={args.lora_dropout}",
        f"- Train rows: {len(train_rows)} raw, {len(effective_train)} effective (emotion-repeat={args.emotion_repeat}); dev rows: {len(dev_rows)}",
        f"- Token-cap filter: input {rows_input} rows, dropped {rows_dropped_cap} rows above {args.max_total_tokens} prompt+target tokens",
        f"- Trainable params: {trainable_params:,} / {total_params:,}",
        f"- Optimizer steps: {step} / {plan_total_steps} planned | epochs completed: {state['epochs_completed']} | bs={args.batch_size} x accum={args.grad_accum} | lr={args.lr} | amp={args.amp}",
        f"- Best epoch: {best_epoch} | best dev loss: {state['best_dev_loss']}",
        f"- Non-finite losses: {nonfinite} | optimizer skipped: {opt_skipped}",
        f"- Elapsed: {elapsed} s | s/optimizer-step: {state['seconds_per_optimizer_step']} | peak VRAM: {state['peak_vram_alloc_gb']} / {state['peak_vram_reserved_gb']} GiB",
        f"- Features SHA-256: `{state['features_sha256']}`",
        "",
        "## Epoch history",
        "",
        "| Epoch | Step | Dev loss | Dev ppl | Best | Elapsed s | Peak alloc GiB |",
        "| ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for h in history:
        lines.append(
            f"| {h['epoch']} | {h['opt_step']} | {h['dev_loss']} | {h['dev_ppl']} | "
            f"{'yes' if h['best'] else ''} | {h['elapsed_s']} | {h['peak_vram_alloc_gb']} |"
        )
    (out_dir / "TRAIN_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return 0 if state["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
