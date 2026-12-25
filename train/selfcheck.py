#!/usr/bin/env python3
"""Local CPU self-check for the bounded IndicF5 fine-tune toolkit.

Runs real scripts in a temporary workdir:
  1. manifest structure/content checks
  2. local Rasa parquet -> fetch_slice -> prepare_dataset -> upstream F5 dataset loader
  3. colab_smoke --dry-run (no downloads)
  4. tiny DiT (dim=64, depth=2) train with EMA + grad checkpointing, 2+2 resume,
     and tiny export round-trip
  5. optional --include-heavy: real base safetensors -> convert_checkpoint meta
     verification -> export_indicf5 full round-trip tensor comparison (~2.7 GB temp)

Never downloads audio, never needs CUDA. Synthetic tiny model is only for loop
validation; it is not an IndicF5 quality result.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

TINY_BUILD_CODE = r"""
import os, shutil, sys, torch
from pathlib import Path
from safetensors.torch import save_file

sys.path.insert(0, os.environ["SC_F5_SRC"])
from f5_tts.model import CFM, DiT
from f5_tts.model.utils import get_tokenizer

real_base = Path(os.environ["SC_REAL_BASE"])
tiny_init = Path(os.environ["SC_TINY_INIT"])
tiny_base = Path(os.environ["SC_TINY_BASE"])
for p in (tiny_init.parent, tiny_base / "checkpoints"):
    p.mkdir(parents=True, exist_ok=True)
vmap, vsize = get_tokenizer(str(real_base / "checkpoints" / "vocab.txt"), "custom")
mel = dict(n_fft=1024, hop_length=256, win_length=1024, n_mel_channels=100, target_sample_rate=24000, mel_spec_type="vocos")
torch.manual_seed(1234)
model = CFM(
    transformer=DiT(dim=64, depth=2, heads=4, ff_mult=2, text_dim=32, conv_layers=1, text_num_embeds=vsize, mel_dim=100),
    mel_spec_kwargs=mel,
    vocab_char_map=vmap,
)
torch.save({"model_state_dict": model.state_dict()}, str(tiny_init))
sd = {"ema_model._orig_mod." + k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
sd["vocoder._orig_mod.head.weight"] = torch.arange(12, dtype=torch.float32).reshape(3, 4)
sd["vocoder._orig_mod.head.bias"] = torch.ones(3)
save_file(sd, str(tiny_base / "model.safetensors"), metadata={"format": "pt"})
shutil.copy2(real_base / "config.json", tiny_base / "config.json")
shutil.copy2(real_base / "checkpoints" / "vocab.txt", tiny_base / "checkpoints" / "vocab.txt")
print("built tiny model params", sum(p.numel() for p in model.parameters()), "keys", len(sd))
"""

F5_LOADER_CODE = r"""
import json, os, sys
sys.path.insert(0, os.environ["SC_F5_SRC"])
from f5_tts.model.dataset import load_dataset

prepared = os.environ["SC_PREPARED"]
mel = dict(n_fft=1024, hop_length=256, win_length=1024, n_mel_channels=100, target_sample_rate=24000, mel_spec_type="vocos")
ds = load_dataset("selfcheck", "custom", data_dir=prepared, mel_spec_kwargs=mel)
info = {
    "rows": len(ds),
    "columns": list(ds.data.column_names),
    "frame_len_first": round(float(ds.get_frame_len(0)), 2),
    "duration_first": float(ds.data[0]["duration"]),
    "first_text_chars": len(ds.data[0]["text"]),
}
assert info["rows"] == 6, info
assert info["frame_len_first"] > 0, info
assert info["columns"] == ["audio_path", "text", "duration"], info
print(json.dumps(info))
"""

TINY_VALIDATE_CODE = r"""
import importlib.util, json, os, sys, torch
from pathlib import Path
from safetensors.torch import load_file

sys.path.insert(0, os.environ["SC_F5_SRC"])
from f5_tts.model import CFM, DiT
from f5_tts.model.utils import get_tokenizer

def load(name, path):
    return torch.load(str(path), map_location="cpu", weights_only=True)

full = Path(os.environ["SC_FULL_DIR"])
split = Path(os.environ["SC_SPLIT_DIR"])
a = load("full", full / "model_last.pt")
b = load("split", split / "model_last.pt")
model_diff = max((a["model_state_dict"][k].float() - b["model_state_dict"][k].float()).abs().max().item() for k in a["model_state_dict"])
ema_diff = max(
    (a["ema_model_state_dict"][k].float() - b["ema_model_state_dict"][k].float()).abs().max().item()
    for k in a["ema_model_state_dict"]
    if torch.is_tensor(a["ema_model_state_dict"][k])
)
def losses(run_dir):
    rows = [json.loads(x) for x in (run_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    return [r["loss"] for r in rows if r["event"] == "step"]
la, lb = losses(full), losses(split)
loss_diff = max(abs(x - y) for x, y in zip(la, lb)) if la and lb else None

report = {
    "full_step": a["step"],
    "split_step": b["step"],
    "full_micro_batches": a.get("micro_batches_consumed"),
    "split_micro_batches": b.get("micro_batches_consumed"),
    "full_losses": la,
    "split_losses": lb,
    "loss_max_abs_diff": loss_diff,
    "model_max_abs_diff": model_diff,
    "ema_max_abs_diff": ema_diff,
    "scheduler_equal": a["scheduler_state_dict"] == b["scheduler_state_dict"],
    "rng_cpu_equal": torch.equal(a["rng_state"]["cpu"], b["rng_state"]["cpu"]),
    "resume_summary": json.loads((split / "run_summary.json").read_text(encoding="utf-8")),
}
assert a["step"] == 4 and b["step"] == 4, report
assert a["micro_batches_consumed"] == 8 and b["micro_batches_consumed"] == 8, report
assert loss_diff is not None and loss_diff <= 1e-4, report
assert model_diff <= 1e-3 and ema_diff <= 1e-3, report
assert report["scheduler_equal"] and report["rng_cpu_equal"], report
assert report["resume_summary"]["start_step"] == 2 and report["resume_summary"]["end_step"] == 4, report

# Tiny export validation
export_dir = Path(os.environ["SC_TINY_EXPORT"])
tiny_base = Path(os.environ["SC_TINY_BASE"])
exported = load_file(str(export_dir / "model.safetensors"))
base = load_file(str(tiny_base / "model.safetensors"))
ema = a["ema_model_state_dict"]
ema_keys = [k for k in ema if k.startswith("ema_model.") and k not in {"ema_model.initted", "ema_model.step"}]
export_checks = {
    "keys_equal_base": set(exported) == set(base),
    "vocoder_equal_base": all(torch.equal(exported[k], base[k]) for k in base if not k.startswith("ema_model._orig_mod.transformer.")),
    "transformer_equal_ema": all(torch.equal(exported["ema_model._orig_mod." + k[len("ema_model."):]], ema[k]) for k in ema_keys),
    "transformer_keys": len(ema_keys),
    "total_keys": len(exported),
}
assert all(export_checks[k] for k in ["keys_equal_base", "vocoder_equal_base", "transformer_equal_ema"]), export_checks
assert export_checks["transformer_keys"] == 54 and export_checks["total_keys"] == 56, export_checks

# Round-trip export -> fresh CFM via trainer's loader
train_py = Path(os.environ["SC_TRAIN_DIR"]) / "indicf5_finetune.py"
spec = importlib.util.spec_from_file_location("indicf5_finetune_selfcheck", str(train_py))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
vmap, vsize = get_tokenizer(str(tiny_base / "checkpoints" / "vocab.txt"), "custom")
mel = dict(n_fft=1024, hop_length=256, win_length=1024, n_mel_channels=100, target_sample_rate=24000, mel_spec_type="vocos")
fresh = CFM(
    transformer=DiT(dim=64, depth=2, heads=4, ff_mult=2, text_dim=32, conv_layers=1, text_num_embeds=vsize, mel_dim=100),
    mel_spec_kwargs=mel,
    vocab_char_map=vmap,
)
load_info = mod.load_safetensors_weights(fresh, export_dir / "model.safetensors")
report["export"] = export_checks
report["roundtrip_load"] = load_info
print(json.dumps(report))
"""

FULL_EXPORT_COMPARE_CODE = r"""
import json, os, torch
from pathlib import Path
from safetensors import safe_open

base = Path(os.environ["SC_REAL_BASE"]) / "model.safetensors"
out = Path(os.environ["SC_FULL_EXPORT"]) / "model.safetensors"
with safe_open(str(base), framework="pt", device="cpu") as a, safe_open(str(out), framework="pt", device="cpu") as b:
    ka, kb = set(a.keys()), set(b.keys())
    mismatches = [k for k in sorted(ka) if not torch.equal(a.get_tensor(k), b.get_tensor(k))] if ka == kb else []
    info = {
        "base_keys": len(ka),
        "export_keys": len(kb),
        "keys_equal": ka == kb,
        "value_mismatches": len(mismatches),
        "output_bytes": out.stat().st_size,
    }
assert info["keys_equal"] and info["value_mismatches"] == 0, info
assert info["base_keys"] == 447 and info["output_bytes"] == 1402789408, info
print(json.dumps(info))
"""


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_last_json(stdout: str) -> Any:
    lines = [line for line in stdout.splitlines() if line.strip()]
    for line in reversed(lines):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    raise RuntimeError(f"no JSON line found in output tail: {lines[-5:]}")


class Runner:
    def __init__(self) -> None:
        self.checks: dict[str, Any] = {}
        self.env = os.environ.copy()
        self.env["PYTHONUTF8"] = "1"
        self.env["PYTHONIOENCODING"] = "utf-8"
        self.env.pop("HF_TOKEN", None)

    def run(
        self,
        name: str,
        cmd: list[Any],
        *,
        extra_env: dict[str, str] | None = None,
        expect_rc: int = 0,
    ) -> dict[str, Any]:
        cmd = [str(x) for x in cmd]
        env = self.env.copy()
        if extra_env:
            env.update({k: str(v) for k, v in extra_env.items()})
        started = time.monotonic()
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
        elapsed = round(time.monotonic() - started, 2)
        tail = "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-12:])
        if proc.returncode != expect_rc:
            raise RuntimeError(f"{name} failed rc={proc.returncode} ({elapsed}s)\nCMD: {' '.join(cmd)}\n{tail}")
        print(f"[ok] {name} ({elapsed}s)", flush=True)
        return {"returncode": proc.returncode, "elapsed_s": elapsed, "stdout": proc.stdout, "stderr": proc.stderr, "tail": tail}

    def record(self, name: str, data: dict[str, Any]) -> None:
        self.checks[name] = data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", default=str(Path(tempfile.gettempdir()) / "voxforge-train-selfcheck"))
    parser.add_argument("--f5-src", default=os.environ.get("INDICF5_F5_SRC", r"C:\Windows\Temp\opencode\indicf5-git"))
    parser.add_argument("--base-dir", default=str(REPO / "models" / "indicf5-base"))
    parser.add_argument("--parquet", default=str(REPO / "data" / "rasa" / "Malayalam" / "test-00000-of-00007.parquet"))
    parser.add_argument("--include-heavy", action="store_true", help="Also run full 1.4GB convert + export round-trip")
    parser.add_argument("--report-out", default=str(HERE / "selfcheck_report.json"))
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    workdir = Path(args.workdir).resolve()
    f5_src = Path(args.f5_src).resolve()
    base_dir = Path(args.base_dir).resolve()
    parquet = Path(args.parquet).resolve()
    if not (f5_src / "f5_tts").is_dir():
        raise SystemExit(f"ERROR: --f5-src is not a pinned IndicF5 checkout: {f5_src}")
    for required in (base_dir / "config.json", base_dir / "checkpoints" / "vocab.txt", base_dir / "model.safetensors"):
        if not required.exists():
            raise SystemExit(f"ERROR: missing base model file: {required}")
    if not parquet.exists():
        raise SystemExit(f"ERROR: local Rasa parquet not found: {parquet}")
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)

    runner = Runner()
    report: dict[str, Any] = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "workdir": str(workdir),
        "f5_src": str(f5_src),
        "base_dir": str(base_dir),
        "parquet": str(parquet),
        "checks": runner.checks,
        "ok": False,
    }
    train_py = HERE / "indicf5_finetune.py"

    try:
        # 1. Manifest ---------------------------------------------------------
        manifest = load_json(HERE / "slice_manifest.json")
        langs = manifest["languages"]
        stage_names = ["stage_a_clone", "stage_b_style", "heldout_style", "heldout_speaker", "dialect_indicvoices", "dialect_vaani"]
        missing_fields = [
            [e["language"], sn, field]
            for e in langs
            for sn in stage_names
            for field, ok in (e["stages"][sn].get("schema_has_fields") or {}).items()
            if not ok
        ]
        assert manifest["schema_version"] == 1 and len(langs) == 11, len(langs)
        assert set(manifest["datasets"]) == {"rasa", "indicvoices_r", "indicvoices", "vaani"}
        assert all(manifest["datasets"][k]["license"] == "cc-by-4.0" for k in manifest["datasets"])
        assert not missing_fields, missing_fields
        assert manifest["profiles"]["train_slice"]["total_bytes"] > 0
        assert manifest["profiles"]["dialect_pool"]["total_bytes"] > 0
        runner.record(
            "manifest",
            {
                "languages": len(langs),
                "datasets": {k: {"repo_id": v["repo_id"], "revision": v["revision"], "gated": v["gated"], "license": v["license"]} for k, v in manifest["datasets"].items()},
                "train_slice_gb": manifest["profiles"]["train_slice"]["total_gb"],
                "dialect_pool_gb": manifest["profiles"]["dialect_pool"]["total_gb"],
                "schema_missing_fields": missing_fields,
                "generated_at": manifest["generated_at"],
            },
        )
        print(f"[ok] manifest ({len(langs)} languages, no missing schema fields)", flush=True)

        # 2. Parquet fetch -> prepare -> upstream F5 loader -------------------
        raw_dir = workdir / "raw_slice"
        prepared_dir = workdir / "prepared" / "malayalam_test"
        fetch = runner.run(
            "fetch_slice parquet",
            [
                sys.executable, HERE / "fetch_slice.py",
                "--source", "parquet", "--parquet", parquet,
                "--kind", "rasa", "--dataset", "ai4bharat/Rasa",
                "--config", "Malayalam", "--language", "Malayalam", "--split", "test",
                "--out", raw_dir, "--max-clips", "6", "--max-scan-rows", "484",
                "--min-duration", "2.0", "--max-duration", "8.0",
                "--styles", "HAPPY,ANGER,SAD,CONV,WIKI,NEWS",
                "--max-per-speaker", "0", "--seed", "666", "--require-full",
            ],
        )
        fetch_report = load_json(raw_dir / "fetch_report.json")
        assert fetch_report["saved_clips"] == 6 and fetch_report["shortfall"] == 0, fetch_report
        assert len(fetch_report["styles"]) == 6, fetch_report
        prep = runner.run(
            "prepare_dataset",
            [sys.executable, HERE / "prepare_dataset.py", "--input", raw_dir, "--out", prepared_dir],
        )
        prep_stats = load_json(prepared_dir / "stats.json")
        assert prep_stats["rows"] == 6 and prep_stats["sample_rate"] == 24000 and prep_stats["channels"] == 1, prep_stats
        assert (prepared_dir / "raw" / "dataset_info.json").exists() or (prepared_dir / "raw").is_dir()
        f5 = runner.run(
            "f5 CustomDatasetPath loader",
            [sys.executable, "-c", F5_LOADER_CODE],
            extra_env={"SC_F5_SRC": f5_src, "SC_PREPARED": prepared_dir},
        )
        loader_info = parse_last_json(f5["stdout"])
        runner.record(
            "fetch_prepare_loader",
            {
                "fetch_saved_clips": fetch_report["saved_clips"],
                "fetch_styles": fetch_report["styles"],
                "fetch_duration_s": fetch_report["duration_s"],
                "fetch_total_seconds": fetch_report["total_seconds"],
                "prepare_rows": prep_stats["rows"],
                "prepare_total_hours": prep_stats["total_hours"],
                "prepare_dropped": prep_stats["dropped"],
                "f5_loader": loader_info,
                "fetch_elapsed_s": fetch["elapsed_s"],
                "prepare_elapsed_s": prep["elapsed_s"],
            },
        )

        # 3. colab_smoke dry-run (no downloads) -------------------------------
        dry = runner.run(
            "colab_smoke --dry-run",
            [sys.executable, HERE / "colab_smoke.py", "--dry-run", "--workdir", workdir / "smoke_dry"],
        )
        dry_start = dry["stdout"].find("{")
        dry_info = json.loads(dry["stdout"][dry_start:])
        assert dry_info["dry_run"] is True and not dry_info["missing_scripts"], dry_info
        runner.record("colab_smoke_dry_run", {"missing_scripts": dry_info["missing_scripts"], "cuda_available": dry_info["cuda_available"]})

        # 4. Tiny model train + resume + export --------------------------------
        tiny_init = workdir / "tiny_init.pt"
        tiny_base = workdir / "tiny_base"
        build = runner.run(
            "build tiny model/base",
            [sys.executable, "-c", TINY_BUILD_CODE],
            extra_env={"SC_F5_SRC": f5_src, "SC_REAL_BASE": base_dir, "SC_TINY_INIT": tiny_init, "SC_TINY_BASE": tiny_base},
        )
        tiny_params = build["tail"].strip()
        tiny_common = [
            sys.executable, train_py,
            "--f5-src", f5_src,
            "--data-dir", prepared_dir,
            "--vocab", base_dir / "checkpoints" / "vocab.txt",
            "--init-ckpt", tiny_init,
            "--save-every", "2",
            "--batch-size-type", "sample", "--sample-batch-size", "2", "--grad-accum", "2",
            "--schedule-steps", "4", "--lr", "1e-5", "--warmup-steps", "2",
            "--dim", "64", "--depth", "2", "--heads", "4", "--ff-mult", "2", "--text-dim", "32", "--conv-layers", "1",
            "--amp", "none", "--grad-checkpointing", "--ema", "--seed", "666",
        ]
        full_dir = workdir / "tiny_full"
        split_dir = workdir / "tiny_split"
        runner.run("tiny train full 4 steps", tiny_common + ["--output-dir", full_dir, "--max-steps", "4"])
        # Train phase 1 with the same LR-schedule horizon but stop at step 2.
        runner.run("tiny train split phase 1 (2 steps)", tiny_common + ["--output-dir", split_dir, "--max-steps", "2"])
        phase1 = load_json(split_dir / "run_summary.json")
        assert phase1["start_step"] == 0 and phase1["end_step"] == 2 and phase1["stop_reason"] == "max_steps", phase1
        # Resume to 4. Never overwrite a fresh run silently: also check refuse path once.
        refused = runner.run(
            "fresh run refuses existing model_last.pt",
            tiny_common + ["--output-dir", split_dir, "--max-steps", "4"],
            expect_rc=1,
        )
        assert "already exists" in (refused["stdout"] + refused["stderr"]), refused["tail"]
        runner.run("tiny train split phase 2 resume (2->4)", tiny_common + ["--output-dir", split_dir, "--max-steps", "4", "--resume"])
        tiny_export = workdir / "tiny_export"
        export_run = runner.run(
            "tiny export",
            [
                sys.executable, HERE / "export_indicf5.py",
                "--checkpoint", full_dir / "model_last.pt",
                "--base-dir", tiny_base,
                "--out-dir", tiny_export,
                "--weights", "ema",
            ],
        )
        validate = runner.run(
            "tiny resume/export validation",
            [sys.executable, "-c", TINY_VALIDATE_CODE],
            extra_env={
                "SC_F5_SRC": f5_src,
                "SC_FULL_DIR": full_dir,
                "SC_SPLIT_DIR": split_dir,
                "SC_TINY_BASE": tiny_base,
                "SC_TINY_EXPORT": tiny_export,
                "SC_TRAIN_DIR": HERE,
            },
        )
        tiny_info = parse_last_json(validate["stdout"])
        runner.record(
            "tiny_train_resume_export",
            {
                "tiny_model": tiny_params,
                "phase1_summary": {k: phase1.get(k) for k in ["start_step", "end_step", "new_steps", "stop_reason", "first_step_loss", "last_step_loss"]},
                "full_losses": tiny_info["full_losses"],
                "split_losses": tiny_info["split_losses"],
                "loss_max_abs_diff": tiny_info["loss_max_abs_diff"],
                "model_max_abs_diff": tiny_info["model_max_abs_diff"],
                "ema_max_abs_diff": tiny_info["ema_max_abs_diff"],
                "scheduler_equal": tiny_info["scheduler_equal"],
                "rng_cpu_equal": tiny_info["rng_cpu_equal"],
                "full_step": tiny_info["full_step"],
                "split_step": tiny_info["split_step"],
                "full_micro_batches": tiny_info["full_micro_batches"],
                "split_micro_batches": tiny_info["split_micro_batches"],
                "resume_summary": {k: tiny_info["resume_summary"].get(k) for k in ["start_step", "end_step", "new_steps", "stop_reason", "schedule_steps", "first_step_loss", "last_step_loss"]},
                "export": tiny_info["export"],
                "roundtrip_load": tiny_info["roundtrip_load"],
                "export_elapsed_s": export_run["elapsed_s"],
            },
        )

        # 5. Optional heavy: real base convert + full export round-trip --------
        if args.include_heavy:
            base_init = workdir / "base_init" / "model_last.pt"
            conv = runner.run(
                "full convert_checkpoint + meta verification",
                [
                    sys.executable, HERE / "convert_checkpoint.py",
                    "--safetensors", base_dir / "model.safetensors",
                    "--out", base_init,
                    "--verify-f5-src", f5_src,
                    "--vocab", base_dir / "checkpoints" / "vocab.txt",
                ],
            )
            conv_meta = load_json(base_init.with_suffix(".json"))
            verification = conv_meta["verification"]
            assert conv_meta["transformer_keys"] == 364, conv_meta
            assert verification.get("performed") and verification.get("matched_keys") == 364, verification
            assert verification.get("missing") == 0 and verification.get("unexpected") == 0 and verification.get("shape_mismatch") == 0, verification
            full_export = workdir / "full_export"
            exp = runner.run(
                "full export_indicf5",
                [
                    sys.executable, HERE / "export_indicf5.py",
                    "--checkpoint", base_init,
                    "--base-dir", base_dir,
                    "--out-dir", full_export,
                    "--weights", "ema",
                ],
            )
            exp_manifest = load_json(full_export / "export_manifest.json")
            compare = runner.run(
                "full export tensor comparison",
                [sys.executable, "-c", FULL_EXPORT_COMPARE_CODE],
                extra_env={"SC_REAL_BASE": base_dir, "SC_FULL_EXPORT": full_export},
            )
            cmp_info = parse_last_json(compare["stdout"])
            runner.record(
                "heavy_full_base_roundtrip",
                {
                    "convert_transformer_keys": conv_meta["transformer_keys"],
                    "convert_skipped_prefix_counts": conv_meta["skipped_prefix_counts"],
                    "verification": verification,
                    "export_manifest": {k: exp_manifest.get(k) for k in ["total_output_keys", "transformer_keys", "non_transformer_keys_copied", "checkpoint_step", "weights_source", "output_safetensors_bytes", "output_safetensors_sha256"]},
                    "compare": cmp_info,
                    "convert_elapsed_s": conv["elapsed_s"],
                    "export_elapsed_s": exp["elapsed_s"],
                    "note": "Exported base-converted checkpoint reproduced base safetensors exactly (447 keys, 0 value mismatches).",
                },
            )
        else:
            runner.record("heavy_full_base_roundtrip", {"skipped": True, "note": "Pass --include-heavy to run ~2.7 GB temp round-trip."})

    except Exception as exc:
        report["failure"] = f"{type(exc).__name__}: {exc}"
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        Path(args.report_out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"SELF-CHECK FAILED: {report['failure']}", flush=True)
        return 1

    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    report["ok"] = True
    report["summary"] = {
        "checks_passed": list(runner.checks.keys()),
        "heavy_included": bool(args.include_heavy),
        "note": "Tiny DiT validates training loop only; real T4 IndicF5 VRAM/time is unmeasured.",
    }
    Path(args.report_out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"SELF-CHECK OK: wrote {args.report_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
