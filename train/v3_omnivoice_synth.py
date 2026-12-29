#!/usr/bin/env python3
"""R&D-only OmniVoice synthesis (zero-shot or with a trained LoRA adapter).

Writes v2_eval-compatible outputs: <outputs_dir>/<tag>/<probe_id>.wav + .json.
Supports both:
  * no --lora-adapter: OmniVoice zero-shot (same as train/omnivoice_synth.py)
  * --lora-adapter DIR: loads checkpoint adapter_config.json +
    adapter_model.safetensors via omnivoice.utils.lora.load_lora_adapter
    (requires the pinned master source, not PyPI 0.2.1), merges in memory
    (no merged weights written to disk).

Does not upload anything and never reads or prints tokens.
License note: `omnivoice` code is Apache-2.0, but `k2-fsa/OmniVoice` weights are
CC-BY-NC (Emilia training data) -> R&D-only, not releasable as serving weights
without permission or clean retraining data. The bundled audio tokenizer is
under the Boson Higgs Audio 2 Community License.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import random
import sys
import time

import numpy as np
import soundfile as sf

OMNIVOICE_LANG = {
    "or": "ory",  # VoxForge/Whisper code -> OmniVoice code
}
SUPPORTED_OMNI_LANGS = {"ml", "hi", "ta", "te", "bn", "kn", "mr", "gu", "pa", "as", "ory"}
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def atomic_write_json(path: pathlib.Path, obj: object) -> None:
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_ref(probe: dict, eval_dir: pathlib.Path) -> pathlib.Path:
    rel = probe.get("ref_audio_rel")
    if rel:
        p = eval_dir / str(rel)
        if p.is_file():
            return p
    p = pathlib.Path(str(probe.get("ref_audio") or ""))
    if p.is_file():
        return p
    raise FileNotFoundError(
        f"reference audio missing for probe {probe.get('id')}: rel={rel!r} raw={probe.get('ref_audio')!r}"
    )


def validate_adapter_dir(adapter_dir: pathlib.Path | str) -> dict[str, str]:
    d = pathlib.Path(adapter_dir)
    if not d.is_dir():
        raise RuntimeError(f"LoRA adapter dir missing: {d}")
    missing = [name for name in ADAPTER_FILES if not (d / name).is_file()]
    if missing:
        raise RuntimeError(
            f"LoRA adapter dir {d} missing {missing} (point at a checkpoint dir, "
            "not a single file)"
        )
    return {name: sha256_file(d / name) for name in ADAPTER_FILES}


def omni_lang_for_probe(probe: dict) -> tuple[str, str]:
    raw = str(probe.get("language") or "ml")
    code = OMNIVOICE_LANG.get(raw, raw)
    if code not in SUPPORTED_OMNI_LANGS:
        raise RuntimeError(f"unsupported probe language for OmniVoice: {raw!r} -> {code!r}")
    return raw, code


def self_test() -> int:
    import tempfile

    assert omni_lang_for_probe({"language": "or"}) == ("or", "ory")
    assert omni_lang_for_probe({"language": "ml"}) == ("ml", "ml")
    try:
        omni_lang_for_probe({"language": "en"})
        raise AssertionError("expected unsupported language")
    except RuntimeError:
        pass
    with tempfile.TemporaryDirectory(prefix="v3_synth_selftest_") as td:
        tmp = pathlib.Path(td)
        eval_dir = tmp / "eval"
        (eval_dir / "audio").mkdir(parents=True)
        ref = eval_dir / "audio" / "r.wav"
        ref.write_bytes(b"RIFF" + b"0" * 64)
        assert resolve_ref({"id": "p", "ref_audio_rel": "audio/r.wav"}, eval_dir) == ref
        try:
            resolve_ref({"id": "p", "ref_audio_rel": "missing.wav"}, eval_dir)
            raise AssertionError("expected missing ref")
        except FileNotFoundError:
            pass
        adir = tmp / "adapters" / "ckpt_0500"
        adir.mkdir(parents=True)
        try:
            validate_adapter_dir(adir)
            raise AssertionError("expected missing adapter files")
        except RuntimeError:
            pass
        (adir / "adapter_config.json").write_text("{}", encoding="utf-8")
        (adir / "adapter_model.safetensors").write_bytes(b"x" * 32)
        hashes = validate_adapter_dir(adir)
        assert set(hashes) == set(ADAPTER_FILES)
        assert hashes["adapter_config.json"] == hashlib.sha256(b"{}").hexdigest()
    print("v3_omnivoice_synth self-test OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    if "--self-test" in (argv if argv is not None else sys.argv[1:]):
        return self_test()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="local snapshot dir for k2-fsa/OmniVoice")
    ap.add_argument("--model-id", default="k2-fsa/OmniVoice")
    ap.add_argument("--model-revision", required=True)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--outputs-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    ap.add_argument("--lora-adapter", default=None, help="adapter dir (config + safetensors)")
    ap.add_argument("--max-probes", type=int, default=0)
    ap.add_argument("--probe-ids", default=None)
    args = ap.parse_args(argv)

    import torch
    from omnivoice import OmniVoice

    adapter_hashes: dict[str, str] | None = None
    if args.lora_adapter:
        adapter_hashes = validate_adapter_dir(args.lora_adapter)

    eval_dir = pathlib.Path(args.eval_dir).resolve()
    probes_path = pathlib.Path(args.probes)
    probes = json.loads(probes_path.read_text(encoding="utf-8-sig"))
    if args.probe_ids:
        wanted = {x.strip() for x in args.probe_ids.split(",") if x.strip()}
        probes = [p for p in probes if p.get("id") in wanted]
    if args.max_probes and args.max_probes > 0:
        probes = probes[: args.max_probes]
    outdir = pathlib.Path(args.outputs_dir).resolve() / args.tag
    outdir.mkdir(parents=True, exist_ok=True)
    logp = outdir / "run.log"

    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    engine = "omnivoice_v3_lora" if args.lora_adapter else "omnivoice_zero_shot"
    log(
        f"loading {args.model_id}@{args.model_revision[:12]} from {args.model_dir} "
        f"dtype={args.dtype} adapter={args.lora_adapter or 'none'}"
    )
    t_load = time.time()
    model = OmniVoice.from_pretrained(args.model_dir, device_map="cuda:0", dtype=dtype, load_asr=False)
    if args.lora_adapter:
        try:
            from omnivoice.utils.lora import load_lora_adapter
        except Exception as exc:
            raise RuntimeError(
                "omnivoice.utils.lora unavailable; install pinned OmniVoice master source "
                "(PyPI omnivoice==0.2.1 has no LoRA support): "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        model = load_lora_adapter(model, str(pathlib.Path(args.lora_adapter).resolve()), merge=True)
    log(f"model loaded in {time.time() - t_load:.1f}s")

    done = skipped = failed = 0
    t_all = time.time()
    with logp.open("w", encoding="utf-8") as logf:
        for probe in probes:
            pid = str(probe["id"])
            wav_path = outdir / f"{pid}.wav"
            meta_path = outdir / f"{pid}.json"
            if wav_path.is_file() and meta_path.is_file() and wav_path.stat().st_size > 1000:
                skipped += 1
                logf.write(f"SKIP {pid}\n")
                logf.flush()
                continue
            try:
                probe_lang, lang_code = omni_lang_for_probe(probe)
                ref_path = resolve_ref(probe, eval_dir)
                seed = int(args.seed)
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                t0 = time.perf_counter()
                audios = model.generate(
                    text=str(probe["target_text"]),
                    language=lang_code,
                    ref_audio=str(ref_path),
                    ref_text=str(probe.get("ref_text") or ""),
                    num_step=int(args.steps),
                    postprocess_output=True,
                    preprocess_prompt=True,
                )
                elapsed = time.perf_counter() - t0
                if not audios:
                    raise RuntimeError("empty audio list")
                wav = np.asarray(audios[0], dtype=np.float32)
                sr = int(getattr(model, "sampling_rate", 24000) or 24000)
                if wav.ndim != 1 or wav.size < 1000:
                    raise RuntimeError(f"bad waveform shape/size {wav.shape}")
                tmp = wav_path.with_name(wav_path.name + ".tmp")
                sf.write(tmp, wav, sr, format="WAV", subtype="PCM_16")
                os.replace(tmp, wav_path)
                meta = {
                    "id": pid,
                    "kind": probe.get("kind"),
                    "tag": args.tag,
                    "status": 200,
                    "elapsed_s": round(elapsed, 2),
                    "bytes": wav_path.stat().st_size,
                    "sampling_rate": sr,
                    "samples": int(wav.size),
                    "steps": int(args.steps),
                    "seed": seed,
                    "language": lang_code,
                    "probe_language": probe_lang,
                    "model_id": args.model_id,
                    "model_revision": args.model_revision,
                    "dtype": args.dtype,
                    "wav_sha256": sha256_file(wav_path),
                    "engine": engine,
                    "lora_adapter": str(pathlib.Path(args.lora_adapter).resolve()) if args.lora_adapter else None,
                    "lora_adapter_sha256": adapter_hashes,
                }
                atomic_write_json(meta_path, meta)
                done += 1
                logf.write(f"OK {pid} {elapsed:.2f}s {wav.size} samples {sr}Hz\n")
                logf.flush()
                if done % 10 == 0 or done == 1:
                    log(f"synth {args.tag}: done={done} skipped={skipped} failed={failed} last={pid} {elapsed:.2f}s")
            except Exception as exc:
                failed += 1
                logf.write(f"FAIL {pid} {type(exc).__name__}: {exc}\n")
                logf.flush()
                log(f"synth FAIL {args.tag} {pid}: {type(exc).__name__}: {exc}")
    report = {
        "tag": args.tag,
        "engine": engine,
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "dtype": args.dtype,
        "steps": int(args.steps),
        "seed": int(args.seed),
        "probes": str(probes_path),
        "probes_sha256": sha256_file(probes_path),
        "lora_adapter": str(pathlib.Path(args.lora_adapter).resolve()) if args.lora_adapter else None,
        "lora_adapter_sha256": adapter_hashes,
        "total": len(probes),
        "done": done,
        "skipped_existing": skipped,
        "failed": failed,
        "elapsed_s": round(time.time() - t_all, 2),
    }
    atomic_write_json(outdir / "synth_report.json", report)
    log(f"synth complete: total={len(probes)} done={done} skipped={skipped} failed={failed} elapsed={report['elapsed_s']}s")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
