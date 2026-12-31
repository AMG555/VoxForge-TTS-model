#!/usr/bin/env python3
"""IndicConformer CTC routed ASR backend (standalone, non-pinned R&D helper).

Why this module exists:
  * The v3 routed ASR stack (faster-whisper medium routes + vegam Malayalam +
    aksabar Odia) validated only 4/11 languages on real frozen-eval audio:
    hi, ml, or, ta. The other 7 languages failed script/CER gates because
    Whisper medium mistranscribed or transliterated them (see
    train/asr_runtime_evidence_cpu.md).
  * AI4Bharat IndicConformer covers all 22 scheduled Indian languages (MIT).
    This helper uses the pinned int8 ONNX conversion published by
    parismitaglobalsolutions/indicconformer-sherpa-onnx (Apache-2.0 repo;
    source weights MIT) via sherpa-onnx, which runs fast on CPU and needs no
    CUDA/cuBLAS stack.

Pinned snapshot (see EXPECTED_SNAPSHOT_FILES):
  repo: parismitaglobalsolutions/indicconformer-sherpa-onnx
  revision: 9721eb71eea141fae0982cfcdb9dd2e3d4953c4a
  files: tokens.txt + <lang>/model.int8.onnx for all 11 VoxForge languages

The module is dependency-light at import time: sherpa_onnx, numpy/scipy/soundfile
and train/v2_grade_common are imported lazily. `--self-test` runs on CPU with a
fake sherpa_onnx module and synthetic temp files, no network and no heavy models.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import tempfile
import types
from typing import Any, Mapping

ENGINE_NAME = "indicconformer_ctc_int8"
REPO_ID = "parismitaglobalsolutions/indicconformer-sherpa-onnx"
REPO_REVISION = "9721eb71eea141fae0982cfcdb9dd2e3d4953c4a"
SUPPORTED_LANGS = ("as", "bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te")

EXPECTED_SNAPSHOT_FILES: dict[str, dict[str, Any]] = {
    "tokens.txt": {"size": 67605, "sha256": "ee60967630213f31951817ac8b402b92ec18cce80718a24a49b388e56672dfb2"},
    "as/model.int8.onnx": {"size": 197595509, "sha256": "b8c027e8ab6c9f64417a879b85c61254aefc3557b1875bf793fb5a33abb20426"},
    "bn/model.int8.onnx": {"size": 197595578, "sha256": "e9120a534f69df065314be468bf15579f1b92a4cd8c07ad119b80b69244718a8"},
    "gu/model.int8.onnx": {"size": 197595461, "sha256": "822ed7f0b809bbd479275bf91c913d05564b88c0d082bbcba2f37999b88cb598"},
    "hi/model.int8.onnx": {"size": 197595593, "sha256": "915c71e04dd7e5378a4057fdebb252b3a587188e4e99db6d7ce0909ad5ad05fa"},
    "kn/model.int8.onnx": {"size": 197595728, "sha256": "b226ce7e4ea35b0dd66991964bd00e011b6b14b0fcdf4f7d1cccd777781c94dc"},
    "ml/model.int8.onnx": {"size": 197595555, "sha256": "dcbdfa9f773db910508b40b703cb76c5974e8d4c6f123ea81265b40853c3f0c2"},
    "mr/model.int8.onnx": {"size": 197595593, "sha256": "1ea81e55c4b9b12624c9d02a5b9c1b6f7c871c78a55ff52d333f81cb5136eaf2"},
    "or/model.int8.onnx": {"size": 197584928, "sha256": "31730e06bd186bca5c3214003c2a0b5eeb3234d079b5b81aa72547adbe1c9be7"},
    "pa/model.int8.onnx": {"size": 197595548, "sha256": "ccd02e5ae7e71b6719de517c2819ce570247c1d9e79b3348e76cfd5eb3e5dbbc"},
    "ta/model.int8.onnx": {"size": 197595513, "sha256": "abb7b59d706b8d27ba3fb5e5e3db7671c9e1a09bf7bc6122de507c60030e65fb"},
    "te/model.int8.onnx": {"size": 197595693, "sha256": "710f176e33080f1be84b4f38bb5f33be3f522dcf4f191bf4d5cc89f7a85924f3"},
}


def sha256_file(path: pathlib.Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_snapshot(
    model_root: pathlib.Path | str,
    *,
    expected_files: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Verify pinned IndicConformer snapshot files (size + SHA-256), fail closed."""
    root = pathlib.Path(model_root).resolve()
    expected = expected_files if expected_files is not None else EXPECTED_SNAPSHOT_FILES
    errors: list[str] = []
    verified: list[str] = []
    if not root.is_dir():
        return {"ok": False, "root": str(root), "verified": [], "errors": [f"model root missing: {root}"]}
    for rel, meta in sorted(expected.items()):
        path = root / rel
        if not path.is_file():
            errors.append(f"missing file: {rel}")
            continue
        size = path.stat().st_size
        want_size = meta.get("size")
        if want_size is not None and int(size) != int(want_size):
            errors.append(f"size mismatch for {rel}: got {size}, expected {want_size}")
            continue
        want_sha = str(meta.get("sha256") or "")
        if want_sha:
            got_sha = sha256_file(path)
            if got_sha != want_sha:
                errors.append(f"sha256 mismatch for {rel}: got {got_sha}, expected {want_sha}")
                continue
        verified.append(rel)
    return {
        "ok": not errors and len(verified) == len(expected),
        "root": str(root),
        "verified": verified,
        "n_verified": len(verified),
        "n_expected": len(expected),
        "errors": errors,
    }


def _load_mono_16k(path: pathlib.Path | str):
    """Lazy waveform loader so this module imports with stdlib only."""
    train_dir = str(pathlib.Path(__file__).resolve().parent)
    if train_dir not in sys.path:
        sys.path.insert(0, train_dir)
    from v2_grade_common import load_mono

    return load_mono(path, 16000)


class IndicConformerASRBackend:
    """Validation/grading-compatible ASR backend using pinned IndicConformer ONNX.

    Implements the two methods used by `v3_asr.validate_asr_languages`:
    `engine_for(language)` and `transcribe(path, language)`.
    """

    def __init__(
        self,
        model_root: pathlib.Path | str,
        *,
        num_threads: int = 2,
        required_languages: list[str] | tuple[str, ...] | None = None,
        verify_hashes: bool = True,
        expected_files: Mapping[str, Mapping[str, Any]] | None = None,
        enable_asr: bool = True,
    ):
        self.model_root = pathlib.Path(model_root).resolve()
        self.tokens_path = self.model_root / "tokens.txt"
        self.required_languages = tuple(
            SUPPORTED_LANGS if required_languages is None else required_languages
        )
        bad = [lang for lang in self.required_languages if lang not in SUPPORTED_LANGS]
        if bad:
            raise ValueError(f"unsupported IndicConformer language(s): {bad}")
        if verify_hashes:
            report = verify_snapshot(self.model_root, expected_files=expected_files)
            if not report["ok"]:
                raise ValueError(
                    "IndicConformer snapshot verification failed: " + "; ".join(report["errors"][:6])
                )
        missing: list[str] = []
        if not self.tokens_path.is_file():
            missing.append("tokens.txt")
        for lang in self.required_languages:
            rel = f"{lang}/model.int8.onnx"
            if not (self.model_root / rel).is_file():
                missing.append(rel)
        if missing:
            raise FileNotFoundError(
                "IndicConformer snapshot file(s) missing: " + ", ".join(missing)
            )
        self.model_paths = {
            lang: self.model_root / lang / "model.int8.onnx"
            for lang in self.required_languages
        }
        self.num_threads = int(num_threads)
        self.enable_asr = bool(enable_asr)
        self._recognizers: dict[str, Any] = {}
        self._asr_cache: dict[tuple[str, str], str] = {}
        self.whisper_model = ENGINE_NAME
        self.asr_label = f"{ENGINE_NAME}:{self.model_root}"

    def _validate_lang(self, language: str) -> str:
        lang = str(language or "").strip()
        if lang not in SUPPORTED_LANGS:
            raise ValueError(f"unsupported language for IndicConformer ASR: {lang!r}")
        if lang not in self.model_paths:
            raise ValueError(f"IndicConformer model not loaded/verified for language: {lang!r}")
        return lang

    def engine_for(self, language: str) -> str:
        self._validate_lang(language)
        return ENGINE_NAME

    def _recognizer(self, lang: str):
        if lang in self._recognizers:
            return self._recognizers[lang]
        if not self.enable_asr:
            raise RuntimeError("ASR backend is disabled")
        try:
            import sherpa_onnx
        except Exception as exc:
            raise RuntimeError(f"sherpa_onnx import failed: {type(exc).__name__}: {exc}") from exc
        if not hasattr(sherpa_onnx, "OfflineRecognizer"):
            raise RuntimeError("sherpa_onnx.OfflineRecognizer is unavailable")
        rec = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=str(self.model_paths[lang]),
            tokens=str(self.tokens_path),
            num_threads=self.num_threads,
            decoding_method="greedy_search",
        )
        self._recognizers[lang] = rec
        return rec

    def transcribe_waveform(self, waveform, sr: int, language: str) -> str:
        lang = self._validate_lang(language)
        if int(sr) != 16000:
            raise ValueError(f"IndicConformer expects 16 kHz audio, got sr={sr}")
        rec = self._recognizer(lang)
        stream = rec.create_stream()
        stream.accept_waveform(int(sr), waveform)
        rec.decode_stream(stream)
        result = getattr(stream, "result", None)
        text = getattr(result, "text", None)
        if text is None:
            raise RuntimeError("IndicConformer stream result has no text")
        return str(text).strip()

    def transcribe(self, path: pathlib.Path | str, language: str) -> str:
        lang = self._validate_lang(language)
        if not self.enable_asr:
            raise RuntimeError("ASR backend is disabled")
        key = (str(pathlib.Path(path).resolve()), lang)
        if key in self._asr_cache:
            return self._asr_cache[key]
        y, sr = _load_mono_16k(path)
        text = self.transcribe_waveform(y, sr, lang)
        self._asr_cache[key] = text
        return text


def self_test() -> int:
    # Snapshot verification (tiny synthetic files with computed hashes).
    with tempfile.TemporaryDirectory(prefix="indicconformer_selftest_") as td:
        root = pathlib.Path(td).resolve()
        (root / "gu").mkdir()
        tok = root / "tokens.txt"
        mdl = root / "gu/model.int8.onnx"
        tok.write_bytes(b"tokens")
        mdl.write_bytes(b"model")
        expected = {
            "tokens.txt": {"size": tok.stat().st_size, "sha256": sha256_file(tok)},
            "gu/model.int8.onnx": {"size": mdl.stat().st_size, "sha256": sha256_file(mdl)},
        }
        rep = verify_snapshot(root, expected_files=expected)
        assert rep["ok"] and rep["n_verified"] == 2, rep
        bad = dict(expected)
        bad["gu/model.int8.onnx"] = {"size": 999, "sha256": "0" * 64}
        rep_bad = verify_snapshot(root, expected_files=bad)
        assert not rep_bad["ok"] and rep_bad["errors"], rep_bad
        try:
            IndicConformerASRBackend(root, required_languages=["gu"], verify_hashes=True, expected_files=bad)
            raise AssertionError("expected snapshot verification failure")
        except ValueError:
            pass
        try:
            IndicConformerASRBackend(root, required_languages=["gu"], verify_hashes=True, expected_files=expected)
        except Exception as exc:
            raise AssertionError(f"expected valid snapshot to construct: {exc}") from exc
        try:
            IndicConformerASRBackend(root, required_languages=["bn"], verify_hashes=False)
            raise AssertionError("expected missing language file failure")
        except FileNotFoundError:
            pass
        try:
            IndicConformerASRBackend(root, required_languages=["xx"], verify_hashes=False)
            raise AssertionError("expected unsupported language failure")
        except ValueError:
            pass

        # Fake sherpa_onnx recognizer + synthetic waveform; no network/heavy models.
        calls: list[dict[str, Any]] = []

        class FakeResult:
            def __init__(self, text: str) -> None:
                self.text = text

        class FakeStream:
            def __init__(self) -> None:
                self.accepted = None
                self.result: FakeResult | None = None

            def accept_waveform(self, sr: int, y) -> None:
                self.accepted = (sr, list(y))

        class FakeRecognizer:
            def __init__(self, **kwargs) -> None:
                self.kwargs = kwargs
                calls.append(kwargs)

            def create_stream(self):
                return FakeStream()

            def decode_stream(self, stream) -> None:
                stream.result = FakeResult("ગુજરાતી ટેક્સ્ટ")

        class FakeOfflineRecognizer:
            @staticmethod
            def from_nemo_ctc(**kwargs):
                return FakeRecognizer(**kwargs)

        fake_mod = types.ModuleType("sherpa_onnx")
        fake_mod.OfflineRecognizer = FakeOfflineRecognizer  # type: ignore[attr-defined]
        old_mod = sys.modules.get("sherpa_onnx")
        old_loader = globals().get("_load_mono_16k")
        sys.modules["sherpa_onnx"] = fake_mod
        globals()["_load_mono_16k"] = lambda _path: ([0.0, 0.1, -0.1], 16000)
        try:
            be = IndicConformerASRBackend(
                root,
                required_languages=["gu"],
                verify_hashes=True,
                expected_files=expected,
                num_threads=3,
            )
            assert be.engine_for("gu") == ENGINE_NAME
            try:
                be.engine_for("hi")
                raise AssertionError("expected model-not-loaded failure")
            except ValueError:
                pass
            assert be.transcribe(root / "dummy.wav", "gu") == "ગુજરાતી ટેક્સ્ટ"
            assert be.transcribe(root / "dummy.wav", "gu") == "ગુજરાતી ટેક્સ્ટ"
            assert len(calls) == 1 and calls[0]["num_threads"] == 3
            assert calls[0]["decoding_method"] == "greedy_search"
            assert calls[0]["tokens"] == str(root / "tokens.txt")
            assert be.transcribe_waveform([0.1], 16000, "gu") == "ગુજરાતી ટેક્સ્ટ"
            try:
                be.transcribe_waveform([0.1], 8000, "gu")
                raise AssertionError("expected sr failure")
            except ValueError:
                pass
            try:
                be.transcribe(root / "dummy.wav", "en")
                raise AssertionError("expected unsupported language")
            except ValueError:
                pass
            assert len(be._asr_cache) == 1
        finally:
            globals()["_load_mono_16k"] = old_loader  # type: ignore[assignment]
            if old_mod is None:
                sys.modules.pop("sherpa_onnx", None)
            else:
                sys.modules["sherpa_onnx"] = old_mod
    print("indicconformer_asr self-test OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="CPU-only synthetic self-test")
    sub = ap.add_subparsers(dest="cmd")
    v = sub.add_parser("verify", help="verify a local IndicConformer snapshot")
    v.add_argument("--model-root", required=True)
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if args.cmd == "verify":
        report = verify_snapshot(args.model_root)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["ok"] else 2
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
