#!/usr/bin/env python3
"""Routed, validation-gated ASR grading backend for the v3 OmniVoice LoRA R&D run.

Why v3 routes ASR:
  * Whisper `medium` has no Odia (`or`) language token and produced wrong-script
    output on most Malayalam clips during the v2 pilot / OmniVoice comparison.
  * v3 therefore routes each language to a pinned, licensed engine:
        ml  -> smcproject/vegam-whisper-medium-ml-int8 (MIT, CTranslate2)
        or  -> aksabar/whisper-medium-odia-c1 (MIT, Transformers pipeline)
        others -> Systran/faster-whisper-medium (MIT, CTranslate2)
  * Before any generated clip is graded, the router validates the selected
    engine on REAL reference/target audio for that language (script accuracy
    and mean CER vs the known transcript). A language only gets ASR CER/script
    claims if `script_ok_rate >= min_script_ok_rate` AND
    `mean_cer <= max_mean_cer` AND zero transcription errors. Untrusted
    languages are graded for audio health/speaker/prosody only and are
    reported explicitly as ASR-unaudited. No unsupported CER is ever faked.

This module is dependency-light at import time: faster_whisper / transformers
are imported lazily. `--self-test` runs on CPU with fake engines.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile
import time
from typing import Any, Callable

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from v2_grade_common import (  # noqa: E402
    GradingBackend,
    cer_of,
    load_mono,
    script_matches_expected,
    script_of,
)

ROUTE_ML = "vegam_ct2"
ROUTE_OR = "aksabar_hf"
ROUTE_DEFAULT = "systran_ct2"
ENGINE_NAMES = (ROUTE_ML, ROUTE_OR, ROUTE_DEFAULT)
ENGINE_MODEL_KEYS = {
    ROUTE_ML: "vegam_ml",
    ROUTE_OR: "aksabar_odia",
    ROUTE_DEFAULT: "systran_medium",
}
SUPPORTED_LANGS = ["ml", "hi", "ta", "te", "bn", "kn", "mr", "gu", "pa", "as", "or"]
VALIDATION_DEFAULTS = {
    "min_script_ok_rate": 0.8,
    "max_mean_cer": 0.35,
    "min_clips": 4,
    "max_probes_per_language": 4,
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def route_for_language(language: str) -> str:
    lang = str(language or "").strip()
    if lang not in SUPPORTED_LANGS:
        raise ValueError(f"unsupported language for routed ASR: {lang!r}")
    if lang == "ml":
        return ROUTE_ML
    if lang == "or":
        return ROUTE_OR
    return ROUTE_DEFAULT


def split_long_audio(
    y,
    sr: int = 16000,
    *,
    max_s: float = 9.5,
    min_s: float = 5.0,
    frame_s: float = 0.02,
    search_s: float = 0.35,
) -> list:
    """Split audio at the quietest short frame near the max length.

    Deterministic helper for the Odia Whisper pipeline, whose README asks for
    splitting recordings longer than ~10 s at pauses before inference.
    """
    import numpy as np

    arr = np.asarray(y, dtype=np.float32)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    if arr.size == 0:
        return []
    max_n = max(1, int(max_s * sr))
    min_n = max(1, int(min_s * sr))
    frame = max(1, int(frame_s * sr))
    search = max(frame, int(search_s * sr))
    if arr.size <= max_n:
        return [arr]
    chunks = []
    pos = 0
    while arr.size - pos > max_n:
        lo = pos + min_n
        hi = pos + max_n
        if hi - lo < frame:
            cut = hi
        else:
            seg = arr[lo:hi]
            n_frames = len(seg) // frame
            if n_frames <= 0:
                cut = hi
            else:
                frames = seg[: n_frames * frame].reshape(n_frames, frame)
                energy = np.mean(frames.astype(np.float64) ** 2, axis=1)
                # Search only the tail window so chunks are nearly max length.
                tail_frames = max(1, search // frame)
                start = max(0, n_frames - tail_frames)
                rel = int(np.argmin(energy[start:]))
                cut = lo + (start + rel) * frame + frame // 2
                cut = min(max(cut, lo), hi)
        chunks.append(arr[pos:cut])
        pos = cut
    if pos < arr.size:
        chunks.append(arr[pos:])
    return chunks


def _join_segments(segments) -> str:
    parts: list[str] = []
    for seg in segments:
        txt = seg.text if hasattr(seg, "text") else str(seg)
        if txt:
            parts.append(txt)
    return " ".join(" ".join(parts).split())


class RoutedASRBackend(GradingBackend):
    """GradingBackend subclass that routes transcription by language.

    `model_dirs` maps logical names (`vegam_ml`, `aksabar_odia`,
    `systran_medium`) to local verified snapshot directories.
    """

    def __init__(
        self,
        model_dirs: dict[str, str | pathlib.Path],
        *,
        asr_device: str = "cuda",
        asr_compute_type: str = "int8",
        speaker_device: str = "cuda",
        enable_asr: bool = True,
        enable_speaker: bool = True,
        beam_size: int = 5,
    ):
        super().__init__(
            whisper_model="routed:v3",
            asr_device=asr_device,
            asr_compute_type=asr_compute_type,
            speaker_device=speaker_device,
            enable_asr=enable_asr,
            enable_speaker=enable_speaker,
        )
        self.model_dirs = {str(k): pathlib.Path(v) for k, v in model_dirs.items()}
        missing_keys = [k for k in ENGINE_MODEL_KEYS.values() if k not in self.model_dirs]
        if missing_keys:
            raise ValueError(f"missing ASR model dir key(s): {missing_keys}")
        missing_dirs = [
            f"{k}={self.model_dirs[k]}"
            for k in sorted(ENGINE_MODEL_KEYS.values())
            if not self.model_dirs[k].is_dir()
        ]
        if missing_dirs:
            raise FileNotFoundError("ASR model snapshot dir(s) missing: " + ", ".join(missing_dirs))
        self.beam_size = int(beam_size)
        self._ct2_models: dict[str, Any] = {}
        self._odia_pipe: Any = None
        self._asr_cache: dict[tuple[str, str], str] = {}
        self.asr_label = "routed:" + ",".join(
            f"{k}={self.model_dirs.get(k)}" for k in sorted(ENGINE_MODEL_KEYS.values())
            if k in self.model_dirs
        )

    def _device(self) -> tuple[str, str]:
        device = self.asr_device
        if device == "cuda":
            try:
                import torch

                if not torch.cuda.is_available():
                    device = "cpu"
            except Exception:
                device = "cpu"
        compute = self.asr_compute_type if device == "cuda" else "int8"
        return device, compute

    def _ct2_model(self, engine: str):
        if engine in self._ct2_models:
            return self._ct2_models[engine]
        if not self.enable_asr:
            raise RuntimeError("ASR backend is disabled")
        key = ENGINE_MODEL_KEYS[engine]
        model_dir = self.model_dirs.get(key)
        if model_dir is None or not model_dir.is_dir():
            raise RuntimeError(f"ASR model dir missing for {engine}: {model_dir}")
        from faster_whisper import WhisperModel

        device, compute = self._device()
        model = WhisperModel(str(model_dir), device=device, compute_type=compute)
        self._ct2_models[engine] = model
        return model

    def _odia_engine(self):
        if self._odia_pipe is not None:
            return self._odia_pipe
        if not self.enable_asr:
            raise RuntimeError("ASR backend is disabled")
        model_dir = self.model_dirs.get("aksabar_odia")
        if model_dir is None or not model_dir.is_dir():
            raise RuntimeError(f"Odia ASR model dir missing: {model_dir}")
        try:
            import torch
            from transformers import pipeline
        except Exception as exc:
            raise RuntimeError(f"Odia ASR deps unavailable: {exc}") from exc
        device, _compute = self._device()
        use_cuda = device == "cuda"
        self._odia_pipe = pipeline(
            "automatic-speech-recognition",
            model=str(model_dir),
            dtype=torch.float16 if use_cuda else torch.float32,
            device=0 if use_cuda else -1,
        )
        return self._odia_pipe

    def _transcribe_ct2(self, engine: str, path: pathlib.Path | str, language: str) -> str:
        model = self._ct2_model(engine)
        y, _sr = load_mono(path, 16000)
        segs, _info = model.transcribe(
            y,
            language=language,
            beam_size=self.beam_size,
            vad_filter=False,
        )
        return _join_segments(segs)

    def _transcribe_aksabar(self, path: pathlib.Path | str) -> str:
        pipe = self._odia_engine()
        y, sr = load_mono(path, 16000)
        chunks = split_long_audio(y, sr)
        if not chunks:
            return ""
        texts: list[str] = []
        with tempfile.TemporaryDirectory(prefix="v3_odia_asr_") as td:
            for idx, chunk in enumerate(chunks):
                import soundfile as sf

                wav_path = pathlib.Path(td) / f"chunk_{idx:03d}.wav"
                sf.write(str(wav_path), chunk, sr, format="WAV", subtype="PCM_16")
                result = pipe(
                    str(wav_path),
                    generate_kwargs={"num_beams": 1, "max_new_tokens": 445},
                )
                txt = result.get("text", "") if isinstance(result, dict) else str(result)
                texts.append(str(txt))
        return " ".join(" ".join(texts).split())

    def transcribe(self, path: pathlib.Path | str, language: str) -> str:
        if not self.enable_asr:
            raise RuntimeError("ASR backend is disabled")
        key = (str(path), str(language))
        if key in self._asr_cache:
            return self._asr_cache[key]
        engine = route_for_language(language)
        if engine == ROUTE_OR:
            txt = self._transcribe_aksabar(path)
        else:
            txt = self._transcribe_ct2(engine, path, str(language))
        self._asr_cache[key] = txt
        return txt

    def engine_for(self, language: str) -> str:
        return route_for_language(language)


def validate_asr_languages(
    backend: RoutedASRBackend,
    probes: list[dict[str, Any]],
    resolver: Callable[[dict[str, Any], str], pathlib.Path | str],
    cfg: dict[str, Any] | None = None,
    *,
    languages: list[str] | None = None,
) -> dict[str, Any]:
    """Validate routed ASR on real reference/target audio per language.

    A language is trusted for generated-clip CER/script grading only if it has
    at least `min_clips` clips, zero transcription errors, script accuracy
    >= `min_script_ok_rate`, and mean CER <= `max_mean_cer` on the real clips.
    """
    thresholds = dict(VALIDATION_DEFAULTS)
    if cfg is not None:
        if not isinstance(cfg, dict):
            raise ValueError("asr_validation config must be a JSON object")
        unknown = sorted(set(cfg) - set(VALIDATION_DEFAULTS) - {"note"})
        if unknown:
            raise ValueError(f"unknown asr_validation config key(s): {unknown}")
        thresholds.update({k: cfg[k] for k in VALIDATION_DEFAULTS if k in cfg})
    min_clips = int(thresholds["min_clips"])
    min_script = float(thresholds["min_script_ok_rate"])
    max_cer = float(thresholds["max_mean_cer"])
    max_probes = int(thresholds["max_probes_per_language"])
    if min_clips < 1:
        raise ValueError(f"asr_validation min_clips must be >= 1, got {min_clips}")
    if not (0.0 <= min_script <= 1.0):
        raise ValueError(f"asr_validation min_script_ok_rate out of range: {min_script}")
    if not (0.0 <= max_cer <= 1.0):
        raise ValueError(f"asr_validation max_mean_cer out of range: {max_cer}")
    if max_probes < 0:
        raise ValueError(f"asr_validation max_probes_per_language must be >= 0, got {max_probes}")

    probe_langs = sorted({str(p.get("language") or "") for p in probes})
    if not probe_langs or any(not x for x in probe_langs):
        raise ValueError("probes must have a non-empty language for every probe")
    if languages is not None:
        requested = [str(x).strip() for x in languages if str(x).strip()]
        if not requested:
            raise ValueError("requested ASR validation language list is empty")
        requested = sorted(set(requested))
        unsupported = [x for x in requested if x not in SUPPORTED_LANGS]
        if unsupported:
            raise ValueError(f"requested unsupported ASR validation language(s): {unsupported}")
        not_in_probes = [x for x in requested if x not in probe_langs]
        if not_in_probes:
            raise ValueError(
                f"requested ASR validation language(s) not present in probes: {not_in_probes} "
                f"(probe languages: {probe_langs})"
            )
        wanted = requested
    else:
        wanted = probe_langs
    if not wanted:
        raise ValueError("no ASR validation languages selected")

    per_lang: dict[str, Any] = {}
    trusted: list[str] = []
    for lang in wanted:
        clips = 0
        script_ok = 0
        cers: list[float] = []
        errors: list[str] = []
        samples: list[dict[str, Any]] = []
        try:
            engine = backend.engine_for(lang)
        except Exception as exc:
            per_lang[lang] = {
                "language": lang,
                "engine": None,
                "trusted": False,
                "reason": f"routing_error:{type(exc).__name__}:{exc}",
                "n_clips": 0,
            }
            continue
        used_probes = 0
        for probe in probes:
            if str(probe.get("language") or "ml") != lang:
                continue
            if max_probes > 0 and used_probes >= max_probes:
                break
            used_probes += 1
            for which in ("ref", "target"):
                field = "ref_text" if which == "ref" else "target_text"
                expected = str(probe.get(field) or "")
                audio = resolver(probe, which)
                clips += 1
                try:
                    got = backend.transcribe(audio, lang)
                except Exception as exc:
                    errors.append(f"{probe.get('id')}:{which}:{type(exc).__name__}:{exc}")
                    cers.append(1.0)
                    samples.append({
                        "probe_id": probe.get("id"), "which": which,
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                    continue
                cer = round(cer_of(expected, got), 4)
                ok = bool(script_matches_expected(got, lang))
                cers.append(cer)
                if ok:
                    script_ok += 1
                if len(samples) < 6:
                    samples.append({
                        "probe_id": probe.get("id"), "which": which,
                        "cer": cer, "script_ok": ok,
                        "expected_script": script_of(expected),
                        "got_script": script_of(got),
                        "transcript": got[:160],
                    })
        mean_cer = round(sum(cers) / len(cers), 4) if cers else None
        script_rate = round(script_ok / clips, 4) if clips else None
        reasons: list[str] = []
        if clips < min_clips:
            reasons.append(f"too_few_clips({clips}<{min_clips})")
        if errors:
            reasons.append(f"transcription_errors({len(errors)})")
        if script_rate is None or script_rate < min_script:
            reasons.append(f"script_ok_rate({script_rate}<{min_script})")
        if mean_cer is None or mean_cer > max_cer:
            reasons.append(f"mean_cer({mean_cer}>{max_cer})")
        is_trusted = not reasons
        if is_trusted:
            trusted.append(lang)
        per_lang[lang] = {
            "language": lang,
            "engine": engine,
            "trusted": is_trusted,
            "reason": "ok" if is_trusted else "; ".join(reasons),
            "n_clips": clips,
            "n_script_ok": script_ok,
            "script_ok_rate": script_rate,
            "mean_cer": mean_cer,
            "max_cer": round(max(cers), 4) if cers else None,
            "n_errors": len(errors),
            "error_samples": errors[:3],
            "samples": samples,
        }
    return {
        "schema_version": 1,
        "thresholds": thresholds,
        "trusted_languages": sorted(trusted),
        "untrusted_languages": sorted([l for l in wanted if l not in trusted]),
        "per_language": per_lang,
        "note": (
            "ASR CER/script claims are made only for trusted_languages. Untrusted "
            "languages are graded for audio health/speaker/prosody only."
        ),
    }


# --------------------------------------------------------------------------- #
# CPU self-test (no heavy models, no network)
# --------------------------------------------------------------------------- #

def self_test() -> int:
    import numpy as np
    import soundfile as sf

    # --- routing ---
    assert route_for_language("ml") == ROUTE_ML
    assert route_for_language("or") == ROUTE_OR
    for lang in ("hi", "ta", "te", "bn", "kn", "mr", "gu", "pa", "as"):
        assert route_for_language(lang) == ROUTE_DEFAULT
    for bad in ("en", "xx", ""):
        try:
            route_for_language(bad)
            raise AssertionError(f"expected routing error for {bad!r}")
        except ValueError:
            pass

    # --- pause splitter ---
    sr = 16000
    t = np.arange(sr * 12, dtype=np.float32) / sr
    y = 0.2 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
    # quiet pause near the end of the first ~9.5 s window
    a, b = int(9.20 * sr), int(9.28 * sr)
    y[a:b] = 0.0
    chunks = split_long_audio(y, sr, max_s=9.5, min_s=5.0, search_s=0.55)
    assert len(chunks) >= 2, len(chunks)
    assert all(0 < len(c) <= int(9.5 * sr) + 1 for c in chunks), [len(c) for c in chunks]
    assert abs(sum(len(c) for c in chunks) - len(y)) <= 1
    cut_s = len(chunks[0]) / sr
    assert 9.1 <= cut_s <= 9.4, cut_s
    assert len(split_long_audio(y[: sr], sr)) == 1
    assert split_long_audio(np.zeros(0, dtype=np.float32), sr) == []

    # --- routed backend with fake engines ---
    class Seg:
        def __init__(self, text: str):
            self.text = text

    class FakeCT2:
        def __init__(self, name: str):
            self.name = name
            self.calls = []

        def transcribe(self, y, *, language, beam_size, vad_filter):
            self.calls.append((language, beam_size, vad_filter, len(y)))
            return [Seg(f"{self.name}:{language}:text")], None

    with tempfile.TemporaryDirectory(prefix="v3_asr_selftest_") as td:
        tmp = pathlib.Path(td)
        model_dirs = {
            "vegam_ml": tmp / "vegam",
            "systran_medium": tmp / "systran",
            "aksabar_odia": tmp / "odia",
        }
        for d in model_dirs.values():
            d.mkdir(parents=True)
        wav_path = tmp / "clip.wav"
        sf.write(str(wav_path), y[: sr], sr, format="WAV", subtype="PCM_16")

        be = RoutedASRBackend(model_dirs, asr_device="cpu", enable_speaker=False)
        assert be.whisper_model == "routed:v3" and be.enable_asr
        # Missing model directories are rejected at construction time.
        bad_dirs = dict(model_dirs)
        bad_dirs.pop("vegam_ml")
        try:
            RoutedASRBackend(bad_dirs, asr_device="cpu", enable_speaker=False)
            raise AssertionError("expected missing model dir key failure")
        except ValueError:
            pass
        bad_dirs = dict(model_dirs, vegam_ml=tmp / "missing_dir")
        try:
            RoutedASRBackend(bad_dirs, asr_device="cpu", enable_speaker=False)
            raise AssertionError("expected missing model dir failure")
        except FileNotFoundError:
            pass
        fake_ml, fake_sys = FakeCT2("vegam"), FakeCT2("systran")
        be._ct2_models[ROUTE_ML] = fake_ml
        be._ct2_models[ROUTE_DEFAULT] = fake_sys
        calls_odia = []

        def fake_odia(path):
            calls_odia.append(str(path))
            return "ଓଡ଼ିଆ ପାଠ"

        be._transcribe_aksabar = fake_odia  # type: ignore[method-assign]
        assert be.transcribe(wav_path, "ml") == "vegam:ml:text"
        assert be.transcribe(wav_path, "ml") == "vegam:ml:text"  # cached
        assert len(fake_ml.calls) == 1 and fake_ml.calls[0][:3] == ("ml", 5, False)
        assert be.transcribe(wav_path, "hi") == "systran:hi:text"
        assert be.transcribe(wav_path, "or") == "ଓଡ଼ିଆ ପାଠ"
        assert fake_sys.calls[0][0] == "hi" and len(calls_odia) == 1
        try:
            be.transcribe(wav_path, "en")
            raise AssertionError("expected unsupported language")
        except ValueError:
            pass

        # --- validation gating ---
        class FakeValidateBackend:
            def __init__(self, fn):
                self.fn = fn
                self.calls = []

            def engine_for(self, lang):
                return f"fake:{lang}"

            def transcribe(self, path, lang):
                self.calls.append((str(path), lang))
                return self.fn(path, lang)

        def resolver(probe, which):
            return wav_path

        probes_ok = [
            {"id": "m1", "language": "ml", "ref_text": "മലയാളം പാഠം", "target_text": "മലയാളം വാക്ക്"},
            {"id": "m2", "language": "ml", "ref_text": "മലയാളം വീട്", "target_text": "മലയാളം കട"},
        ]
        good_ml = FakeValidateBackend(lambda path, lang: "മലയാളം പാഠം")
        rep = validate_asr_languages(good_ml, probes_ok, resolver)
        assert rep["trusted_languages"] == ["ml"], rep
        assert rep["per_language"]["ml"]["n_clips"] == 4

        wrong_script = FakeValidateBackend(lambda path, lang: "wrong latin text")
        rep = validate_asr_languages(wrong_script, probes_ok, resolver)
        assert rep["trusted_languages"] == [] and rep["untrusted_languages"] == ["ml"]
        assert "script_ok_rate" in rep["per_language"]["ml"]["reason"]

        def raises(path, lang):
            raise RuntimeError("model boom")

        rep = validate_asr_languages(FakeValidateBackend(raises), probes_ok, resolver)
        assert rep["trusted_languages"] == []
        assert "transcription_errors" in rep["per_language"]["ml"]["reason"]

        # too few clips (1 probe = 2 clips < min_clips=4)
        rep = validate_asr_languages(good_ml, probes_ok[:1], resolver)
        assert rep["trusted_languages"] == []
        assert "too_few_clips" in rep["per_language"]["ml"]["reason"]

        # high CER real-audio transcript -> untrusted even with right script
        bad_cer = FakeValidateBackend(lambda path, lang: "മല")
        rep = validate_asr_languages(bad_cer, probes_ok, resolver)
        assert rep["trusted_languages"] == []
        assert "mean_cer" in rep["per_language"]["ml"]["reason"]

        # Explicit language requests are validated, never silently empty.
        probes_multi = probes_ok + [
            {"id": "h1", "language": "hi", "ref_text": "हिंदी पाठ", "target_text": "हिंदी वाक्य"},
            {"id": "h2", "language": "hi", "ref_text": "हिंदी घर", "target_text": "हिंदी दुकान"},
        ]
        rep = validate_asr_languages(good_ml, probes_multi, resolver, languages=["ml"])
        assert rep["trusted_languages"] == ["ml"] and list(rep["per_language"]) == ["ml"]
        for bad_langs, msg in (
            ([], "empty"),
            (["en"], "unsupported"),
            (["ta"], "not present"),
        ):
            try:
                validate_asr_languages(good_ml, probes_multi, resolver, languages=bad_langs)
                raise AssertionError(f"expected language request failure for {bad_langs}")
            except ValueError as exc:
                assert msg in str(exc), (msg, exc)
        try:
            validate_asr_languages(good_ml, probes_multi, resolver, cfg={"min_clipz": 2})
            raise AssertionError("unknown validation config key should fail")
        except ValueError as exc:
            assert "unknown" in str(exc)
        try:
            validate_asr_languages(good_ml, [], resolver)
            raise AssertionError("empty probes should fail")
        except ValueError as exc:
            assert "probes" in str(exc)

    print("v3_asr self-test OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
