#!/usr/bin/env python3
"""Shared grading helpers for the pre-registered IndicF5 v2 pipeline.

Kept dependency-light at import time: heavy libraries (faster-whisper,
resemblyzer, librosa) are imported lazily inside the functions that need them,
so pure metrics / self-tests run on CPU without a GPU or ASR models.
"""
from __future__ import annotations

import difflib
import hashlib
import math
import pathlib
import random
import unicodedata
from typing import Any, Iterable

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

BOOT_SEED_DEFAULT = 20261226
BOOT_N_DEFAULT = 5000

# Whisper `medium` supports these IndicF5 languages; `or` (Odia) is explicitly
# unsupported by Whisper's tokenizer and must be reported as such, never faked.
WHISPER_SUPPORTED_LANGS = ["as", "bn", "gu", "hi", "kn", "ml", "mr", "pa", "ta", "te"]
WHISPER_UNSUPPORTED_LANGS = ["or"]

SCRIPT_RANGES: dict[str, list[tuple[int, int, str]]] = {
    "ml": [(0x0D00, 0x0D7F, "MALAYALAM")],
    "hi": [(0x0900, 0x097F, "DEVANAGARI")],
    "mr": [(0x0900, 0x097F, "DEVANAGARI")],
    "ta": [(0x0B80, 0x0BFF, "TAMIL")],
    "te": [(0x0C00, 0x0C7F, "TELUGU")],
    "bn": [(0x0980, 0x09FF, "BENGALI")],
    "as": [(0x0980, 0x09FF, "BENGALI")],
    "kn": [(0x0C80, 0x0CFF, "KANNADA")],
    "gu": [(0x0A80, 0x0AFF, "GUJARATI")],
    "pa": [(0x0A00, 0x0A7F, "GURMUKHI")],
    "or": [(0x0B00, 0x0B7F, "ORIYA")],
}


def load_mono(path: pathlib.Path | str, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if target_sr and sr != target_sr:
        g = math.gcd(int(sr), int(target_sr))
        data = resample_poly(data, int(target_sr) // g, int(sr) // g).astype("float32")
        sr = int(target_sr)
    return np.asarray(data, dtype=np.float32), int(sr)


def norm_text_for_cer(text: Any) -> str:
    text = unicodedata.normalize("NFC", str(text or ""))
    drop = set(" \t\r\n.,!?;:|।॥،؟\"'“”‘’()-–—[]{}")
    return "".join(ch for ch in text if ch not in drop and ch not in "\u200c\u200d\ufeff")


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer_of(expected_text: str, got_text: str) -> float:
    exp = norm_text_for_cer(expected_text)
    got = norm_text_for_cer(got_text)
    return float(levenshtein(exp, got)) / max(1, len(exp))


def char_sim_of(expected_text: str, got_text: str) -> float:
    exp = norm_text_for_cer(expected_text)
    got = norm_text_for_cer(got_text)
    if not exp or not got:
        return 0.0
    return float(difflib.SequenceMatcher(None, exp, got).ratio())


def script_of(text: Any) -> str | None:
    """Return a coarse Unicode script label (kept for legacy grading display)."""
    for ch in str(text or ""):
        cp = ord(ch)
        if 0x0D00 <= cp <= 0x0D7F:
            return "MALAYALAM"
        if 0x0900 <= cp <= 0x097F:
            return "DEVANAGARI"
        if 0x0B80 <= cp <= 0x0BFF:
            return "TAMIL"
        if 0x0C00 <= cp <= 0x0C7F:
            return "TELUGU"
        if 0x0980 <= cp <= 0x09FF:
            return "BENGALI"
        if 0x0C80 <= cp <= 0x0CFF:
            return "KANNADA"
        if 0x0A80 <= cp <= 0x0AFF:
            return "GUJARATI"
        if 0x0A00 <= cp <= 0x0A7F:
            return "GURMUKHI"
        if 0x0B00 <= cp <= 0x0B7F:
            return "ORIYA"
        if 0x0041 <= cp <= 0x024F:
            return "LATIN"
    return None


def expected_script_for_language(language: str) -> str | None:
    ranges = SCRIPT_RANGES.get(str(language or ""))
    return ranges[0][2] if ranges else None


def script_matches_expected(text: str, language: str) -> bool | None:
    """True/False when a known expected script exists for `language`, else None."""
    expected = expected_script_for_language(language)
    if expected is None:
        return None
    got = script_of(text)
    if got is None:
        return False
    return got == expected


def mean(vals: Iterable[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None]
    if not clean:
        return None
    return round(float(np.mean(clean)), 4)


def round_or_none(value: float | None, nd: int = 4) -> float | None:
    return None if value is None else round(float(value), nd)


def acoustic_features(wav_path: pathlib.Path | str) -> dict[str, Any]:
    """Duration/energy/F0 health and prosody features (same method as eval v2)."""
    import librosa

    y, sr = load_mono(wav_path, 16000)
    dur = len(y) / float(sr) if sr else 0.0
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2))) if y.size else 0.0
    frame = max(1, int(sr * 0.02))
    usable = (len(y) // frame) * frame
    if usable:
        frames = y[:usable].reshape(-1, frame)
        frms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
        active = frms > max(1e-4, rms * 0.1)
        speech_ratio = float(np.mean(active))
        rms_db = 20 * np.log10(np.maximum(frms[active], 1e-6)) if np.any(active) else np.array([-120.0])
        energy_std_db = float(np.std(rms_db))
        energy_range_db = (
            float(np.percentile(rms_db, 90) - np.percentile(rms_db, 10)) if len(rms_db) > 1 else 0.0
        )
    else:
        speech_ratio = 0.0
        energy_std_db = 0.0
        energy_range_db = 0.0
    clipped = int(np.sum(np.abs(y) >= 0.999))
    hop = 256
    frame_length = 2048
    f0 = librosa.yin(y, fmin=65, fmax=400, sr=sr, frame_length=frame_length, hop_length=hop)
    f0 = np.asarray(f0, dtype=np.float64)
    n_frames = len(f0)
    if usable:
        frms = np.sqrt(np.mean(y[:usable].reshape(-1, frame).astype(np.float64) ** 2, axis=1))
        idx = np.minimum((np.arange(n_frames) * hop) // frame, len(frms) - 1)
        active_yin = frms[idx] > max(1e-3, 0.15 * np.percentile(frms, 95))
    else:
        active_yin = np.zeros(n_frames, dtype=bool)
    valid = active_yin & np.isfinite(f0) & (f0 >= 65) & (f0 <= 400)
    if np.any(valid):
        fv = f0[valid]
        st = 12 * np.log2(fv / 100.0)
        f0_mean_hz = float(np.mean(fv))
        f0_std_st = float(np.std(st))
        f0_range_st = float(np.percentile(st, 90) - np.percentile(st, 10))
        f0_mean_st = float(np.mean(st))
    else:
        f0_mean_hz = f0_std_st = f0_range_st = f0_mean_st = None
    return {
        "duration_s": round(dur, 3),
        "peak": round(peak, 5),
        "rms_dbfs": round(20 * math.log10(max(rms, 1e-9)), 2),
        "clipped_samples": clipped,
        "speech_frame_ratio": round(speech_ratio, 3),
        "energy_std_db": round(energy_std_db, 2),
        "energy_range_db": round(energy_range_db, 2),
        "f0_mean_hz": round(f0_mean_hz, 2) if f0_mean_hz is not None else None,
        "f0_mean_st": round(f0_mean_st, 2) if f0_mean_st is not None else None,
        "f0_std_st": round(f0_std_st, 2) if f0_std_st is not None else None,
        "f0_range_st": round(f0_range_st, 2) if f0_range_st is not None else None,
        "voiced_frame_ratio": round(float(np.mean(valid) / max(1, np.sum(active_yin))), 3),
    }


def is_usable_output(path: pathlib.Path | str, *, min_duration_s: float = 0.3) -> tuple[bool, str | None]:
    """Cheap audio-health gate: file present, decodable, non-silent, long enough."""
    p = pathlib.Path(path)
    if not p.is_file() or p.stat().st_size <= 1000:
        return False, "missing_or_tiny_file"
    try:
        info = sf.info(str(p))
        dur = info.frames / float(info.samplerate) if info.samplerate else 0.0
        y, _sr = load_mono(p)
    except Exception as exc:
        return False, f"decode_error:{type(exc).__name__}"
    if dur < min_duration_s:
        return False, f"too_short:{dur:.3f}s"
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2))) if y.size else 0.0
    if peak < 1e-4 or rms < 1e-4:
        return False, "silent_output"
    return True, None


def pair_bootstrap(
    deltas: list[float],
    *,
    seed: int = BOOT_SEED_DEFAULT,
    n_boot: int = BOOT_N_DEFAULT,
) -> dict[str, Any] | None:
    """Paired bootstrap CI for mean(delta). Deterministic for a given seed/order."""
    if not deltas:
        return None
    vals = [float(v) for v in deltas]
    n = len(vals)
    rng = random.Random(seed)
    sims = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {
        "n": n,
        "mean_delta": round(float(np.mean(vals)), 4),
        "ci95_low": round(float(sims[int(0.025 * n_boot)]), 4),
        "ci95_high": round(float(sims[int(0.975 * n_boot) - 1]), 4),
        "seed": seed,
        "n_boot": n_boot,
    }


class GradingBackend:
    """Lazy faster-whisper + Resemblyzer backend with explicit CPU fallbacks."""

    def __init__(
        self,
        *,
        whisper_model: str | pathlib.Path | None = None,
        asr_device: str = "cuda",
        asr_compute_type: str = "int8",
        speaker_device: str = "cuda",
        enable_asr: bool = True,
        enable_speaker: bool = True,
    ):
        self.whisper_model = str(whisper_model) if whisper_model else None
        self.asr_device = asr_device
        self.asr_compute_type = asr_compute_type
        self.speaker_device = speaker_device
        self.enable_asr = enable_asr
        self.enable_speaker = enable_speaker
        self._asr = None
        self._encoder = None
        self._asr_cache: dict[tuple[str, str], str] = {}
        self._emb_cache: dict[str, np.ndarray] = {}
        self._feat_cache: dict[str, dict[str, Any]] = {}
        self.asr_label = "disabled"
        self.speaker_label = "disabled"

    def _load_asr(self) -> None:
        if self._asr is not None:
            return
        if not self.enable_asr:
            raise RuntimeError("ASR backend is disabled")
        if not self.whisper_model:
            raise RuntimeError("whisper_model path/name not configured")
        try:
            from faster_whisper import WhisperModel
        except Exception as exc:
            raise RuntimeError(f"faster_whisper import failed: {exc}") from exc
        device = self.asr_device
        if device == "cuda":
            try:
                import torch

                if not torch.cuda.is_available():
                    device = "cpu"
            except Exception:
                device = "cpu"
        compute_type = self.asr_compute_type if device == "cuda" else "int8"
        self._asr = WhisperModel(self.whisper_model, device=device, compute_type=compute_type)
        self.asr_label = f"{device}/{self.whisper_model}"

    def _load_speaker(self) -> None:
        if self._encoder is not None:
            return
        if not self.enable_speaker:
            raise RuntimeError("speaker backend is disabled")
        try:
            from resemblyzer import VoiceEncoder
        except Exception as exc:
            raise RuntimeError(f"resemblyzer import failed: {exc}") from exc
        device = self.speaker_device
        try:
            self._encoder = VoiceEncoder(device)
            self.speaker_label = device
        except Exception as exc:
            if device == "cuda":
                print(f"Speaker CUDA unavailable, falling back CPU: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
                self._encoder = VoiceEncoder("cpu")
                self.speaker_label = "cpu"
            else:
                raise

    def transcribe(self, path: pathlib.Path | str, language: str) -> str:
        self._load_asr()
        key = (str(path), language)
        if key in self._asr_cache:
            return self._asr_cache[key]
        y, _ = load_mono(path, 16000)
        segs, _info = self._asr.transcribe(y, language=language, beam_size=5, vad_filter=False)
        txt = "".join(seg.text for seg in segs).strip()
        self._asr_cache[key] = txt
        return txt

    def embed(self, path: pathlib.Path | str) -> np.ndarray:
        self._load_speaker()
        key = str(path)
        if key not in self._emb_cache:
            from resemblyzer import preprocess_wav

            wav = preprocess_wav(key)
            self._emb_cache[key] = self._encoder.embed_utterance(wav).astype(np.float32)
        return self._emb_cache[key]

    def feats(self, path: pathlib.Path | str) -> dict[str, Any]:
        key = str(path)
        if key not in self._feat_cache:
            self._feat_cache[key] = acoustic_features(key)
        return self._feat_cache[key]

    @staticmethod
    def cos(a: np.ndarray, b: np.ndarray) -> float:
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.dot(a, b) / denom) if denom else 0.0


def grade_probe_pair(
    probe: dict[str, Any],
    *,
    gen_wav: pathlib.Path | str,
    backend: GradingBackend,
    audio_resolver,
    supported_langs: set[str] | None = None,
) -> dict[str, Any]:
    """Grade one generated WAV against a probe (ref + target-real).

    `audio_resolver(probe, 'ref'|'target')` resolves the reference/target-real
    WAV path (absolute or relative to a frozen eval directory).
    """
    language = str(probe.get("language") or "ml")
    ref_path = audio_resolver(probe, "ref")
    tgt_path = audio_resolver(probe, "target")
    gen_path = pathlib.Path(gen_wav)
    usable, reason = is_usable_output(gen_path)
    ref_feat = backend.feats(ref_path)
    tgt_feat = backend.feats(tgt_path)
    ref_emb = backend.embed(ref_path)
    tgt_emb = backend.embed(tgt_path)
    row: dict[str, Any] = {
        "probe_id": probe["id"],
        "kind": probe.get("kind"),
        "language": language,
        "style": probe.get("style"),
        "speaker_id": probe.get("speaker_id"),
        "gender": probe.get("gender"),
        "output_usable": usable,
        "output_issue": reason,
    }
    if not usable:
        return row
    gf = backend.feats(gen_path)
    g_emb = backend.embed(gen_path)
    asr_ok = backend.enable_asr and backend.whisper_model is not None
    if supported_langs is not None:
        asr_ok = asr_ok and language in supported_langs
    transcript: str | None = None
    asr_cer: float | None = None
    asr_char_sim: float | None = None
    if asr_ok:
        transcript = backend.transcribe(gen_path, language)
        asr_cer = round(cer_of(probe.get("target_text", ""), transcript), 4)
        asr_char_sim = round(char_sim_of(probe.get("target_text", ""), transcript), 4)
    script_ok = script_matches_expected(transcript, language) if transcript is not None else None
    exp_norm = norm_text_for_cer(probe.get("target_text", ""))
    rate_ref = len(exp_norm) / max(ref_feat["duration_s"], 0.1)
    rate_gen = len(exp_norm) / max(gf["duration_s"], 0.1)
    row.update({
        "output_duration_s": gf["duration_s"],
        "asr_supported": bool(asr_ok),
        "asr_transcript": transcript,
        "asr_cer": asr_cer,
        "asr_char_sim": asr_char_sim,
        "asr_expected_script": expected_script_for_language(language),
        "asr_got_script": script_of(transcript) if transcript is not None else None,
        "asr_script_ok": script_ok,
        "speaker_cos_gen_ref": round(backend.cos(g_emb, ref_emb), 4),
        "speaker_cos_gen_target_real": round(backend.cos(g_emb, tgt_emb), 4),
        "speaker_cos_ref_target_real": round(backend.cos(ref_emb, tgt_emb), 4),
        "feat": gf,
        "style_vs_ref": {
            "abs_f0_std_st": round(abs((gf["f0_std_st"] or 0.0) - (ref_feat["f0_std_st"] or 0.0)), 3)
            if gf["f0_std_st"] is not None and ref_feat["f0_std_st"] is not None
            else None,
            "abs_f0_mean_st": round(abs((gf["f0_mean_st"] or 0.0) - (ref_feat["f0_mean_st"] or 0.0)), 3)
            if gf["f0_mean_st"] is not None and ref_feat["f0_mean_st"] is not None
            else None,
            "abs_energy_std_db": round(abs(gf["energy_std_db"] - ref_feat["energy_std_db"]), 3),
            "rate_rel_err": round(abs(rate_gen - rate_ref) / max(rate_ref, 0.1), 3),
        },
        "style_vs_target_real": {
            "abs_f0_std_st": round(abs((gf["f0_std_st"] or 0.0) - (tgt_feat["f0_std_st"] or 0.0)), 3)
            if gf["f0_std_st"] is not None and tgt_feat["f0_std_st"] is not None
            else None,
            "abs_f0_mean_st": round(abs((gf["f0_mean_st"] or 0.0) - (tgt_feat["f0_mean_st"] or 0.0)), 3)
            if gf["f0_mean_st"] is not None and tgt_feat["f0_mean_st"] is not None
            else None,
            "abs_energy_std_db": round(abs(gf["energy_std_db"] - tgt_feat["energy_std_db"]), 3),
            "duration_ratio_gen_target": round(gf["duration_s"] / max(tgt_feat["duration_s"], 0.1), 3),
        },
        "ref_feat": ref_feat,
        "target_real_feat": tgt_feat,
    })
    return row


def add_clone_top1(rows: list[dict[str, Any]], probes: list[dict[str, Any]], backend: GradingBackend, audio_resolver) -> None:
    """Attach speaker top-1 / margin on the clone gallery for clone rows."""
    clone_probes = [p for p in probes if p.get("kind") == "clone"]
    if not clone_probes:
        return
    by_id = {p["id"]: p for p in clone_probes}
    gallery: dict[str, list[tuple[str, str, np.ndarray]]] = {}
    for p in clone_probes:
        ref_path = str(audio_resolver(p, "ref"))
        lst = gallery.setdefault(str(p["speaker_id"]), [])
        if all(path != ref_path for _pid, path, _emb in lst):
            lst.append((p["id"], ref_path, backend.embed(ref_path)))
    speaker_ids = sorted(gallery)
    for row in rows:
        if row.get("kind") != "clone" or not row.get("output_usable"):
            continue
        probe = by_id.get(row["probe_id"])
        if probe is None:
            continue
        gen_path = row.get("_gen_path")
        if not gen_path:
            continue
        g_emb = backend.embed(gen_path)
        sims: list[tuple[float, str]] = []
        for spk in speaker_ids:
            refs = gallery[spk]
            # Exclude the probe's own reference clip only when the speaker has another ref.
            vals = [backend.cos(g_emb, emb) for _pid, path, emb in refs if path != str(audio_resolver(probe, "ref"))]
            if not vals:
                vals = [backend.cos(g_emb, emb) for _pid, _p, emb in refs]
            sims.append((max(vals), spk))
        sims.sort(reverse=True)
        top1_sim, top1_spk = sims[0]
        top2_sim = sims[1][0] if len(sims) > 1 else top1_sim
        own = next((s for s, spk in sims if spk == probe["speaker_id"]), None)
        rank = int(1 + sum(1 for s, _spk in sims if own is not None and s > own))
        row["speaker_top1_correct"] = bool(top1_spk == probe["speaker_id"])
        row["speaker_top1_rank"] = rank
        row["speaker_top1_sim"] = round(float(top1_sim), 4)
        row["speaker_top2_sim"] = round(float(top2_sim), 4)
        row["speaker_top1_margin"] = round(float(top1_sim - top2_sim), 4)


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-probe grade rows (expects rows for one model)."""
    usable = [r for r in rows if r.get("output_usable")]
    asr_rows = [r for r in usable if r.get("asr_cer") is not None]
    clone = [r for r in rows if r.get("kind") == "clone"]
    style = [r for r in rows if r.get("kind") == "style"]
    clone_asr = [r for r in asr_rows if r.get("kind") == "clone"]
    style_asr = [r for r in asr_rows if r.get("kind") == "style"]
    clone_top = [r for r in clone if "speaker_top1_correct" in r and r.get("speaker_top1_correct") is not None]
    style_usable = [r for r in style if r.get("output_usable")]

    def style_metric(sub: list[dict[str, Any]], section: str, key: str) -> float | None:
        return mean([(r.get(section) or {}).get(key) for r in sub])

    return {
        "n_probes": len(rows),
        "n_outputs_usable": len(usable),
        "n_outputs_unusable": len(rows) - len(usable),
        "n_asr_graded": len(asr_rows),
        "cer_mean": mean([r["asr_cer"] for r in asr_rows]),
        "cer_median": round(float(np.median([r["asr_cer"] for r in asr_rows])), 4) if asr_rows else None,
        "char_sim_mean": mean([r["asr_char_sim"] for r in asr_rows]),
        "speaker_cos_gen_ref_mean": mean([r["speaker_cos_gen_ref"] for r in usable]),
        "speaker_cos_gen_target_real_mean": mean([r["speaker_cos_gen_target_real"] for r in usable]),
        "clone_cer_mean": mean([r["asr_cer"] for r in clone_asr]),
        "clone_speaker_cos_gen_ref_mean": mean([r["speaker_cos_gen_ref"] for r in usable if r.get("kind") == "clone"]),
        "clone_speaker_cos_gen_target_real_mean": mean(
            [r["speaker_cos_gen_target_real"] for r in usable if r.get("kind") == "clone"]
        ),
        "clone_top1_correct_n": sum(1 for r in clone_top if r.get("speaker_top1_correct")) if clone_top else None,
        "clone_top1_n": len(clone_top) if clone_top else None,
        "clone_top1_acc": mean([1.0 if r.get("speaker_top1_correct") else 0.0 for r in clone_top]) if clone_top else None,
        "clone_top1_margin_mean": mean([r.get("speaker_top1_margin") for r in clone_top]) if clone_top else None,
        "style_n": len(style),
        "style_cer_mean": mean([r["asr_cer"] for r in style_asr]),
        "style_speaker_cos_gen_ref_mean": mean([r["speaker_cos_gen_ref"] for r in style_usable]),
        "style_speaker_cos_gen_target_real_mean": mean([r["speaker_cos_gen_target_real"] for r in style_usable]),
        "style_abs_f0_std_st": style_metric(style_usable, "style_vs_ref", "abs_f0_std_st"),
        "style_abs_f0_mean_st": style_metric(style_usable, "style_vs_ref", "abs_f0_mean_st"),
        "style_abs_energy_std_db": style_metric(style_usable, "style_vs_ref", "abs_energy_std_db"),
        "style_vs_target_abs_f0_std_st": style_metric(style_usable, "style_vs_target_real", "abs_f0_std_st"),
        "style_rate_rel_err": style_metric(style_usable, "style_vs_ref", "rate_rel_err"),
        "clipped_clips": sum(1 for r in usable if (r.get("feat", {}).get("clipped_samples") or 0) > 0),
        "non_expected_script_clips": sum(1 for r in asr_rows if r.get("asr_script_ok") is False),
        "asr_unsupported_probes": sum(1 for r in usable if not r.get("asr_supported")),
    }


def paired_stats(
    base_rows: list[dict[str, Any]],
    cand_rows: list[dict[str, Any]],
    *,
    seed: int = BOOT_SEED_DEFAULT,
    n_boot: int = BOOT_N_DEFAULT,
) -> dict[str, Any]:
    """Paired deltas (cand - base) with bootstrap CIs on common probe ids."""
    base_by_id = {r["probe_id"]: r for r in base_rows}
    cand_by_id = {r["probe_id"]: r for r in cand_rows}
    common = sorted(set(base_by_id) & set(cand_by_id))
    getters = {
        "cer": lambda r: r.get("asr_cer"),
        "char_sim": lambda r: r.get("asr_char_sim"),
        "speaker_cos_gen_ref": lambda r: r.get("speaker_cos_gen_ref"),
        "speaker_cos_gen_target_real": lambda r: r.get("speaker_cos_gen_target_real"),
        "abs_f0_std_st": lambda r: (r.get("style_vs_ref") or {}).get("abs_f0_std_st"),
        "abs_f0_mean_st": lambda r: (r.get("style_vs_ref") or {}).get("abs_f0_mean_st"),
        "abs_energy_std_db": lambda r: (r.get("style_vs_ref") or {}).get("abs_energy_std_db"),
        "rate_rel_err": lambda r: (r.get("style_vs_ref") or {}).get("rate_rel_err"),
        "speaker_top1_margin": lambda r: r.get("speaker_top1_margin"),
    }

    def deltas_for(ids: list[str]) -> dict[str, list[float]]:
        out: dict[str, list[float]] = {k: [] for k in getters}
        for pid in ids:
            b, c = base_by_id[pid], cand_by_id[pid]
            if not (b.get("output_usable") and c.get("output_usable")):
                continue
            for key, fn in getters.items():
                bv, cv = fn(b), fn(c)
                if bv is None or cv is None:
                    continue
                out[key].append(float(cv) - float(bv))
        return out

    def block(ids: list[str]) -> dict[str, Any]:
        d = deltas_for(ids)
        return {k: pair_bootstrap(v, seed=seed, n_boot=n_boot) for k, v in d.items() if v}

    clone_ids = [pid for pid in common if base_by_id[pid].get("kind") == "clone"]
    style_ids = [pid for pid in common if base_by_id[pid].get("kind") == "style"]
    return {
        "n_common_probes": len(common),
        "all": block(common),
        "clone": block(clone_ids),
        "style": block(style_ids),
        "clone_top1": {
            "base_correct": sum(1 for pid in clone_ids if base_by_id[pid].get("speaker_top1_correct")),
            "cand_correct": sum(1 for pid in clone_ids if cand_by_id[pid].get("speaker_top1_correct")),
            "n": len(clone_ids),
        },
    }
