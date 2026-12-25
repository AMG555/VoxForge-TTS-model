#!/usr/bin/env python3
"""Grade completed IndicF5 pilot outputs: ASR, speaker similarity, prosody."""

from __future__ import annotations

import difflib
import json
import math
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

try:
    from indic_transliteration import sanscript
    from indic_transliteration.sanscript import transliterate
except Exception:  # pragma: no cover - optional dependency
    sanscript = None
    transliterate = None

LANG_SCHEME = {
    "as": "BENGALI",
    "bn": "BENGALI",
    "gu": "GUJARATI",
    "hi": "DEVANAGARI",
    "kn": "KANNADA",
    "ml": "MALAYALAM",
    "mr": "DEVANAGARI",
    "or": "ORIYA",
    "pa": "GURMUKHI",
    "ta": "TAMIL",
    "te": "TELUGU",
}

SCRIPT_RANGES = [
    (0x0900, 0x097F, "DEVANAGARI"),
    (0x0980, 0x09FF, "BENGALI"),
    (0x0A00, 0x0A7F, "GURMUKHI"),
    (0x0A80, 0x0AFF, "GUJARATI"),
    (0x0B00, 0x0B7F, "ORIYA"),
    (0x0B80, 0x0BFF, "TAMIL"),
    (0x0C00, 0x0C7F, "TELUGU"),
    (0x0C80, 0x0CFF, "KANNADA"),
    (0x0D00, 0x0D7F, "MALAYALAM"),
]


def detect_script(text: str) -> str | None:
    counts: dict[str, int] = {}
    for ch in text or "":
        cp = ord(ch)
        for lo, hi, name in SCRIPT_RANGES:
            if lo <= cp <= hi:
                counts[name] = counts.get(name, 0) + 1
                break
    if not counts:
        return None
    return max(counts, key=counts.get)


MALAYALAM_CHILLU = {
    "\u0d7d": "\u0d32\u0d4d",  # ൽ -> ല്
    "\u0d7c": "\u0d30\u0d4d",  # ർ -> ര്
    "\u0d7b": "\u0d28\u0d4d",  # ൻ -> ന്
    "\u0d7e": "\u0d33\u0d4d",  # ൾ -> ള്
    "\u0d7a": "\u0d23\u0d4d",  # ൺ -> ണ്
}


def to_iast(text: str, scheme_name: str | None) -> str | None:
    if not text or not scheme_name or sanscript is None or transliterate is None:
        return None
    try:
        if scheme_name == "MALAYALAM":
            for ch, repl in MALAYALAM_CHILLU.items():
                text = text.replace(ch, repl)
        scheme = getattr(sanscript, scheme_name)
        out = transliterate(text, scheme, sanscript.IAST)
        return out.lower()
    except Exception:
        return None



BASE = Path(r"D:\PROJECTS\AI_BASED_PROJECTS\VoxForge-FineTuned-Model")
OUT = BASE / "pilot" / "out"
PILOT = BASE / "pilot"

SMOKE_TRANSCRIPT = "ਭਹੰਪੀ ਵਿੱਚ ਸਮਾਰਕਾਂ ਦੇ ਭਵਨ ਨਿਰਮਾਣ ਕਲਾ ਦੇ ਵੇਰਵੇ ਗੁੰਝਲਦਾਰ ਅਤੇ ਹੈਰਾਨ ਕਰਨ ਵਾਲੇ ਹਨ, ਜੋ ਮੈਨੂੰ ਖੁਸ਼ ਕਰਦੇ  ਹਨ।"

SMOKE = {
    "id": "smoke_hi_pan",
    "kind": "smoke",
    "language": "Hindi",
    "code": "hi",
    "ref_audio": str(BASE / "models" / "indicf5-base" / "prompts" / "PAN_F_HAPPY_00001.wav"),
    "ref_transcript": SMOKE_TRANSCRIPT,
    "ref_style": "HAPPY",
    "text": "नमस्ते! संगीत की तरह जीवन भी खूबसूरत होता है, बस इसे सही ताल में जीना आना चाहिए.",
    "out_wav": str(OUT / "smoke_hi.wav"),
    "out_json": str(OUT / "smoke_hi.json"),
}


def norm_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    drop = set(" \t\r\n.,!?;:।॥،؟\"'“”‘’()-–—[]{}")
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


def load_mono(path: str, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    data, sr = sf.read(path, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if target_sr and sr != target_sr:
        g = math.gcd(int(sr), int(target_sr))
        data = resample_poly(data, target_sr // g, sr // g).astype("float32")
        sr = target_sr
    return data.astype("float32"), int(sr)


def prosody(path: str) -> dict:
    import librosa

    y, sr = load_mono(path, 16000)
    if y.size < 2048:
        return {"error": "too short"}
    f0, voiced_flag, _voiced_prob = librosa.pyin(
        y, fmin=65, fmax=400, sr=sr, frame_length=2048, hop_length=256, fill_na=np.nan
    )
    voiced = f0[voiced_flag & np.isfinite(f0) & (f0 > 0)]
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    rms_db = 20 * np.log10(np.maximum(rms, 1e-6))
    active = rms > max(1e-4, float(np.sqrt(np.mean(y**2))) * 0.15)
    out: dict = {
        "duration_seconds": round(len(y) / sr, 3),
        "voiced_frame_ratio": round(float(np.mean(active)), 3),
    }
    if voiced.size:
        med = float(np.median(voiced))
        st = 12 * np.log2(voiced / med)
        out.update(
            {
                "f0_median_hz": round(med, 2),
                "f0_mean_hz": round(float(np.mean(voiced)), 2),
                "f0_std_semitones": round(float(np.std(st)), 2),
                "f0_range_p10_p90_semitones": round(float(np.percentile(st, 90) - np.percentile(st, 10)), 2),
            }
        )
    out["rms_mean_dbfs"] = round(float(np.mean(rms_db[active])) if np.any(active) else float(np.mean(rms_db)), 2)
    out["rms_std_db"] = round(float(np.std(rms_db[active])) if np.any(active) else float(np.std(rms_db)), 2)
    return out


class Grader:
    def __init__(self) -> None:
        self.sr = 16000

    def load_asr(self) -> None:
        from faster_whisper import WhisperModel

        t0 = time.perf_counter()
        self.asr = WhisperModel("small", device="cpu", compute_type="int8")
        print(f"loaded faster-whisper small in {time.perf_counter() - t0:.1f}s", flush=True)
        sys.stdout.flush()

    def load_speaker(self) -> None:
        from resemblyzer import VoiceEncoder

        self.encoder = VoiceEncoder("cpu")
        self.emb_cache: dict[str, np.ndarray] = {}

    def embed(self, path: str) -> np.ndarray:
        from resemblyzer import preprocess_wav

        key = str(path)
        if key not in self.emb_cache:
            wav = preprocess_wav(key)
            self.emb_cache[key] = self.encoder.embed_utterance(wav)
        return self.emb_cache[key]

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.dot(a, b) / denom) if denom else 0.0

    def transcribe(self, path: str, language: str | None) -> dict:
        y, _ = load_mono(path, self.sr)
        kwargs = {"beam_size": 5, "vad_filter": False}
        if language:
            kwargs["language"] = language
        segs, info = self.asr.transcribe(y, **kwargs)
        text = "".join(seg.text for seg in segs).strip()
        return {
            "forced_language": language,
            "detected_language": info.language,
            "language_probability": round(float(info.language_probability), 3),
            "transcript": text,
        }


def score_transcript(expected_text: str, transcript: str, code: str) -> dict:
    exp_norm = norm_text(expected_text)
    got_norm = norm_text(transcript or "")
    sim = difflib.SequenceMatcher(None, exp_norm, got_norm).ratio() if exp_norm and got_norm else 0.0
    dist = levenshtein(exp_norm, got_norm) / max(1, len(exp_norm))
    exp_script = detect_script(expected_text)
    got_script = detect_script(transcript or "")
    score: dict = {
        "expected_norm": exp_norm,
        "transcript_norm": got_norm,
        "char_similarity": round(float(sim), 3),
        "cer": round(float(dist), 3),
        "expected_script": exp_script,
        "transcript_script": got_script,
    }
    if exp_script and got_script and exp_script != got_script:
        lat_exp = to_iast(expected_text, LANG_SCHEME.get(code))
        lat_got = to_iast(transcript or "", got_script)
        if lat_exp and lat_got:
            phonetic_sim = difflib.SequenceMatcher(None, lat_exp, lat_got).ratio()
            phonetic_cer = levenshtein(lat_exp, lat_got) / max(1, len(lat_exp))
            score.update(
                {
                    "phonetic_similarity": round(float(phonetic_sim), 3),
                    "phonetic_cer": round(float(phonetic_cer), 3),
                    "iast_expected": lat_exp,
                    "iast_transcript": lat_got,
                }
            )
    if "phonetic_similarity" in score:
        score["headline_score"] = score["phonetic_similarity"]
        score["headline_cer"] = score["phonetic_cer"]
        score["headline_kind"] = "phon"
    else:
        score["headline_score"] = score["char_similarity"]
        score["headline_cer"] = score["cer"]
        score["headline_kind"] = "script"
    return score


def grade_jobs(grader: Grader, jobs: list[dict], ref_pool: dict[str, str] | None = None) -> list[dict]:
    results = []
    ref_pool = ref_pool or {}
    for job in jobs:
        wav = Path(job["out_wav"])
        meta_path = Path(job["out_json"])
        if not wav.exists() or not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("status") != 200:
            continue
        t0 = time.perf_counter()
        entry: dict = {
            "id": job["id"],
            "kind": job["kind"],
            "language": job["language"],
            "ref_style": job.get("ref_style"),
            "ref_audio": job["ref_audio"],
            "expected_text": job["text"],
            "out_wav": str(wav),
            "acoustic": meta.get("acoustic"),
            "elapsed_seconds": meta.get("elapsed_seconds"),
        }
        # ASR: forced-language and auto-detect runs; headline picks the higher score.
        try:
            forced = grader.transcribe(str(wav), job["code"])
            forced.update(score_transcript(job["text"], forced["transcript"], job["code"]))
        except Exception as exc:
            forced = {"error": str(exc)[:300]}
        try:
            auto = grader.transcribe(str(wav), None)
            auto.update(score_transcript(job["text"], auto["transcript"], job["code"]))
        except Exception as exc:
            auto = {"error": str(exc)[:300]}
        candidates = []
        if "headline_score" in forced:
            candidates.append(
                {
                    "source": "forced",
                    "headline_score": forced["headline_score"],
                    "headline_cer": forced["headline_cer"],
                    "headline_kind": forced["headline_kind"],
                    "transcript": forced["transcript"],
                    "language": forced.get("forced_language"),
                    "language_probability": forced.get("language_probability"),
                }
            )
        if "headline_score" in auto:
            candidates.append(
                {
                    "source": "auto",
                    "headline_score": auto["headline_score"],
                    "headline_cer": auto["headline_cer"],
                    "headline_kind": auto["headline_kind"],
                    "transcript": auto["transcript"],
                    "language": auto.get("detected_language"),
                    "language_probability": auto.get("language_probability"),
                }
            )
        entry["asr_for_lang"] = forced
        entry["asr_auto"] = auto
        entry["asr_best"] = max(candidates, key=lambda c: c["headline_score"]) if candidates else {"error": "no transcript"}
        # Speaker similarity
        try:
            e_out = grader.embed(str(wav))
            e_ref = grader.embed(job["ref_audio"])
            entry["speaker_cos_to_own_ref"] = round(grader.cosine(e_out, e_ref), 4)
            if job["language"] == "Malayalam":
                # Compare with the other Malayalam refs available in this pilot.
                other_refs = {
                    "CONV": BASE / "pilot" / "refs" / "native" / "malayalam_ref.wav",
                    "HAPPY": BASE / "pilot" / "refs" / "ml_happy_MAL_F_HAPPY_00385.wav",
                    "ANGER": BASE / "pilot" / "refs" / "ml_anger_MAL_F_ANGER_00545.wav",
                    "SAD": BASE / "pilot" / "refs" / "ml_sad_MAL_F_SAD_00023.wav",
                }
                own_style = job.get("ref_style")
                entry["ml_speaker_cos"] = {
                    style: round(grader.cosine(e_out, grader.embed(str(path))), 4)
                    for style, path in other_refs.items()
                }
                if own_style in entry["ml_speaker_cos"]:
                    entry["speaker_cos_to_own_ref"] = entry["ml_speaker_cos"][own_style]
            # Speaker identification across all native-language refs in the pool.
            if ref_pool:
                pool_cos = {
                    ref_id: round(grader.cosine(e_out, grader.embed(ref_path)), 4)
                    for ref_id, ref_path in ref_pool.items()
                }
                ranked = sorted(pool_cos.items(), key=lambda kv: kv[1], reverse=True)
                entry["ref_pool_cos"] = pool_cos
                entry["ref_pool_top1"] = ranked[0][0]
                entry["ref_pool_top1_cos"] = ranked[0][1]
                entry["ref_pool_second_cos"] = ranked[1][1] if len(ranked) > 1 else None
                entry["ref_pool_margin"] = round(ranked[0][1] - (ranked[1][1] if len(ranked) > 1 else 0.0), 4)
                own_pool_id = job["id"] if job["kind"] == "coverage" else None
                if own_pool_id and own_pool_id in pool_cos:
                    own_rank = [rid for rid, _ in ranked].index(own_pool_id) + 1
                    entry["ref_pool_rank_of_own_ref"] = own_rank
        except Exception as exc:
            entry["speaker_cos_error"] = str(exc)[:300]
        # Prosody for output and reference
        try:
            entry["prosody_out"] = prosody(str(wav))
        except Exception as exc:
            entry["prosody_out"] = {"error": str(exc)[:300]}
        try:
            entry["prosody_ref"] = prosody(job["ref_audio"])
        except Exception as exc:
            entry["prosody_ref"] = {"error": str(exc)[:300]}
        entry["grade_seconds"] = round(time.perf_counter() - t0, 1)
        results.append(entry)
        best = entry.get("asr_best", {})
        print(
            f"graded {job['id']}: asr={best.get('headline_score')} ({best.get('source')}/{best.get('headline_kind')}) "
            f"spk={entry.get('speaker_cos_to_own_ref')} ({entry['grade_seconds']}s)",
            flush=True,
        )
    return results


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.path.insert(0, str(PILOT))
    from run_pilot_batch import load_jobs

    jobs = [SMOKE] + load_jobs()
    ref_pool = {
        job["id"]: job["ref_audio"]
        for job in jobs[1:]
        if job["kind"] == "coverage"
    }
    grader = Grader()
    grader.load_asr()
    grader.load_speaker()
    results = grade_jobs(grader, jobs, ref_pool=ref_pool)
    report_path = OUT / "grade_report.json"
    report_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {report_path} graded={len(results)}/{len(jobs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
