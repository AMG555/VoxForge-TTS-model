#!/usr/bin/env python3
"""Head-to-head grader: SPRINGLab/Indic-Mio vs committed AI4Bharat/IndicF5 base.

Uses the exact same grading stack as `train/eval_v2/grade_eval.py`:
  * ASR: smcproject/vegam-whisper-medium-ml-int8 (CUDA int8)
  * Speaker: Resemblyzer VoiceEncoder (CUDA) + 16-speaker leave-own-ref-out gallery
  * Prosody: librosa.yin F0 + 20 ms RMS energy
  * Stats: 5,000-resample paired bootstrap CI (seed 20261224): Δ = Indic-Mio − IndicF5 base
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import pathlib
import random
import time
import unicodedata

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

BOOT_SEED = 20261224
BOOT_N = 5000


def load_mono(path: str | pathlib.Path, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if target_sr and sr != target_sr:
        g = math.gcd(int(sr), int(target_sr))
        data = resample_poly(data, target_sr // g, sr // g).astype("float32")
        sr = target_sr
    return data.astype("float32"), int(sr)


def norm_text(text: str | None) -> str:
    text = unicodedata.normalize("NFC", text or "")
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


def script_of(text: str | None) -> str | None:
    for ch in text or "":
        cp = ord(ch)
        if 0x0D00 <= cp <= 0x0D7F:
            return "MALAYALAM"
        if 0x0900 <= cp <= 0x097F:
            return "DEVANAGARI"
        if 0x0B80 <= cp <= 0x0BFF:
            return "TAMIL"
        if 0x0041 <= cp <= 0x024F:
            return "LATIN"
    return None


def acoustic_features(wav_path: pathlib.Path | str) -> dict:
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
    else:
        speech_ratio = 0.0
        energy_std_db = 0.0
    clipped = int(np.sum(np.abs(y) >= 0.999))
    hop = 256
    f0 = np.asarray(librosa.yin(y, fmin=65, fmax=400, sr=sr, frame_length=2048, hop_length=hop), dtype=np.float64)
    if usable:
        frms = np.sqrt(np.mean(y[:usable].reshape(-1, frame).astype(np.float64) ** 2, axis=1))
        idx = np.minimum((np.arange(len(f0)) * hop) // frame, len(frms) - 1)
        active_yin = frms[idx] > max(1e-3, 0.15 * np.percentile(frms, 95))
    else:
        active_yin = np.zeros(len(f0), dtype=bool)
    valid = active_yin & np.isfinite(f0) & (f0 >= 65) & (f0 <= 400)
    if np.any(valid):
        fv = f0[valid]
        st = 12 * np.log2(fv / 100.0)
        f0_mean_hz = float(np.mean(fv))
        f0_mean_st = float(np.mean(st))
        f0_std_st = float(np.std(st))
    else:
        f0_mean_hz = f0_mean_st = f0_std_st = None
    return {
        "duration_s": round(dur, 3),
        "peak": round(peak, 5),
        "rms_dbfs": round(20 * math.log10(max(rms, 1e-9)), 2),
        "clipped_samples": clipped,
        "speech_frame_ratio": round(speech_ratio, 3),
        "energy_std_db": round(energy_std_db, 2),
        "f0_mean_hz": round(f0_mean_hz, 2) if f0_mean_hz is not None else None,
        "f0_mean_st": round(f0_mean_st, 2) if f0_mean_st is not None else None,
        "f0_std_st": round(f0_std_st, 2) if f0_std_st is not None else None,
    }


def mean(vals):
    vals = [v for v in vals if v is not None]
    return round(float(np.mean(vals)), 4) if vals else None


def cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def resolve_vegam_dir(repo_or_path: str, cache_dir: pathlib.Path) -> str:
    p = pathlib.Path(repo_or_path)
    if p.is_dir() and (p / "model.bin").is_file() and (p / "tokenizer.json").is_file():
        return str(p)
    import shutil
    from huggingface_hub import hf_hub_download

    target = cache_dir / "vegam-whisper-medium-ml-int8"
    target.mkdir(parents=True, exist_ok=True)
    for fname in ("config.json", "model.bin", "vocabulary.txt"):
        dst = target / fname
        if not dst.is_file():
            src = hf_hub_download(repo_id=repo_or_path, filename=fname)
            shutil.copy2(src, dst)
    tok_dst = target / "tokenizer.json"
    if not tok_dst.is_file():
        # smcproject/vegam-whisper-medium-ml-int8 omits tokenizer.json; reuse faster-whisper-medium's.
        src = hf_hub_download(repo_id="Systran/faster-whisper-medium", filename="tokenizer.json")
        shutil.copy2(src, tok_dst)
    return str(target)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", required=True)
    ap.add_argument("--eval-dir", default="/content/indic-mio-eval")
    ap.add_argument(
        "--base-results",
        default="train/stage_ab_expanded_evidence/current_run/eval/grade_results.json",
        help="Committed IndicF5 base grade_results.json",
    )
    ap.add_argument("--vegam-dir", default="smcproject/vegam-whisper-medium-ml-int8")
    ap.add_argument("--ekman-only", action="store_true", help="Grade only the 6 Ekman-emotion style probes (48 clips)")
    args = ap.parse_args()

    eval_dir = pathlib.Path(args.eval_dir)
    mio_dir = eval_dir / "outputs" / "indic_mio"
    probes = json.loads(pathlib.Path(args.probes).read_text(encoding="utf-8"))
    if args.ekman_only:
        ekman = {"HAPPY", "SAD", "ANGER", "DISGUST", "FEAR", "SURPRISE"}
        probes = [p for p in probes if p["kind"] == "style" and p["style"].strip().upper() in ekman]
    base_all = json.loads(pathlib.Path(args.base_results).read_text(encoding="utf-8"))
    if args.ekman_only:
        ekman = {"HAPPY", "SAD", "ANGER", "DISGUST", "FEAR", "SURPRISE"}
        base_all = [r for r in base_all if r["kind"] == "style" and r["style"].strip().upper() in ekman]
    base_by_id = {r["probe_id"]: r for r in base_all if r.get("model") == "base"}

    from faster_whisper import WhisperModel
    from resemblyzer import VoiceEncoder, preprocess_wav

    t0 = time.time()
    vegam_path = resolve_vegam_dir(args.vegam_dir, eval_dir / "models")
    asr = WhisperModel(vegam_path, device="cuda", compute_type="int8")
    print(f"Loaded Vegam ASR from {vegam_path} in {time.time()-t0:.1f}s", flush=True)
    encoder = VoiceEncoder("cuda")

    def emb_of(path: str | pathlib.Path) -> np.ndarray:
        wav, _ = load_mono(path, 16000)
        return encoder.embed_utterance(preprocess_wav(wav, source_sr=16000))

    # Build 16-speaker leave-own-ref-out clone gallery
    clone_probes = [p for p in probes if p["kind"] == "clone"]
    gallery: dict[str, list[tuple[str, str, np.ndarray]]] = {}
    for p in clone_probes:
        gallery.setdefault(p["speaker_id"], []).append((p["id"], p["ref_audio"], emb_of(p["ref_audio"])))
    speaker_ids = sorted(gallery)

    results = []
    for i, p in enumerate(probes, 1):
        pid = p["id"]
        wpath = mio_dir / f"{pid}.wav"
        jpath = mio_dir / f"{pid}.json"
        if not wpath.exists() or not jpath.exists():
            print(f"WARN: missing output for {pid}", flush=True)
            continue
        meta = json.loads(jpath.read_text(encoding="utf-8"))
        if not meta.get("ok"):
            continue
        y16, _ = load_mono(wpath, 16000)
        segs, _info = asr.transcribe(y16, language="ml", beam_size=5, vad_filter=False)
        hyp = "".join(s.text for s in segs).strip()
        exp_n = norm_text(p["target_text"])
        hyp_n = norm_text(hyp)
        cer = levenshtein(exp_n, hyp_n) / max(1, len(exp_n))
        sim = difflib.SequenceMatcher(None, exp_n, hyp_n).ratio()

        g_emb = emb_of(wpath)
        r_emb = emb_of(p["ref_audio"])
        t_emb = emb_of(p["target_wav"])
        feat = acoustic_features(wpath)
        r_feat = acoustic_features(p["ref_audio"])
        t_feat = acoustic_features(p["target_wav"])

        exp_len = max(1, len(exp_n))
        rate_gen = exp_len / max(0.05, feat["duration_s"])
        rate_ref = exp_len / max(0.05, r_feat["duration_s"])

        row = {
            "probe_id": pid,
            "kind": p["kind"],
            "model": "indic_mio",
            "style": p["style"],
            "speaker_id": p["speaker_id"],
            "gender": p["gender"],
            "synth_elapsed_s": meta.get("elapsed_s"),
            "rtf": meta.get("rtf"),
            "output_duration_s": feat["duration_s"],
            "asr_transcript": hyp,
            "asr_got_script": script_of(hyp),
            "asr_cer": round(cer, 4),
            "asr_char_sim": round(sim, 4),
            "speaker_cos_gen_ref": round(cos(g_emb, r_emb), 4),
            "speaker_cos_gen_target_real": round(cos(g_emb, t_emb), 4),
            "feat": feat,
            "style_vs_ref": {
                "abs_f0_std_st": round(abs(feat["f0_std_st"] - r_feat["f0_std_st"]), 4) if feat["f0_std_st"] is not None and r_feat["f0_std_st"] is not None else None,
                "abs_f0_mean_st": round(abs(feat["f0_mean_st"] - r_feat["f0_mean_st"]), 4) if feat["f0_mean_st"] is not None and r_feat["f0_mean_st"] is not None else None,
                "abs_energy_std_db": round(abs(feat["energy_std_db"] - r_feat["energy_std_db"]), 4),
                "rate_rel_err": round(abs(rate_gen - rate_ref) / max(0.1, rate_ref), 4),
            },
            "style_vs_target_real": {
                "abs_f0_std_st": round(abs(feat["f0_std_st"] - t_feat["f0_std_st"]), 4) if feat["f0_std_st"] is not None and t_feat["f0_std_st"] is not None else None,
                "duration_ratio_gen_target": round(feat["duration_s"] / max(0.05, t_feat["duration_s"]), 4),
            },
        }
        if p["kind"] == "clone":
            sims = []
            for spk in speaker_ids:
                vals = [cos(g_emb, e) for _pid, path, e in gallery[spk] if path != p["ref_audio"]]
                if not vals:
                    vals = [cos(g_emb, e) for _pid, _path, e in gallery[spk]]
                sims.append((max(vals), spk))
            sims.sort(reverse=True)
            top1_sim, top1_spk = sims[0]
            top2_sim = sims[1][0] if len(sims) > 1 else top1_sim
            own_sim = next(sv for sv, sp in sims if sp == p["speaker_id"])
            rank = 1 + sum(1 for sv, _sp in sims if sv > own_sim)
            row.update({
                "speaker_top1_correct": bool(top1_spk == p["speaker_id"]),
                "speaker_top1_rank": int(rank),
                "speaker_top1_margin": round(float(top1_sim - top2_sim), 4),
            })
        results.append(row)
        if i % 16 == 0 or i == len(probes):
            print(f"Graded {i}/{len(probes)}", flush=True)

    (eval_dir / "shootout_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Summary + paired bootstrap (Δ = Indic-Mio − IndicF5 base)
    def agg(rows: list[dict]) -> dict:
        csub = [r for r in rows if r["kind"] == "clone" and "speaker_top1_correct" in r]
        return {
            "n": len(rows),
            "asr_cer_mean": mean([r["asr_cer"] for r in rows]),
            "asr_char_sim_mean": mean([r["asr_char_sim"] for r in rows]),
            "speaker_cos_gen_ref_mean": mean([r["speaker_cos_gen_ref"] for r in rows]),
            "speaker_cos_gen_target_real_mean": mean([r["speaker_cos_gen_target_real"] for r in rows]),
            "style_vs_ref_abs_f0_std_st": mean([r["style_vs_ref"]["abs_f0_std_st"] for r in rows]),
            "style_vs_ref_abs_f0_mean_st": mean([r["style_vs_ref"]["abs_f0_mean_st"] for r in rows]),
            "style_vs_ref_abs_energy_std_db": mean([r["style_vs_ref"]["abs_energy_std_db"] for r in rows]),
            "style_vs_ref_rate_rel_err": mean([r["style_vs_ref"]["rate_rel_err"] for r in rows]),
            "duration_s_mean": mean([r["output_duration_s"] for r in rows]),
            "rtf_mean": mean([r.get("rtf") for r in rows]),
            "clipped_clips": sum(1 for r in rows if (r["feat"]["clipped_samples"] or 0) > 0),
            "non_ml_script": sum(1 for r in rows if r["asr_got_script"] not in (None, "MALAYALAM")),
            "speaker_top1_correct_n": sum(1 for r in csub if r["speaker_top1_correct"]) if csub else None,
            "speaker_top1_acc": mean([1.0 if r["speaker_top1_correct"] else 0.0 for r in csub]) if csub else None,
            "speaker_top1_margin_mean": mean([r["speaker_top1_margin"] for r in csub]) if csub else None,
        }

    mio_by_id = {r["probe_id"]: r for r in results}
    summary = {"by_model": {"indicf5_base": {}, "indic_mio": {}}, "bootstrap_mio_minus_indicf5": {}}
    rng = random.Random(BOOT_SEED)

    for kind in ("all", "clone", "style"):
        b_rows = [r for r in base_all if r.get("model") == "base" and (kind == "all" or r["kind"] == kind)]
        m_rows = [r for r in results if (kind == "all" or r["kind"] == kind)]
        summary["by_model"]["indicf5_base"][kind] = agg(b_rows)
        summary["by_model"]["indic_mio"][kind] = agg(m_rows)

        pairs = [(base_by_id[pid], mio_by_id[pid]) for pid in mio_by_id if pid in base_by_id and (kind == "all" or mio_by_id[pid]["kind"] == kind)]
        if not pairs:
            continue
        metrics = [
            ("asr_cer", lambda r: r["asr_cer"]),
            ("asr_char_sim", lambda r: r["asr_char_sim"]),
            ("speaker_cos_gen_ref", lambda r: r["speaker_cos_gen_ref"]),
            ("speaker_cos_gen_target_real", lambda r: r["speaker_cos_gen_target_real"]),
            ("style_abs_f0_std_st", lambda r: r["style_vs_ref"]["abs_f0_std_st"]),
            ("style_abs_f0_mean_st", lambda r: r["style_vs_ref"]["abs_f0_mean_st"]),
            ("style_abs_energy_std_db", lambda r: r["style_vs_ref"]["abs_energy_std_db"]),
            ("style_rate_rel_err", lambda r: r["style_vs_ref"]["rate_rel_err"]),
        ]
        boot = {}
        n = len(pairs)
        for name, fn in metrics:
            vals = []
            for b, m in pairs:
                vb, vm = fn(b), fn(m)
                if vb is not None and vm is not None:
                    vals.append(float(vm) - float(vb))
            if not vals:
                continue
            nv = len(vals)
            sims = sorted(float(np.mean([vals[rng.randrange(nv)] for _ in range(nv)])) for _ in range(BOOT_N))
            boot[name] = {
                "mean_delta": round(float(np.mean(vals)), 4),
                "ci95_low": round(sims[int(0.025 * BOOT_N)], 4),
                "ci95_high": round(sims[int(0.975 * BOOT_N) - 1], 4),
                "n": nv,
            }
        summary["bootstrap_mio_minus_indicf5"][kind] = boot

    run_meta = json.loads((eval_dir / "run_meta.json").read_text(encoding="utf-8")) if (eval_dir / "run_meta.json").exists() else {}
    spot_meta = json.loads((eval_dir / "spot22_summary.json").read_text(encoding="utf-8")) if (eval_dir / "spot22_summary.json").exists() else None

    (eval_dir / "shootout_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (eval_dir / "shootout_paired_bootstrap.json").write_text(json.dumps(summary["bootstrap_mio_minus_indicf5"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Render Markdown report
    lines = [
        f"# Shoot-Out: SPRINGLab/Indic-Mio vs AI4Bharat/IndicF5 Base ({len(probes)} Malayalam Probes)",
        "",
        f"- **GPU:** {run_meta.get('gpu_name')} | **Peak VRAM:** {run_meta.get('peak_vram_alloc_gb')} / {run_meta.get('peak_vram_reserved_gb')} GiB",
        f"- **Indic-Mio RTF (mean / median):** {run_meta.get('rtf_mean')} / {run_meta.get('rtf_median')} | **Probes ok:** {run_meta.get('probes_ok')}/{run_meta.get('probes_total')}",
        f"- **Indic-Mio rev:** `{run_meta.get('model_rev')}` | **Codec:** `{run_meta.get('codec_id')}@{run_meta.get('codec_rev')}` (`{run_meta.get('codec_sample_rate')} Hz`)",
        "",
        "## Aggregate Metrics (IndicF5 Base → Indic-Mio)",
        "",
        "| Split | n | ASR CER ↓ | Char-Sim ↑ | Spk Cos gen↔ref ↑ | F0 SD dev (st) ↓ | F0 Mean dev (st) ↓ | Energy SD dev (dB) ↓ | Clipped |",
        "| --- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |",
    ]
    for kind in ("all", "clone", "style"):
        b = summary["by_model"]["indicf5_base"][kind]
        m = summary["by_model"]["indic_mio"][kind]
        if not m["n"]:
            continue
        lines.append(
            f"| **{kind.title()}** | {m['n']} | `{b['asr_cer_mean']} → {m['asr_cer_mean']}` | "
            f"`{b['asr_char_sim_mean']} → {m['asr_char_sim_mean']}` | "
            f"`{b['speaker_cos_gen_ref_mean']} → {m['speaker_cos_gen_ref_mean']}` | "
            f"`{b['style_vs_ref_abs_f0_std_st']} → {m['style_vs_ref_abs_f0_std_st']}` | "
            f"`{b['style_vs_ref_abs_f0_mean_st']} → {m['style_vs_ref_abs_f0_mean_st']}` | "
            f"`{b['style_vs_ref_abs_energy_std_db']} → {m['style_vs_ref_abs_energy_std_db']}` | "
            f"{m['clipped_clips']} |"
        )
    cb = summary["by_model"]["indicf5_base"]["clone"]
    cm = summary["by_model"]["indic_mio"]["clone"]
    if cm["speaker_top1_correct_n"] is not None:
        lines += [
            "",
            f"Clone speaker top-1 accuracy: `{cb['speaker_top1_correct_n']}/32 → {cm['speaker_top1_correct_n']}/32` "
            f"(margin `{cb['speaker_top1_margin_mean']} → {cm['speaker_top1_margin_mean']}`).",
        ]
    lines += [
        "",
        "## Paired Deltas (Indic-Mio − IndicF5 Base, 95% Bootstrap CI, 5,000 resamples)",
        "",
        "| Metric | All Δ [95% CI] | Clone Δ [95% CI] | Style Δ [95% CI] |",
        "| --- | :---: | :---: | :---: |",
    ]
    for key in ("asr_cer", "asr_char_sim", "speaker_cos_gen_ref", "style_abs_f0_std_st", "style_abs_f0_mean_st", "style_abs_energy_std_db", "style_rate_rel_err"):
        cells = []
        for kind in ("all", "clone", "style"):
            d = summary["bootstrap_mio_minus_indicf5"].get(kind, {}).get(key)
            cells.append(f"`{d['mean_delta']:+.4f} [{d['ci95_low']:+.4f}, {d['ci95_high']:+.4f}]`" if d else "—")
        lines.append(f"| `{key}` | {' | '.join(cells)} |")

    if spot_meta:
        lines += [
            "",
            f"## 22-Language + English Spot-Check ({spot_meta['ok']}/{spot_meta['total']} ok)",
            "",
            "| Code | Language | OK | Dur (s) | RTF | Codes | Peak | Clipped |",
            "| :---: | --- | :---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in spot_meta["rows"]:
            lines.append(
                f"| `{r['code']}` | {r['language']} | {'✅' if r['ok'] else '❌'} | "
                f"{r.get('duration_s', '—')} | {r.get('rtf', '—')} | {r.get('num_codes', 0)} | "
                f"{r.get('peak', '—')} | {r.get('clipped_samples', '—')} |"
            )

    report_path = eval_dir / "SHOOTOUT_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
