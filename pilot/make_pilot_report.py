#!/usr/bin/env python3
"""Render pilot grade_report.json into markdown tables + summary."""

from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(r"D:\PROJECTS\AI_BASED_PROJECTS\VoxForge-FineTuned-Model")
PILOT = BASE / "pilot"
OUT = PILOT / "out"
REPORT = OUT / "grade_report.json"
NATIVE = PILOT / "refs" / "native" / "manifest.json"


def fmt(v, nd=2):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def spearman(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None

    def ranks(vals: list[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: vals[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else None


def asr_best(entry: dict) -> tuple[float | None, float | None, str]:
    best = entry.get("asr_best") or {}
    if "headline_score" in best:
        return (
            best.get("headline_score"),
            best.get("headline_cer"),
            f"{best.get('headline_kind', '?')}/{best.get('source', '?')}",
        )
    a = entry.get("asr_for_lang", {})
    if "phonetic_similarity" in a:
        return a.get("phonetic_similarity"), a.get("phonetic_cer"), "phon"
    return a.get("char_similarity"), a.get("cer"), "script"


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    results = json.loads(REPORT.read_text(encoding="utf-8"))
    native = {e["language"]: e for e in json.loads(NATIVE.read_text(encoding="utf-8"))}
    by_id = {r["id"]: r for r in results}
    lines: list[str] = []
    lines.append("# IndicF5 × VoxForge zero-shot pilot — grade summary")
    lines.append("")
    lines.append(f"Graded outputs: **{len(results)} / 15**")
    lines.append("")

    # Smoke
    smoke = by_id.get("smoke_hi_pan")
    lines.append("## Smoke: PAN female prompt → Hindi sample text")
    lines.append("")
    if smoke:
        sim, cer, kind = asr_best(smoke)
        lines.append(f"- Output: 24 kHz mono, {smoke['acoustic']['duration_seconds']} s, peak {smoke['acoustic']['peak_dbfs']} dBFS, RMS {smoke['acoustic']['rms_dbfs']} dBFS, clipped samples {smoke['acoustic']['clipped_samples']}")
        lines.append(f"- Generation time on CPU: {smoke['elapsed_seconds']} s")
        lines.append(f"- ASR (`small`, forced hi): {kind} similarity **{fmt(sim, 3)}**, CER **{fmt(cer, 3)}**")
        lines.append(f"- ASR transcript: `{smoke.get('asr_for_lang', {}).get('transcript', '')}`")
        lines.append(f"- Expected: `{smoke.get('expected_text', '')}`")
        lines.append(f"- Speaker cosine to own PAN ref: **{fmt(smoke.get('speaker_cos_to_own_ref'), 4)}**")
        lines.append(f"- Prosody F0 median/std: out {fmt(smoke.get('prosody_out', {}).get('f0_median_hz'))} Hz / {fmt(smoke.get('prosody_out', {}).get('f0_std_semitones'))} st vs ref {fmt(smoke.get('prosody_ref', {}).get('f0_median_hz'))} Hz / {fmt(smoke.get('prosody_ref', {}).get('f0_std_semitones'))} st")
    else:
        lines.append("Not graded yet.")
    lines.append("")

    # Coverage
    cov = [r for r in results if r["kind"] == "coverage"]
    lines.append(f"## 11-language coverage ({len(cov)}/11 graded)")
    lines.append("")
    lines.append("| Language | Ref style/gender | Out s | ASR score | CER | Speaker cos own | Pool rank | Pool margin | F0 out/ref Hz | F0 SD out/ref st | RMS SD out/ref dB |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |")
    for lang in ["Assamese", "Bengali", "Gujarati", "Hindi", "Kannada", "Malayalam", "Marathi", "Odia", "Punjabi", "Tamil", "Telugu"]:
        entry = by_id.get(f"cov_{lang.lower()}")
        if not entry:
            lines.append(f"| {lang} | — | — | — | — | — | — | — | — | — | — |")
            continue
        info = native.get(lang, {})
        sim, cer, kind = asr_best(entry)
        po = entry.get("prosody_out", {})
        pr = entry.get("prosody_ref", {})
        lines.append(
            "| {lang} | {style}/{gender} | {dur} | {sim} {kind} | {cer} | {spk} | {rank} | {margin} | {f0o}/{f0r} | {sdo}/{sdr} | {rmso}/{rmsr} |".format(
                lang=lang,
                style=info.get("ref_style", "—"),
                gender=(info.get("ref_gender") or "—")[:1],
                dur=fmt(entry["acoustic"]["duration_seconds"]),
                sim=fmt(sim, 3),
                kind=kind,
                cer=fmt(cer, 3),
                spk=fmt(entry.get("speaker_cos_to_own_ref"), 3),
                rank=entry.get("ref_pool_rank_of_own_ref", "—"),
                margin=fmt(entry.get("ref_pool_margin"), 3),
                f0o=fmt(po.get("f0_median_hz")),
                f0r=fmt(pr.get("f0_median_hz")),
                sdo=fmt(po.get("f0_std_semitones")),
                sdr=fmt(pr.get("f0_std_semitones")),
                rmso=fmt(po.get("rms_std_db")),
                rmsr=fmt(pr.get("rms_std_db")),
            )
        )
    lines.append("")

    # Style table
    style_entries = [r for r in results if r["kind"] == "style" or (r["kind"] == "coverage" and r["language"] == "Malayalam")]
    lines.append(f"## Malayalam style probe ({len(style_entries)}/4 graded, same target text)")
    lines.append("")
    lines.append("| Style | Ref clip | Out s | ASR score | Speaker cos own | ML cos CONV/HAPPY/ANGER/SAD | F0 out/ref Hz | F0 SD out/ref st | RMS SD out/ref dB |")
    lines.append("| --- | --- | ---: | ---: | ---: | --- | --- | --- | --- |")
    ml_sim, ml_f0_ref, ml_f0_out, ml_sd_ref, ml_sd_out, ml_rms_ref, ml_rms_out = [], [], [], [], [], [], []
    for style in ["CONV", "HAPPY", "ANGER", "SAD"]:
        entry = by_id.get("cov_malayalam" if style == "CONV" else f"style_ml_{style.lower()}")
        if not entry:
            lines.append(f"| {style} | — | — | — | — | — | — | — | — |")
            continue
        sim, cer, kind = asr_best(entry)
        ml = entry.get("ml_speaker_cos", {})
        po = entry.get("prosody_out", {})
        pr = entry.get("prosody_ref", {})
        ml_sim.append(sim or 0.0)
        if po.get("f0_median_hz") and pr.get("f0_median_hz"):
            ml_f0_out.append(po["f0_median_hz"])
            ml_f0_ref.append(pr["f0_median_hz"])
            ml_sd_out.append(po.get("f0_std_semitones", 0.0))
            ml_sd_ref.append(pr.get("f0_std_semitones", 0.0))
            ml_rms_out.append(po.get("rms_std_db", 0.0))
            ml_rms_ref.append(pr.get("rms_std_db", 0.0))
        ref_name = Path(entry["ref_audio"]).name
        ml_str = "/".join(fmt(ml.get(s), 3) for s in ("CONV", "HAPPY", "ANGER", "SAD"))
        lines.append(
            f"| {style} | {ref_name} | {fmt(entry['acoustic']['duration_seconds'])} | {fmt(sim, 3)} {kind} | "
            f"{fmt(entry.get('speaker_cos_to_own_ref'), 3)} | {ml_str} | {fmt(po.get('f0_median_hz'))}/{fmt(pr.get('f0_median_hz'))} | "
            f"{fmt(po.get('f0_std_semitones'))}/{fmt(pr.get('f0_std_semitones'))} | {fmt(po.get('rms_std_db'))}/{fmt(pr.get('rms_std_db'))} |"
        )
    lines.append("")
    if len(ml_f0_out) >= 2:
        lines.append(
            "Prosody correlation across styles (ref → output): F0 median Spearman **{f0}**, F0 SD Spearman **{sd}**, RMS SD Spearman **{rms}**.".format(
                f0=fmt(spearman(ml_f0_ref, ml_f0_out), 3),
                sd=fmt(spearman(ml_sd_ref, ml_sd_out), 3),
                rms=fmt(spearman(ml_rms_ref, ml_rms_out), 3),
            )
        )
        lines.append("")

    # Summary stats
    coverage_entries = cov
    if coverage_entries:
        sims = [asr_best(e)[0] for e in coverage_entries if asr_best(e)[0] is not None]
        cers = [asr_best(e)[1] for e in coverage_entries if asr_best(e)[1] is not None]
        spks = [e.get("speaker_cos_to_own_ref") for e in coverage_entries if e.get("speaker_cos_to_own_ref") is not None]
        top1 = [e for e in coverage_entries if e.get("ref_pool_top1") == e["id"]]
        margins = [e.get("ref_pool_margin") for e in coverage_entries if e.get("ref_pool_margin") is not None]
        lines.append("## Summary metrics")
        lines.append("")
        if sims:
            lines.append(f"- ASR score (coverage): mean **{sum(sims)/len(sims):.3f}**, min **{min(sims):.3f}**, max **{max(sims):.3f}**")
            lines.append(f"- ASR CER (coverage): mean **{sum(cers)/len(cers):.3f}**, min **{min(cers):.3f}**, max **{max(cers):.3f}**")
        if spks:
            lines.append(f"- Speaker cosine own ref: mean **{sum(spks)/len(spks):.3f}**, min **{min(spks):.3f}**, max **{max(spks):.3f}**")
        if top1 is not None and coverage_entries:
            lines.append(f"- Speaker retrieval among the 11 native refs: own ref top-1 in **{len(top1)}/{len(coverage_entries)}** outputs; mean top-1 margin **{sum(margins)/len(margins):.3f}**" if margins else f"- Speaker retrieval: own ref top-1 in **{len(top1)}/{len(coverage_entries)}** outputs")
        lines.append("")

    # Transcript details
    lines.append("## ASR transcript details")
    lines.append("")
    lines.append("| ID | Expected | ASR transcript (best model/source) | Score | Forced / auto language |")
    lines.append("| --- | --- | --- | ---: | --- |")
    for entry in results:
        sim, cer, kind = asr_best(entry)
        best = entry.get("asr_best", {})
        exp = entry.get("expected_text", "").replace("|", "\\|")
        got = (best.get("transcript") or "").replace("|", "\\|")
        forced_det = entry.get("asr_for_lang", {}).get("detected_language", "—")
        auto_det = entry.get("asr_auto", {}).get("detected_language", "—")
        lines.append(f"| {entry['id']} | {exp} | {got} | {fmt(sim, 3)} {kind} | {forced_det} / {auto_det} |")
    lines.append("")

    lines.append("## Limits")
    lines.append("")
    lines.append("- Rasa has no district/region labels; dialect and regional accent are **not graded** here. Use IndicVoices or Vaani slices for dialect tests.")
    lines.append("- Rasa has two voices per language; this pilot measures zero-shot cloning of a Rasa reference, not fine-tuned model quality.")
    lines.append("- Malayalam coverage and style outputs are graded with VoxForge's fine-tuned Malayalam ASR (`smcproject/vegam-whisper-medium-ml-int8`); all four transcribe exactly (script similarity 1.000, CER 0.000). Whisper `small` frequently mis-scripts or hallucinates on Malayalam and its raw runs are kept only as a negative comparison in `grade_report.json`.")
    lines.append("- Whisper `small` may write other low-resource languages in a different Indic script (and has no Odia code); `phon` is IAST phonetic similarity from forced or auto-detect transcripts, not native-script CER. ASR headline uses the higher of forced-language and auto-detect scores; both raw runs remain in `grade_report.json`.")
    lines.append("- Rasa has two voices per language; the Malayalam CONV/HAPPY/ANGER/SAD references are all the same Rasa female speaker profile. Cross-style speaker cosines (~0.77-0.89) mostly reflect that shared speaker, so they are not speaker-ID or style-classification evidence. For the other languages, own-reference cosine and 11-way retrieval are the cloning evidence.")
    lines.append("- Malayalam style retention is **mixed, not established**: output F0 median does not rank with references (Spearman 0.20), F0 spread tracks weakly (0.738 on only four points), RMS spread anti-tracks (-0.80), and output duration only varies 2.05-2.32 s. Exact transcript only proves intelligibility, not style quality.")
    lines.append("- Resemblyzer is an English-trained speaker encoder; cross-lingual cosine values are directional evidence, not a production speaker-verification score.")
    lines.append("- Style probe uses 4 Malayalam references and acoustic prosody; no trained emotion classifier or native listener panel was run.")
    lines.append("")

    text = "\n".join(lines) + "\n"
    out_path = OUT / "pilot_summary.md"
    out_path.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
