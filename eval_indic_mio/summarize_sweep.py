#!/usr/bin/env python3
"""Summarize Indic-Mio temperature & emotion-tag sweep vs IndicF5 base and t0.8 baseline."""
from __future__ import annotations

import argparse
import json
import pathlib
import numpy as np

EKMAN = {"HAPPY", "SAD", "ANGER", "DISGUST", "FEAR", "SURPRISE"}


def mean(vals):
    vals = [v for v in vals if v is not None]
    return round(float(np.mean(vals)), 4) if vals else None


def slice_metrics(rows: list[dict], label: str) -> dict:
    return {
        "label": label,
        "n": len(rows),
        "cer": mean([r["asr_cer"] for r in rows]),
        "char_sim": mean([r["asr_char_sim"] for r in rows]),
        "spk_cos_ref": mean([r["speaker_cos_gen_ref"] for r in rows]),
        "f0_sd_dev": mean([r["style_vs_ref"]["abs_f0_std_st"] for r in rows]),
        "f0_mean_dev": mean([r["style_vs_ref"]["abs_f0_mean_st"] for r in rows]),
        "energy_sd_dev": mean([r["style_vs_ref"]["abs_energy_std_db"] for r in rows]),
        "rate_rel_err": mean([r["style_vs_ref"]["rate_rel_err"] for r in rows]),
        "clipped": sum(1 for r in rows if (r["feat"]["clipped_samples"] or 0) > 0),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep-root", default="/content/indic-mio-sweep")
    ap.add_argument("--base-results", default="train/stage_ab_expanded_evidence/current_run/eval/grade_results.json")
    ap.add_argument("--t08-results", default="train/indic_mio_shootout/shootout_results.json")
    args = ap.parse_args()

    root = pathlib.Path(args.sweep_root)
    base_all = [r for r in json.loads(pathlib.Path(args.base_results).read_text(encoding="utf-8")) if r.get("model") == "base"]
    t08_all = json.loads(pathlib.Path(args.t08_results).read_text(encoding="utf-8"))

    arms = [
        ("t04_tagged", root / "t04_tagged" / "shootout_results.json"),
        ("t04_untagged_ekman", root / "t04_untagged_ekman" / "shootout_results.json"),
        ("greedy_ekman", root / "greedy_ekman" / "shootout_results.json"),
    ]
    loaded = {}
    for name, p in arms:
        if p.is_file():
            loaded[name] = json.loads(p.read_text(encoding="utf-8"))

    # Full 112-probe comparison (IndicF5 base vs t0.8 tagged vs t0.4 tagged)
    full_rows = [
        slice_metrics(base_all, "IndicF5 base (All 112)"),
        slice_metrics(t08_all, "Indic-Mio t0.8 tagged (All 112)"),
    ]
    if "t04_tagged" in loaded:
        full_rows.append(slice_metrics(loaded["t04_tagged"], "Indic-Mio t0.4 tagged (All 112)"))

    # 48 Ekman-style comparison (isolates emotion tags & decoding variance!)
    ek = lambda rs: [r for r in rs if r["kind"] == "style" and r["style"].strip().upper() in EKMAN]
    ekman_rows = [
        slice_metrics(ek(base_all), "IndicF5 base"),
        slice_metrics(ek(t08_all), "Indic-Mio t0.8 tagged"),
    ]
    for name, label in (
        ("t04_tagged", "Indic-Mio t0.4 tagged"),
        ("t04_untagged_ekman", "Indic-Mio t0.4 untagged"),
        ("greedy_ekman", "Indic-Mio greedy tagged"),
    ):
        if name in loaded:
            ekman_rows.append(slice_metrics(ek(loaded[name]), label))

    # Per-style Ekman CER table
    style_cer = {}
    for st in sorted(EKMAN):
        style_cer[st] = {
            "base": mean([r["asr_cer"] for r in ek(base_all) if r["style"] == st]),
            "t08_tagged": mean([r["asr_cer"] for r in ek(t08_all) if r["style"] == st]),
        }
        for name in ("t04_tagged", "t04_untagged_ekman", "greedy_ekman"):
            if name in loaded:
                style_cer[st][name] = mean([r["asr_cer"] for r in ek(loaded[name]) if r["style"] == st])

    # Load spot22 ASR if present
    spot_asr = None
    sp = root / "t04_tagged" / "spot22_asr.json"
    if sp.is_file():
        spot_asr = json.loads(sp.read_text(encoding="utf-8"))

    lines = [
        "# Indic-Mio Decoding & Emotion-Tag Sweep Report",
        "",
        "## Full 112-Probe Comparison",
        "",
        "| Model | n | CER ↓ | Char-Sim ↑ | Spk Cos ↑ | F0 SD dev ↓ | F0 Mean dev ↓ | Energy SD dev ↓ | Clipped |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in full_rows:
        lines.append(
            f"| {r['label']} | {r['n']} | `{r['cer']}` | `{r['char_sim']}` | `{r['spk_cos_ref']}` | "
            f"`{r['f0_sd_dev']}` | `{r['f0_mean_dev']}` | `{r['energy_sd_dev']}` | {r['clipped']} |"
        )
    lines += [
        "",
        "## 48 Ekman-Emotion Style Probes (Tag & Temperature Isolation)",
        "",
        "| Model | n | CER ↓ | Char-Sim ↑ | Spk Cos ↑ | F0 SD dev ↓ | F0 Mean dev ↓ | Energy SD dev ↓ | Clipped |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in ekman_rows:
        lines.append(
            f"| {r['label']} | {r['n']} | `{r['cer']}` | `{r['char_sim']}` | `{r['spk_cos_ref']}` | "
            f"`{r['f0_sd_dev']}` | `{r['f0_mean_dev']}` | `{r['energy_sd_dev']}` | {r['clipped']} |"
        )
    lines += ["", "## Per-Style Ekman CER (n=8 each)", ""]
    cols = ["base", "t08_tagged"] + [k for k in ("t04_tagged", "t04_untagged_ekman", "greedy_ekman") if k in loaded]
    lines.append("| Style | " + " | ".join(cols) + " |")
    lines.append("| --- | " + " | ".join("---:" for _ in cols) + " |")
    for st in sorted(EKMAN):
        lines.append("| " + st + " | " + " | ".join(f"`{style_cer[st].get(c)}`" for c in cols) + " |")

    if spot_asr:
        lines += [
            "",
            f"## 22-Language + English Directional ASR ({spot_asr['model']})",
            "",
            "| Code | Language | Status | CER ↓ | Char-Sim ↑ | Hypothesis |",
            "| :---: | --- | --- | ---: | ---: | --- |",
        ]
        for r in spot_asr["rows"]:
            hyp = (r.get("hypothesis") or "—").replace("|", "/")[:60]
            lines.append(
                f"| `{r['code']}` | {r['language']} | {r['status']} | "
                f"{r.get('cer', '—')} | {r.get('char_sim', '—')} | {hyp} |"
            )

    summary = {"full_112": full_rows, "ekman_48": ekman_rows, "per_style_cer": style_cer, "spot22_asr": spot_asr}
    (root / "sweep_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (root / "SWEEP_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
