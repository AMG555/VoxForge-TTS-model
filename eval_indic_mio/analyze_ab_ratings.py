#!/usr/bin/env python3
"""Analyze a completed blind A/B rating sheet against its private answer key.

Reads <ab-dir>/ab_rating_sheet.csv and <ab-dir>/ab_answer_key.json, maps A/B
scores to model tags, and writes a Markdown (+ optional JSON) summary.
Rows with blank ratings are skipped and reported, never silently treated as 0.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import random
import statistics
from collections import Counter, defaultdict
from typing import Any

METRICS = [
    "naturalness_1to5",
    "speaker_similarity_1to5",
    "emotion_style_match_1to5",
    "intelligibility_1to5",
]
PREF_FIELD = "preferred (A/B/tie)"
SEED = 20261225
N_BOOT = 5000


def parse_score(raw: str, field: str, item_id: str) -> float | None:
    text = (raw or "").strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError as exc:
        raise SystemExit(f"ERROR: item {item_id} field {field} is not numeric: {raw!r}") from exc
    if not 1.0 <= value <= 5.0:
        raise SystemExit(f"ERROR: item {item_id} field {field} outside 1..5: {value}")
    return value


def parse_pref(raw: str, item_id: str) -> str | None:
    text = (raw or "").strip().upper()
    if not text:
        return None
    aliases = {"A": "A", "B": "B", "TIE": "tie", "T": "tie", "SAME": "tie"}
    if text not in aliases:
        raise SystemExit(f"ERROR: item {item_id} preferred must be A/B/tie, got {raw!r}")
    return aliases[text]


def boot_ci(values: list[float]) -> tuple[float, float] | None:
    if len(values) < 2:
        return None
    rng = random.Random(SEED)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(N_BOOT))
    return means[int(0.025 * N_BOOT)], means[int(0.975 * N_BOOT) - 1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ab-dir", required=True)
    ap.add_argument("--out", help="optional Markdown output path (default: stdout)")
    ap.add_argument("--json-out", help="optional JSON summary path")
    args = ap.parse_args()
    d = pathlib.Path(args.ab_dir)
    key_path = d / "ab_answer_key.json"
    sheet_path = d / "ab_rating_sheet.csv"
    if not key_path.is_file() or not sheet_path.is_file():
        raise SystemExit(f"ERROR: missing answer key or rating sheet in {d}")
    key = json.loads(key_path.read_text(encoding="utf-8"))
    with sheet_path.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit("ERROR: rating sheet has no rows")

    tags = sorted({t for entry in key.values() for t in (entry["A"], entry["B"])})
    if len(tags) != 2:
        raise SystemExit(f"ERROR: expected exactly 2 tags in answer key, got {tags}")
    tag1, tag2 = tags

    # Per-row derived scores by tag and preference winner.
    per_tag: dict[str, dict[str, list[float]]] = {t: {m: [] for m in METRICS} for t in tags}
    per_kind_tag: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(lambda: {t: {m: [] for m in METRICS} for t in tags})
    pref_counts: Counter[str] = Counter()
    pref_by_kind: dict[str, Counter[str]] = defaultdict(Counter)
    paired: dict[str, list[float]] = {m: [] for m in METRICS}
    completed = 0
    rows_with_scores = 0
    notes_count = 0
    missing_key: list[str] = []
    seen: set[str] = set()
    for row in rows:
        item_id = (row.get("item_id") or "").strip()
        if not item_id:
            continue
        if item_id in seen:
            raise SystemExit(f"ERROR: duplicate item_id in rating sheet: {item_id}")
        seen.add(item_id)
        if item_id not in key:
            missing_key.append(item_id)
            continue
        entry = key[item_id]
        kind = (row.get("kind") or "unknown").strip() or "unknown"
        if (row.get("notes") or "").strip():
            notes_count += 1
        scores: dict[str, float | None] = {}
        any_rating = False
        for m in METRICS:
            a = parse_score(row.get(f"{m}_A", ""), f"{m}_A", item_id)
            b = parse_score(row.get(f"{m}_B", ""), f"{m}_B", item_id)
            scores[m] = None
            if a is not None:
                per_tag[entry["A"]][m].append(a)
                per_kind_tag[kind][entry["A"]][m].append(a)
                any_rating = True
            if b is not None:
                per_tag[entry["B"]][m].append(b)
                per_kind_tag[kind][entry["B"]][m].append(b)
                any_rating = True
            if a is not None and b is not None:
                # Pairwise difference tag1 - tag2.
                if entry["A"] == tag1:
                    paired[m].append(a - b)
                else:
                    paired[m].append(b - a)
        if any_rating:
            rows_with_scores += 1
        pref = parse_pref(row.get(PREF_FIELD, ""), item_id)
        if pref is not None:
            if pref == "tie":
                pref_counts["tie"] += 1
                pref_by_kind[kind]["tie"] += 1
            else:
                winner = entry[pref]
                pref_counts[winner] += 1
                pref_by_kind[kind][winner] += 1
        if any_rating or pref is not None:
            completed += 1

    if missing_key:
        print(f"WARNING: {len(missing_key)} sheet item_ids absent from answer key (ignored): {missing_key[:5]}", flush=True)
    if completed == 0:
        raise SystemExit("ERROR: no rated or preferred rows found; fill ab_rating_sheet.csv first")

    def fmt(x: float | None, nd: int = 3) -> str:
        return "n/a" if x is None else f"{x:.{nd}f}"

    lines: list[str] = ["# Blind A/B Listening Analysis", ""]
    lines.append(f"- Sheet: `{sheet_path}`")
    lines.append(f"- Tags: `{tag1}` vs `{tag2}` (meanings in private answer key)")
    lines.append(f"- Rows: {len(rows)} total, {completed} with >=1 rating/preference, {rows_with_scores} with numeric scores")
    lines.append(f"- Rows with notes: {notes_count}; unknown item_ids ignored: {len(missing_key)}")
    lines.append("")
    lines.append("## Tag-level mean scores (1-5, higher is better)")
    lines.append("")
    lines.append("| Metric | " + " | ".join(f"`{t}` mean (n)" for t in tags) + " | Δ (`" + tag1 + "` − `" + tag2 + "`) [95% CI] |")
    lines.append("| --- | " + " | ".join("---:" for _ in tags) + " | --- |")
    for m in METRICS:
        cells = []
        for t in tags:
            vals = per_tag[t][m]
            cells.append(f"{fmt(statistics.mean(vals) if vals else None)} ({len(vals)})")
        diffs = paired[m]
        delta = fmt(statistics.mean(diffs) if diffs else None)
        ci = boot_ci(diffs)
        ci_text = "n/a" if ci is None else f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"
        lines.append(f"| `{m}` | " + " | ".join(cells) + f" | {delta} {ci_text} (n={len(diffs)}) |")
    lines.append("")
    lines.append("## Preference counts")
    lines.append("")
    lines.append("| Item | Count |")
    lines.append("| --- | ---: |")
    for label in [tag1, tag2, "tie"]:
        lines.append(f"| `{label}` | {pref_counts[label]} |")
    total_pref = sum(pref_counts.values())
    lines.append(f"| **Total preferences** | **{total_pref}** |")
    if total_pref:
        decided = pref_counts[tag1] + pref_counts[tag2]
        lines.append("")
        lines.append(f"Decided win rate (ties excluded): `{tag1}` {pref_counts[tag1]}/{decided} = "
                     f"{pref_counts[tag1] / decided:.1%}; `{tag2}` {pref_counts[tag2]}/{decided} = {pref_counts[tag2] / decided:.1%}.")
    lines.append("")
    lines.append("## Preference breakdown by kind")
    lines.append("")
    lines.append("| Kind | " + " | ".join(f"`{t}`" for t in [tag1, tag2, "tie"]) + " |")
    lines.append("| --- | " + " | ".join("---:" for _ in range(3)) + " |")
    for kind in sorted(pref_by_kind):
        c = pref_by_kind[kind]
        lines.append(f"| {kind} | " + " | ".join(str(c[x]) for x in [tag1, tag2, "tie"]) + " |")
    lines.append("")
    lines.append("## Naturalness breakdown by kind")
    lines.append("")
    lines.append("| Kind | " + " | ".join(f"`{t}` naturalness mean (n)" for t in tags) + " |")
    lines.append("| --- | " + " | ".join("---:" for _ in tags) + " |")
    for kind in sorted(per_kind_tag):
        cells = []
        for t in tags:
            vals = per_kind_tag[kind][t]["naturalness_1to5"]
            cells.append(f"{fmt(statistics.mean(vals) if vals else None)} ({len(vals)})")
        lines.append(f"| {kind} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Bootstrap CIs use paired complete-case rows (both A and B rated for that metric), "
                 f"{N_BOOT} resamples, seed {SEED}. Blank ratings are skipped, not imputed.")
    lines.append("")

    report = "\n".join(lines)
    if args.out:
        out = pathlib.Path(args.out)
        out.write_text(report, encoding="utf-8")
        print(f"wrote {out}")
    else:
        print(report)
    if args.json_out:
        payload: dict[str, Any] = {
            "tags": tags,
            "rows_total": len(rows),
            "rows_rated": rows_with_scores,
            "rows_completed": completed,
            "unknown_item_ids": missing_key,
            "preference_counts": {k: pref_counts.get(k, 0) for k in [tag1, tag2, "tie"]},
            "tag_metrics": {
                t: {m: {"n": len(per_tag[t][m]), "mean": statistics.mean(per_tag[t][m]) if per_tag[t][m] else None}
                    for m in METRICS}
                for t in tags
            },
            "paired_delta_tag1_minus_tag2": {
                m: {
                    "n": len(paired[m]),
                    "mean": statistics.mean(paired[m]) if paired[m] else None,
                    "ci95": boot_ci(paired[m]),
                }
                for m in METRICS
            },
        }
        pathlib.Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
