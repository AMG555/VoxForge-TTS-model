#!/usr/bin/env python3
"""Build a blind A/B listening kit from already-generated probe WAVs.

Two modes are supported:

1. Direct two-arm comparison:
   --arm-a LABEL=DIR --arm-b LABEL=DIR

2. Selected-candidate comparison (e.g. Best-of-4 balanced selection):
   --arm-a LABEL=DIR --selection-json selection.json \
   --candidate LABEL=DIR [--candidate LABEL=DIR ...] --b-label NAME

In both modes A/B order is randomized deterministically per item. The public
manifest/HTML never contains model labels; labels live only in the private
answer key, which should be withheld until ratings are complete.

Reference audio is optional. When --refs-dir is not supplied (or a probe's
reference clip is absent), the kit still includes A/B and target text but
omits the reference player; listeners should skip speaker-similarity ratings
for those items.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import shutil
import sys
from collections import Counter
from typing import Any

RATING_FIELDS = [
    "item_id",
    "kind",
    "style_or_scenario",
    "gender",
    "target_text",
    "ref_transcript",
    "preferred (A/B/tie)",
    "naturalness_1to5_A",
    "naturalness_1to5_B",
    "speaker_similarity_1to5_A",
    "speaker_similarity_1to5_B",
    "emotion_style_match_1to5_A",
    "emotion_style_match_1to5_B",
    "intelligibility_1to5_A",
    "intelligibility_1to5_B",
    "notes",
]


def parse_label_dir(raw: str) -> tuple[str, pathlib.Path]:
    if "=" not in raw:
        raise argparse.ArgumentTypeError(f"expected LABEL=DIR, got {raw!r}")
    label, path = raw.split("=", 1)
    label = label.strip()
    path = path.strip()
    if not label or not path:
        raise argparse.ArgumentTypeError(f"expected LABEL=DIR, got {raw!r}")
    return label, pathlib.Path(path)


def is_valid_wav(path: pathlib.Path) -> bool:
    if not path.is_file():
        return False
    size = path.stat().st_size
    if size < 1000:
        return False
    try:
        with path.open("rb") as fh:
            head = fh.read(12)
    except OSError as exc:
        print(f"ERROR reading {path}: {exc}", file=sys.stderr)
        return False
    return head[:4] == b"RIFF" and head[8:12] == b"WAVE"


def copy_checked(src: pathlib.Path, dst: pathlib.Path, label: str) -> None:
    if not is_valid_wav(src):
        raise RuntimeError(f"invalid WAV for {label}: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    if dst.stat().st_size != src.stat().st_size:
        raise RuntimeError(f"short copy for {label}: {src} -> {dst}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probes", required=True, help="probes.json with 112 probe records")
    ap.add_argument("--arm-a", required=True, type=parse_label_dir, help="LABEL=DIR of <probe_id>.wav")
    b_group = ap.add_mutually_exclusive_group(required=True)
    b_group.add_argument("--arm-b", type=parse_label_dir, help="LABEL=DIR of <probe_id>.wav")
    b_group.add_argument("--selection-json", help="selection JSON mapping probe_id -> {selected: LABEL, ...}")
    ap.add_argument("--b-label", default="best_of_n_selected", help="B label for selection mode")
    ap.add_argument("--candidate", action="append", default=[], type=parse_label_dir, help="LABEL=DIR for selection mode")
    ap.add_argument("--refs-dir", help="optional directory of <probe_id>.wav reference clips")
    ap.add_argument("--target-real-dir", help="optional directory of <probe_id>.wav target real clips")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--title", default="VoxForge Malayalam blind A/B listening sheet")
    ap.add_argument("--salt", default="voxforge-ml-ab-v1")
    ap.add_argument("--only-changed", action="store_true",
                    help="selection mode only: skip probes whose selected candidate label equals --arm-a label")
    ap.add_argument("--force", action="store_true", help="allow writing into a non-empty output directory")
    args = ap.parse_args()

    probes_path = pathlib.Path(args.probes)
    probes = json.loads(probes_path.read_text(encoding="utf-8"))
    if not isinstance(probes, list) or not probes:
        raise SystemExit(f"ERROR: probes file is empty or not a list: {probes_path}")

    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    existing = [p for p in out.iterdir() if p.name != ".gitignore"]
    if existing and not args.force:
        raise SystemExit(f"ERROR: output dir not empty (use --force): {out}")

    a_label, a_dir = args.arm_a
    candidate_dirs: dict[str, pathlib.Path] = {}
    selection: dict[str, Any] | None = None
    if args.selection_json:
        for label, path in args.candidate:
            candidate_dirs[label] = path
        sel_path = pathlib.Path(args.selection_json)
        selection = json.loads(sel_path.read_text(encoding="utf-8"))
        if not isinstance(selection, dict):
            raise SystemExit(f"ERROR: selection JSON must be a mapping: {sel_path}")
        b_label = args.b_label
        b_dir = None
    else:
        if args.candidate:
            raise SystemExit("ERROR: --candidate only valid with --selection-json")
        b_label, b_dir = args.arm_b
        if a_label == b_label:
            raise SystemExit("ERROR: --arm-a and --arm-b labels must differ")

    if selection is not None and a_label == b_label:
        raise SystemExit("ERROR: --arm-a label and --b-label must differ")

    ab = out
    wav_dir = ab / "wav"
    refs_dir = ab / "refs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    key: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, str]] = []
    skipped: Counter[str] = Counter()
    skip_details: list[dict[str, str]] = []
    selected_counts: Counter[str] = Counter()
    refs_available = 0
    target_real_available = 0

    for probe in probes:
        pid = str(probe["id"])
        a_src = a_dir / f"{pid}.wav"
        if not is_valid_wav(a_src):
            skipped["missing_arm_a_audio"] += 1
            skip_details.append({"item_id": pid, "reason": "missing_arm_a_audio"})
            continue

        selected_candidate: str | None = None
        if selection is not None:
            entry = selection.get(pid)
            if not isinstance(entry, dict) or "selected" not in entry:
                skipped["missing_selection_entry"] += 1
                skip_details.append({"item_id": pid, "reason": "missing_selection_entry"})
                continue
            selected_candidate = str(entry["selected"])
            if args.only_changed and selected_candidate == a_label:
                skipped["selected_equals_arm_a"] += 1
                skip_details.append({"item_id": pid, "reason": "selected_equals_arm_a"})
                continue
            selected_counts[selected_candidate] += 1
            b_path = candidate_dirs.get(selected_candidate)
            if b_path is None:
                skipped["selected_candidate_audio_not_local"] += 1
                skip_details.append({"item_id": pid, "reason": f"no_audio_dir_for_selected:{selected_candidate}"})
                continue
            b_src = b_path / f"{pid}.wav"
            b_tag = f"{b_label}"
        else:
            assert b_dir is not None
            b_src = b_dir / f"{pid}.wav"
            b_tag = b_label

        if not is_valid_wav(b_src):
            reason = "missing_selected_audio" if selection is not None else "missing_arm_b_audio"
            skipped[reason] += 1
            skip_details.append({"item_id": pid, "reason": reason})
            continue

        digest = hashlib.sha256(f"{args.salt}::{pid}".encode("utf-8")).digest()
        swap = bool(digest[0] & 1)
        tags = {a_label: a_src, b_label: b_src}
        if swap:
            tag_a, tag_b = b_label, a_label
        else:
            tag_a, tag_b = a_label, b_label
        wa = wav_dir / f"{pid}__A.wav"
        wb = wav_dir / f"{pid}__B.wav"
        copy_checked(tags[tag_a], wa, f"{pid}:{tag_a}")
        copy_checked(tags[tag_b], wb, f"{pid}:{tag_b}")

        ref_rel: str | None = None
        if args.refs_dir:
            ref_src = pathlib.Path(args.refs_dir) / f"{pid}.wav"
            if is_valid_wav(ref_src):
                ref_dst = refs_dir / f"{pid}__ref.wav"
                copy_checked(ref_src, ref_dst, f"{pid}:ref")
                ref_rel = ref_dst.relative_to(ab).as_posix()
                refs_available += 1
        target_rel: str | None = None
        if args.target_real_dir:
            tgt_src = pathlib.Path(args.target_real_dir) / f"{pid}.wav"
            if is_valid_wav(tgt_src):
                tgt_dst = refs_dir / f"{pid}__target_real.wav"
                copy_checked(tgt_src, tgt_dst, f"{pid}:target_real")
                target_rel = tgt_dst.relative_to(ab).as_posix()
                target_real_available += 1

        manifest.append({
            "item_id": pid,
            "kind": probe.get("kind"),
            "style_or_scenario": probe.get("style"),
            "gender": probe.get("gender"),
            "target_text": probe.get("target_text"),
            "ref_transcript": probe.get("ref_text"),
            "wav_A": wa.relative_to(ab).as_posix(),
            "wav_B": wb.relative_to(ab).as_posix(),
            "ref_wav": ref_rel,
            "target_real_wav": target_rel,
        })
        key_entry: dict[str, Any] = {"A": tag_a, "B": tag_b, "salt": args.salt}
        if selected_candidate is not None:
            key_entry["selected_candidate"] = selected_candidate
        key[pid] = key_entry
        rows.append({
            "item_id": pid,
            "kind": str(probe.get("kind", "")),
            "style_or_scenario": str(probe.get("style", "")),
            "gender": str(probe.get("gender", "")),
            "target_text": str(probe.get("target_text", "")),
            "ref_transcript": str(probe.get("ref_text", "")),
            "preferred (A/B/tie)": "",
            "naturalness_1to5_A": "",
            "naturalness_1to5_B": "",
            "speaker_similarity_1to5_A": "",
            "speaker_similarity_1to5_B": "",
            "emotion_style_match_1to5_A": "",
            "emotion_style_match_1to5_B": "",
            "intelligibility_1to5_A": "",
            "intelligibility_1to5_B": "",
            "notes": "",
        })

    if not manifest:
        raise SystemExit("ERROR: no items built; check probe ids and audio directories")

    (ab / "ab_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (ab / "ab_answer_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (ab / "ab_rating_sheet.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=RATING_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    has_ref = refs_available > 0
    html: list[str] = [
        "<!doctype html><html><head><meta charset=\"utf-8\">",
        f"<title>{args.title}</title>",
        "<style>body{font-family:system-ui,sans-serif;max-width:900px;margin:24px auto;padding:0 16px} "
        ".card{border:1px solid #ddd;border-radius:8px;padding:12px;margin:12px 0} "
        "audio{width:100%;margin:4px 0} .meta{font-size:13px;color:#444} "
        ".ab{display:flex;align-items:center;gap:10px} .ab b{font-size:18px;min-width:18px} "
        ".ab audio{flex:1} "
        ".text{font-size:16px;margin:6px 0} .note{background:#f6f6f6;padding:10px;border-radius:6px}</style></head><body>",
        f"<h1>{args.title}</h1>",
        f"<p class='note'>Items: <b>{len(manifest)}</b> ({sum(1 for x in manifest if x['kind'] == 'clone')} clone, "
        f"{sum(1 for x in manifest if x['kind'] == 'style')} style). A/B order is randomized per item; "
        "answer key is withheld until ratings are complete. Fill <code>ab_rating_sheet.csv</code> "
        "(use 1–5 scores; leave speaker-similarity blank if no reference clip is shown).</p>",
        "<p class='note'>Audio files are local-only in this repo (not redistributed); if players are silent, "
        "regenerate the WAVs with <code>eval_indic_mio/make_ab_sheet.py</code> (see "
        "<code>train/indic_mio_lora/listening/README.md</code>).</p>",
    ]
    if not has_ref:
        html.append("<p class='note'>No reference or target-real clips were supplied for this kit; judge naturalness, "
                    "emotion/style match and intelligibility from A/B only.</p>")
    for idx, it in enumerate(manifest, start=1):
        html.append("<div class='card'>")
        html.append(f"<div class='meta'>Item {idx}/{len(manifest)} · {it['item_id']} · {it['kind']} · {it['style_or_scenario']} · {it['gender']}</div>")
        html.append(f"<div class='text'>{it['target_text']}</div>")
        if it.get("ref_transcript"):
            html.append(f"<div class='meta'>Reference transcript: {it['ref_transcript']}</div>")
        if it.get("ref_wav"):
            html.append(f"<div class='meta'>Reference audio</div><audio controls preload='none' src='{it['ref_wav']}'></audio>")
        if it.get("target_real_wav"):
            html.append(f"<div class='meta'>Target real audio</div><audio controls preload='none' src='{it['target_real_wav']}'></audio>")
        html.append(f"<div class='ab'><b>A</b><audio controls preload='none' src='{it['wav_A']}'></audio></div>")
        html.append(f"<div class='ab'><b>B</b><audio controls preload='none' src='{it['wav_B']}'></audio></div>")
        html.append("</div>")
    html.append("</body></html>")
    (ab / "ab_listen.html").write_text("\n".join(html), encoding="utf-8")

    report = {
        "probes_path": str(probes_path),
        "total_probes": len(probes),
        "items_built": len(manifest),
        "clone_items": sum(1 for x in manifest if x["kind"] == "clone"),
        "style_items": sum(1 for x in manifest if x["kind"] == "style"),
        "arm_a_label": a_label,
        "arm_b_label": b_label,
        "mode": "selection" if selection is not None else "direct",
        "selection_entries_by_candidate": dict(selected_counts) if selection is not None else {},
        "refs_available": refs_available,
        "target_real_available": target_real_available,
        "skipped": dict(skipped),
        "skip_details": skip_details,
        "out_dir": str(ab),
        "salt": args.salt,
        "has_reference_audio": has_ref,
    }
    (ab / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
