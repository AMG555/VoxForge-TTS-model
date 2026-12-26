#!/usr/bin/env python3
"""Build the bounded, multi-language IndicF5 fine-tune v2 train + dev data.

Reads ONLY bounded slices of gated parquet shards (pinned revisions):
  * Stage A: IndicVoices-R train shards (default ml, hi, ta, te, bn), 0.8-10 s,
    snr >= 10, cer <= 0.2 when present, <= 4 clips/speaker, target ~18 h total
    and >= 500 speakers. ~5% of rows move to a speaker-disjoint dev split
    (>= 30 speakers, each with >= 2 distinct-text clips so dev clone probes
    can be built).
  * Stage B: Rasa train shards across all 11 IndicF5 languages, 10 styles x
    2 genders per language, 8 clips per group; Stage B is hard-capped at
    <= 15% of Stage B+Stage A training clip views. Dev gets one probe pair
    (2 clips) per selected group (44 groups by default, text-disjoint from
    training rows).

Every train/dev row is excluded against the frozen v2 eval texts, all v1
eval/train text hashes, frozen/v1 clone speaker IDs (Stage A), and frozen clip
IDs. Nothing is committed to git; WAVs stay in the output directory.

Output directory layout:
  <out>/wavs/                      24 kHz mono PCM16 WAVs
  <out>/raw_train/metadata.jsonl   pre-F5 raw train rows
  <out>/raw_dev/metadata.jsonl     pre-F5 raw dev rows
  <out>/train/{raw,duration.json,metadata.jsonl,stats.json}  F5-ready train set
  <out>/dev/metadata.jsonl         dev rows
  <out>/dev/dev_probes.json        balanced dev probes for checkpoint selection
  <out>/dev/dev_probes.summary.json
  <out>/exclusions_metadata.jsonl  second-line exclusion file passed to prepare_dataset.py
  <out>/data_disjointness_report.json
  <out>/manifest.json              config, counts, hashes, audits
  <out>/SHA256SUMS

Run on CPU (Colab session 1 start or local):
  python train/build_v2_data.py \
      --eval-dir /content/voxforge-v2/eval_frozen \
      --frozen-config train/v2_eval_frozen_config.json \
      --out /content/voxforge-v2/data_v2

No network / token needed for the synthetic self-test:
  python train/build_v2_data.py --self-test
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import pathlib
import random
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from v2_common import (  # noqa: E402
    GENDERS,
    LANG_BY_CODE,
    STYLES,
    as_float,
    atomic_write_json,
    atomic_write_text,
    canonical_sha256,
    get_token,
    load_eval_exclusions,
    load_json,
    load_jsonl,
    load_slice_manifest,
    log,
    norm_text,
    old_exclusions,
    sha256_file,
    text_hash,
    verify_eval_freeze,
    write_jsonl,
    write_wav_from_bytes,
)
from v2_grade_common import script_matches_expected  # noqa: E402
from v2_dev_eval import (  # noqa: E402
    DEV_PROBE_DEFAULT_MAX_CLONE,
    DEV_PROBE_DEFAULT_MAX_STYLE,
    build_dev_probes,
)
from freeze_v2_eval import ShardFetcher, read_audio_rows, read_table_rows  # noqa: E402

DEFAULT_STAGE_A_LANGS = ["ml", "hi", "ta", "te", "bn"]
DEFAULT_STAGE_B_LANGS = ["as", "bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"]
DEFAULT_OLD_PROBES = str(HERE / "stage_ab_expanded_evidence" / "current_run" / "eval" / "probes.json")
DEFAULT_OLD_HASHES = str(HERE / "stage_ab_expanded_evidence" / "current_run" / "eval" / "train_text_hashes.json")
DEFAULT_MANIFEST = str(HERE / "slice_manifest.json")
DEFAULT_PREPARE_SCRIPT = str(HERE / "prepare_dataset.py")

DEFAULTS: dict[str, Any] = {
    "stage_a_target_hours": 18.0,
    "stage_a_min_hours": 12.0,
    "stage_a_max_hours": 20.0,
    "stage_a_min_speakers": 500,
    "stage_a_max_per_speaker": 4,
    "stage_a_shards_per_lang": 4,
    "stage_a_min_duration": 0.8,
    "stage_a_max_duration": 10.0,
    "stage_a_min_snr": 10.0,
    "stage_a_max_cer": 0.2,
    "stage_b_per_group": 8,
    "stage_b_spares": 2,
    "stage_b_max_shards_per_gender": 4,
    "stage_b_max_share": 0.15,
    "stage_b_dev_probes": 44,
    "stage_b_min_duration": 1.95,
    "stage_b_max_duration": 8.05,
    "dev_fraction": 0.05,
    "dev_min_speakers": 30,
    "dev_max_clone_probes": DEV_PROBE_DEFAULT_MAX_CLONE,
    "dev_max_style_probes": DEV_PROBE_DEFAULT_MAX_STYLE,
    "total_max_hours": 25.0,
    "seed": 20261226,
}


def normalize_gender(value: Any) -> str:
    s = str(value or "").strip().lower()
    if s in {"female", "f", "woman"}:
        return "Female"
    if s in {"male", "m", "man"}:
        return "Male"
    return ""


# --------------------------------------------------------------------------- #
# Candidate normalization (pure, unit-tested via --self-test)
# --------------------------------------------------------------------------- #


def normalize_stage_a_candidate(
    row: dict[str, Any],
    row_index: int,
    *,
    code: str,
    shard_rel: str,
    config_name: str,
    excluded_text_hashes: set[str],
    forbidden_speakers: set[str],
    eval_clip_ids: set[str],
    old_clip_hints: set[str],
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    text = norm_text(row.get("text"))
    if len(text) < 5 or len(text) > 1000:
        return None
    if script_matches_expected(text, code) is not True:
        return None
    th = text_hash(text)
    if th in excluded_text_hashes:
        return None
    spk = str(row.get("speaker_id") or row.get("speakerID") or "").strip()
    if not spk or spk in forbidden_speakers:
        return None
    clip_id = f"indicvoices_r:{shard_rel}:{row_index}"
    if clip_id in eval_clip_ids or clip_id in old_clip_hints:
        return None
    dur = as_float(row.get("duration"))
    if dur is not None and not (args.stage_a_min_duration - 0.05 <= dur <= args.stage_a_max_duration + 0.05):
        return None
    snr = as_float(row.get("snr"))
    if args.stage_a_min_snr is not None and snr is not None and snr < args.stage_a_min_snr:
        return None
    cer = as_float(row.get("cer"))
    if args.stage_a_max_cer is not None and cer is not None and cer > args.stage_a_max_cer:
        return None
    style = str(row.get("scenario") or row.get("task_name") or "Read").strip() or "Read"
    return {
        "source_stage": "stage_a",
        "source_dataset": "ai4bharat/indicvoices_r",
        "source_config": config_name,
        "source_split": "train",
        "source_shard": shard_rel,
        "source_row_index": int(row_index),
        "clip_id": clip_id,
        "language": code,
        "language_name": config_name,
        "speaker_id": spk,
        "speaker_id_proxy": False,
        "gender": normalize_gender(row.get("gender")),
        "style": style,
        "scenario": str(row.get("scenario") or ""),
        "district": str(row.get("district") or ""),
        "state": str(row.get("state") or ""),
        "snr": snr,
        "cer": cer,
        "text": text,
        "text_sha256": th,
        "duration_meta": dur,
        "_duration_hint": dur if dur is not None else 3.0,
    }


def normalize_rasa_candidate(
    row: dict[str, Any],
    row_index: int,
    *,
    code: str,
    shard_rel: str,
    excluded_text_hashes: set[str],
    eval_clip_ids: set[str],
    old_clip_hints: set[str],
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    text = norm_text(row.get("text"))
    if len(text) < 5 or len(text) > 1000:
        return None
    if script_matches_expected(text, code) is not True:
        return None
    th = text_hash(text)
    if th in excluded_text_hashes:
        return None
    style = str(row.get("style") or "").strip().upper()
    if style not in STYLES:
        return None
    gender = normalize_gender(row.get("gender"))
    if gender not in GENDERS:
        return None
    dur = as_float(row.get("duration"))
    if dur is None or not (args.stage_b_min_duration <= dur <= args.stage_b_max_duration):
        return None
    clip_id = f"rasa:{shard_rel}:{row_index}"
    if clip_id in eval_clip_ids or clip_id in old_clip_hints:
        return None
    return {
        "source_stage": "stage_b",
        "source_dataset": "ai4bharat/Rasa",
        "source_config": LANG_BY_CODE[code]["config"],
        "source_split": "train",
        "source_shard": shard_rel,
        "source_row_index": int(row_index),
        "clip_id": clip_id,
        "language": code,
        "language_name": LANG_BY_CODE[code]["name"],
        "speaker_id": f"rasa_{code}_{gender.lower()}",
        "speaker_id_proxy": True,
        "gender": gender,
        "style": style,
        "scenario": "",
        "district": "",
        "state": "",
        "snr": None,
        "cer": None,
        "filename": str(row.get("filename") or ""),
        "text": text,
        "text_sha256": th,
        "duration_meta": dur,
        "_duration_hint": dur,
    }


# --------------------------------------------------------------------------- #
# Selection / split / cap logic (pure; self-tested)
# --------------------------------------------------------------------------- #


def select_stage_a_candidates(
    candidates: list[dict[str, Any]],
    *,
    target_seconds: float,
    max_per_speaker: int,
    seed: int,
    used_text_hashes: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Deterministic speaker round-robin selection up to target_seconds (with a small overshoot)."""
    rng = random.Random(seed)
    ordered_cands = sorted(candidates, key=lambda c: (str(c.get("source_shard", "")), int(c.get("source_row_index", 0)), str(c.get("clip_id", ""))))
    rng.shuffle(ordered_cands)
    seen = set(used_text_hashes or set())
    by_spk: dict[str, list[dict[str, Any]]] = {}
    for c in ordered_cands:
        th = c["text_sha256"]
        if th in seen:
            continue
        spk = c["speaker_id"]
        lst = by_spk.setdefault(spk, [])
        # Unique transcripts inside a speaker before round-robin pairing.
        if any(x["text_sha256"] == th for x in lst):
            continue
        seen.add(th)
        lst.append(c)
    spk_order = list(by_spk)
    selected: list[dict[str, Any]] = []
    total = 0.0
    for rnd in range(max_per_speaker):
        progressed = False
        for spk in spk_order:
            if len(by_spk[spk]) > rnd and total < target_seconds:
                c = by_spk[spk][rnd]
                selected.append(c)
                total += float(c.get("_duration_hint") or 3.0)
                progressed = True
        if not progressed or total >= target_seconds:
            break
    return selected


def split_stage_a_dev(
    rows: list[dict[str, Any]],
    *,
    dev_fraction: float,
    dev_min_speakers: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Speaker-disjoint ~5% dev split; each dev speaker has >= 2 distinct-text clips."""
    by_spk: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_spk[str(r["speaker_id"])].append(r)
    langs = sorted({str(r["language"]) for r in rows})
    eligible_by_lang: dict[str, list[str]] = {}
    for li, lang in enumerate(langs):
        rng = random.Random(f"{seed}:dev:{lang}")
        spks = sorted(s for s, items in by_spk.items() if items[0]["language"] == lang and len({x["text_sha256"] for x in items}) >= 2)
        rng.shuffle(spks)
        eligible_by_lang[lang] = spks
    dev_spk: set[str] = set()
    for lang in langs:
        lang_rows = [r for r in rows if r["language"] == lang]
        target_rows = max(1, int(round(dev_fraction * len(lang_rows))))
        cur = 0
        for spk in eligible_by_lang[lang]:
            if cur >= target_rows:
                break
            dev_spk.add(spk)
            cur += len(by_spk[spk])
    if len(dev_spk) < dev_min_speakers:
        # Round-robin add eligible speakers across languages until the floor is met.
        rr_rng = random.Random(f"{seed}:dev:min")
        queues = {lang: list(eligible_by_lang[lang]) for lang in langs}
        for q in queues.values():
            rr_rng.shuffle(q)
        while len(dev_spk) < dev_min_speakers and any(queues[l] for l in langs):
            for lang in langs:
                while queues[lang] and queues[lang][0] in dev_spk:
                    queues[lang].pop(0)
                if queues[lang] and len(dev_spk) < dev_min_speakers:
                    dev_spk.add(queues[lang].pop(0))
    all_eligible = {s for spks in eligible_by_lang.values() for s in spks}
    if len(dev_spk) < dev_min_speakers:
        raise RuntimeError(
            f"cannot reach dev_min_speakers={dev_min_speakers}: only {len(all_eligible)} eligible speakers "
            "(speakers need >= 2 distinct-text clips)"
        )
    train = [r for r in rows if r["speaker_id"] not in dev_spk]
    dev = [r for r in rows if r["speaker_id"] in dev_spk]
    if not train or not dev:
        raise RuntimeError(f"empty Stage A split: train={len(train)} dev={len(dev)}")
    summary = {
        "stage_a_rows": len(rows),
        "train_rows": len(train),
        "dev_rows": len(dev),
        "dev_fraction_actual": round(len(dev) / len(rows), 4),
        "dev_speakers": len(dev_spk),
        "dev_speakers_by_language": dict(Counter(str(r["language"]) for r in dev)),
        "train_speakers": len({r["speaker_id"] for r in train}),
        "dev_speakers_total": len(dev_spk),
    }
    return train, dev, summary


def enforce_stage_b_share(
    a_train: list[dict[str, Any]],
    b_train: list[dict[str, Any]],
    max_share: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Trim Stage B train rows round-robin across groups so B/(A+B) <= max_share."""
    if not (0.0 < max_share < 1.0):
        raise ValueError("max_share must be in (0, 1)")
    a_n, b_n = len(a_train), len(b_train)
    if b_n == 0:
        return b_train, [], {"max_share": max_share, "trimmed": 0, "before": 0, "after": 0, "share_before": 0.0, "share_after": 0.0}
    share_before = b_n / (a_n + b_n)
    max_b = int(math.floor(a_n * max_share / (1.0 - max_share)))
    if b_n <= max_b:
        return b_train, [], {
            "max_share": max_share,
            "trimmed": 0,
            "before": b_n,
            "after": b_n,
            "share_before": round(share_before, 4),
            "share_after": round(share_before, 4),
        }
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in b_train:
        groups[(str(r["language"]), str(r["style"]), str(r["gender"]))].append(r)
    keys = sorted(groups)
    for k in keys:
        groups[k].sort(key=lambda r: str(r["clip_id"]))
    removed: list[dict[str, Any]] = []
    # Drop from the end of each group's list, round-robin across groups, never below 1.
    while b_n > max_b:
        progressed = False
        for k in keys:
            if b_n <= max_b:
                break
            if len(groups[k]) > 1:
                removed.append(groups[k].pop())
                b_n -= 1
                progressed = True
        if not progressed:
            break
    kept = [r for k in keys for r in groups[k]]
    share_after = len(kept) / (a_n + len(kept)) if (a_n + len(kept)) else 0.0
    return kept, removed, {
        "max_share": max_share,
        "trimmed": len(removed),
        "before": len(b_train),
        "after": len(kept),
        "share_before": round(share_before, 4),
        "share_after": round(share_after, 4),
        "max_b_allowed": max_b,
    }


def dev_group_keys_for_lang(lang_index: int, n_dev: int) -> list[tuple[str, str]]:
    """Deterministic, balanced (style, gender) dev groups for one language."""
    keys = [(style, gender) for style in STYLES for gender in GENDERS]  # 20 groups, alternating F/M
    if n_dev <= 0:
        return []
    if n_dev > len(keys):
        raise ValueError(f"cannot pick {n_dev} dev groups from {len(keys)}")
    step = max(1, len(keys) // n_dev)
    if len(keys) % n_dev == 0:
        idxs = [(lang_index + i * step) % len(keys) for i in range(n_dev)]
    else:
        idxs = [round(i * len(keys) / n_dev) for i in range(n_dev)]
        shift = lang_index % len(keys)
        idxs = [(x + shift) % len(keys) for x in idxs]
    # Deduplicate while preserving order (defensive for odd shifts).
    seen: set[int] = set()
    out: list[tuple[str, str]] = []
    for i in idxs:
        if i not in seen:
            seen.add(i)
            out.append(keys[i])
    return out


def dev_probe_allocations(n_langs: int, total_probes: int) -> list[int]:
    base = total_probes // n_langs
    rem = total_probes % n_langs
    return [base + (1 if i < rem else 0) for i in range(n_langs)]


# --------------------------------------------------------------------------- #
# Stats / audits
# --------------------------------------------------------------------------- #


def stage_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def block(sub: list[dict[str, Any]]) -> dict[str, Any]:
        hours = sum(float(r["duration"]) for r in sub) / 3600.0
        spks = {str(r["speaker_id"]) for r in sub if r.get("speaker_id") and not r.get("speaker_id_proxy")}
        return {
            "rows": len(sub),
            "hours": round(hours, 4),
            "unique_speakers": len({str(r["speaker_id"]) for r in sub if r.get("speaker_id")}),
            "unique_real_speakers": len(spks),
            "languages": dict(sorted(Counter(str(r["language"]) for r in sub).items())),
            "styles": dict(sorted(Counter(str(r["style"]) for r in sub).items())),
            "genders": dict(sorted(Counter(str(r["gender"]) for r in sub).items())),
        }

    out: dict[str, Any] = {}
    for stage in ("stage_a", "stage_b"):
        sub = [r for r in rows if r.get("source_stage") == stage]
        out[stage] = block(sub)
        by_lang = {}
        for lang in sorted({str(r["language"]) for r in sub}):
            lsub = [r for r in sub if r["language"] == lang]
            by_lang[lang] = {
                "rows": len(lsub),
                "hours": round(sum(float(r["duration"]) for r in lsub) / 3600.0, 4),
                "unique_speakers": len({str(r["speaker_id"]) for r in lsub}),
                "styles": len({str(r["style"]) for r in lsub}),
            }
        out[stage]["by_language"] = by_lang
    out["total"] = block(rows)
    out["all_languages"] = dict(sorted(Counter(str(r["language"]) for r in rows).items()))
    return out


def audit_v2_data(
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    exclusions: dict[str, Any],
    old_excl: dict[str, Any],
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Fail loudly on any eval/v1 overlap, split leak, or budget violation."""
    errors: list[str] = []
    all_eval = set(exclusions["all_eval_text_hashes"])
    old_hashes = set(exclusions.get("old_text_hashes") or []) | set(old_excl["text_hashes"]) | set(old_excl["train_text_hashes"])
    blocked_text = all_eval | old_hashes
    eval_clip_ids = set(exclusions["eval_clip_ids"])
    forbidden_speakers = set(exclusions["forbidden_stage_a_speakers"])
    old_clip_hints = set(exclusions.get("old_probe_clip_hints") or old_excl["clip_hints"])

    def check_rows(rows: list[dict[str, Any]], label: str, seen_texts: set[str], seen_clips: set[str]) -> None:
        for r in rows:
            required = ("wav_path", "text", "duration", "text_sha256", "wav_sha256", "language", "source_stage", "clip_id", "speaker_id")
            missing = [k for k in required if r.get(k) in (None, "")]
            if missing:
                errors.append(f"{label}:{r.get('sample_id')}: missing fields {missing}")
                continue
            th = str(r["text_sha256"])
            if th != text_hash(r["text"]):
                errors.append(f"{label}:{r.get('sample_id')}: text_sha256 mismatch")
            if th in blocked_text:
                errors.append(f"{label}:{r.get('sample_id')}: transcript overlaps frozen eval / v1 data")
            if th in seen_texts:
                errors.append(f"{label}:{r.get('sample_id')}: duplicate transcript hash")
            seen_texts.add(th)
            clip_id = str(r["clip_id"])
            if clip_id in eval_clip_ids or clip_id in old_clip_hints:
                errors.append(f"{label}:{r.get('sample_id')}: clip_id overlaps eval {clip_id}")
            if clip_id in seen_clips:
                errors.append(f"{label}:{r.get('sample_id')}: duplicate clip_id {clip_id}")
            seen_clips.add(clip_id)
            if r.get("source_stage") == "stage_a":
                if str(r["speaker_id"]) in forbidden_speakers:
                    errors.append(f"{label}:{r.get('sample_id')}: Stage A speaker is frozen/v1 held-out speaker {r['speaker_id']}")
                lo, hi = args.stage_a_min_duration, args.stage_a_max_duration
                if not (lo <= float(r["duration"]) <= hi):
                    errors.append(f"{label}:{r.get('sample_id')}: Stage A duration {r['duration']} outside [{lo}, {hi}]")
            elif r.get("source_stage") == "stage_b":
                lo, hi = args.stage_b_min_duration, args.stage_b_max_duration
                if not (lo <= float(r["duration"]) <= hi):
                    errors.append(f"{label}:{r.get('sample_id')}: Stage B duration {r['duration']} outside [{lo}, {hi}]")
            else:
                errors.append(f"{label}:{r.get('sample_id')}: unknown source_stage {r.get('source_stage')}")
            if script_matches_expected(str(r["text"]), str(r["language"])) is not True:
                errors.append(f"{label}:{r.get('sample_id')}: text script does not match language {r['language']}")
            if not pathlib.Path(str(r["wav_path"])).is_file():
                errors.append(f"{label}:{r.get('sample_id')}: wav missing {r['wav_path']}")

    check_rows(train_rows, "train", set(), set())
    check_rows(dev_rows, "dev", set(), set())
    # Cross-split text leakage.
    train_texts = {r["text_sha256"] for r in train_rows}
    dev_texts = {r["text_sha256"] for r in dev_rows}
    overlap = train_texts & dev_texts
    if overlap:
        errors.append(f"train/dev share {len(overlap)} transcript hashes")
    # Stage A speaker-disjoint split.
    a_train_spk = {r["speaker_id"] for r in train_rows if r["source_stage"] == "stage_a"}
    a_dev_spk = {r["speaker_id"] for r in dev_rows if r["source_stage"] == "stage_a"}
    if a_train_spk & a_dev_spk:
        errors.append(f"Stage A train/dev speaker overlap: {len(a_train_spk & a_dev_spk)}")
    if len(a_dev_spk) < args.dev_min_speakers:
        errors.append(f"Stage A dev speakers {len(a_dev_spk)} < dev_min_speakers {args.dev_min_speakers}")
    # Dev speakers need >=2 distinct texts to build clone dev probes.
    by_dev_spk: dict[str, set[str]] = defaultdict(set)
    for r in dev_rows:
        if r["source_stage"] == "stage_a":
            by_dev_spk[r["speaker_id"]].add(r["text_sha256"])
    pair_ready = sum(1 for v in by_dev_spk.values() if len(v) >= 2)
    if pair_ready == 0:
        errors.append("no dev Stage A speaker has >= 2 distinct-text clips")
    # Budgets.
    a_rows = [r for r in train_rows + dev_rows if r["source_stage"] == "stage_a"]
    b_train = [r for r in train_rows if r["source_stage"] == "stage_b"]
    a_hours = sum(float(r["duration"]) for r in a_rows) / 3600.0
    total_hours = sum(float(r["duration"]) for r in train_rows + dev_rows) / 3600.0
    a_spk = {r["speaker_id"] for r in a_rows}
    if a_hours < args.stage_a_min_hours - 1e-6:
        errors.append(f"Stage A hours {a_hours:.3f} < min {args.stage_a_min_hours}")
    if a_hours > args.stage_a_max_hours + 0.25:
        errors.append(f"Stage A hours {a_hours:.3f} > max {args.stage_a_max_hours}")
    if len(a_spk) < args.stage_a_min_speakers:
        errors.append(f"Stage A speakers {len(a_spk)} < min {args.stage_a_min_speakers}")
    if total_hours > args.total_max_hours + 0.01:
        errors.append(f"total hours {total_hours:.3f} > total_max_hours {args.total_max_hours}")
    share_b = len(b_train) / len(train_rows) if train_rows else 0.0
    if share_b > args.stage_b_max_share + 1e-9:
        errors.append(f"Stage B train share {share_b:.4f} > max {args.stage_b_max_share}")
    # Language / style-group coverage.
    a_langs = {r["language"] for r in a_rows}
    missing_a = [l for l in args.stage_a_langs if l not in a_langs]
    if missing_a:
        errors.append(f"Stage A missing languages {missing_a}")
    b_groups = Counter((r["language"], r["style"], r["gender"]) for r in b_train)
    missing_groups = []
    for lang in args.stage_b_langs:
        for style in STYLES:
            for gender in GENDERS:
                if b_groups.get((lang, style, gender), 0) < 1:
                    missing_groups.append(f"{lang}/{style}/{gender}")
    if missing_groups:
        errors.append(f"Stage B missing/empty groups ({len(missing_groups)}): {missing_groups[:5]}")
    balance = {}
    if b_groups:
        per_group_counts = sorted({b_groups[(l, s, g)] for l in args.stage_b_langs for s in STYLES for g in GENDERS})
        balance = {"min_per_group": per_group_counts[0], "max_per_group": per_group_counts[-1]}
        if per_group_counts[-1] - per_group_counts[0] > 1 and not missing_groups:
            errors.append(f"Stage B group counts not balanced (range {per_group_counts[0]}..{per_group_counts[-1]})")

    counts = {
        "train_rows": len(train_rows),
        "dev_rows": len(dev_rows),
        "train_hours": round(sum(float(r["duration"]) for r in train_rows) / 3600.0, 4),
        "dev_hours": round(sum(float(r["duration"]) for r in dev_rows) / 3600.0, 4),
        "stage_a_rows": len(a_rows),
        "stage_a_hours": round(a_hours, 4),
        "stage_a_speakers": len(a_spk),
        "stage_a_train_speakers": len(a_train_spk),
        "stage_a_dev_speakers": len(a_dev_spk),
        "stage_a_dev_pair_ready_speakers": pair_ready,
        "stage_b_train_rows": len(b_train),
        "stage_b_train_share": round(share_b, 4),
        "stage_b_train_group_balance": balance,
        "total_hours": round(total_hours, 4),
        "blocked_text_hashes": len(blocked_text),
        "forbidden_stage_a_speakers": len(forbidden_speakers),
        "eval_clip_ids": len(eval_clip_ids),
    }
    return {"ok": not errors, "errors": errors[:80], "n_errors": len(errors), "counts": counts}


# --------------------------------------------------------------------------- #
# Build stages
# --------------------------------------------------------------------------- #


def config_for_manifest(args: argparse.Namespace) -> dict[str, Any]:
    keys = list(DEFAULTS)
    cfg = {k: getattr(args, k) for k in keys}
    cfg["stage_a_langs"] = list(args.stage_a_langs)
    cfg["stage_b_langs"] = list(args.stage_b_langs)
    cfg["decode_workers"] = args.decode_workers
    cfg["delete_shards"] = bool(args.delete_shards)
    return cfg


def _build_stage_a(
    args: argparse.Namespace,
    manifest: dict[str, Any],
    man: dict[str, dict[str, Any]],
    fetcher: ShardFetcher,
    out_dir: pathlib.Path,
    wav_dir: pathlib.Path,
    excluded_text_hashes: set[str],
    forbidden_speakers: set[str],
    eval_clip_ids: set[str],
    old_clip_hints: set[str],
    used_text_hashes: set[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ivr_rev = manifest["datasets"]["indicvoices_r"]["revision"]
    n_langs = len(args.stage_a_langs)
    per_lang_target_hours = args.stage_a_target_hours / n_langs
    all_rows: list[dict[str, Any]] = []
    reports: dict[str, Any] = {}
    for li, code in enumerate(args.stage_a_langs):
        entry = man[code]
        config_name = str(entry["stages"]["stage_a_clone"]["config"])
        n_shards = int(entry["stages"]["stage_a_clone"]["matching_shards"])
        n_scan = min(args.stage_a_shards_per_lang, n_shards)
        shard_paths: dict[str, pathlib.Path] = {}
        candidates: list[dict[str, Any]] = []
        scanned_rows = 0
        for si in range(n_scan):
            rel = f"{config_name}/train-{si:05d}-of-{n_shards:05d}.parquet"
            t0 = time.time()
            path = fetcher.get("ai4bharat/indicvoices_r", rel, ivr_rev)
            shard_paths[rel] = path
            kept = 0
            for idx, row in read_table_rows(
                path,
                ["speaker_id", "text", "duration", "gender", "scenario", "task_name", "snr", "cer", "district", "state"],
            ):
                scanned_rows += 1
                cand = normalize_stage_a_candidate(
                    row,
                    idx,
                    code=code,
                    shard_rel=rel,
                    config_name=config_name,
                    excluded_text_hashes=excluded_text_hashes,
                    forbidden_speakers=forbidden_speakers,
                    eval_clip_ids=eval_clip_ids,
                    old_clip_hints=old_clip_hints,
                    args=args,
                )
                if cand is not None:
                    candidates.append(cand)
                    kept += 1
            log(f"stage A {code} scan {rel}: kept {kept} candidates (total {len(candidates)}) {time.time() - t0:.1f}s")
        target_sec = per_lang_target_hours * 3600.0
        ordered = select_stage_a_candidates(
            candidates,
            target_seconds=target_sec * 1.08,
            max_per_speaker=args.stage_a_max_per_speaker,
            seed=args.seed + 100 + li,
            used_text_hashes=used_text_hashes,
        )
        if not ordered:
            raise RuntimeError(f"stage A {code}: no candidates after filters/exclusions (scanned {scanned_rows} rows in {n_scan} shards)")
        # Read audio bytes for all selected+overshoot rows, grouped by shard.
        wanted: dict[str, set[int]] = defaultdict(set)
        for c in ordered:
            wanted[c["source_shard"]].add(int(c["source_row_index"]))
        audio_by_cand: dict[str, tuple[bytes | None, str | None]] = {}
        for rel, idxs in wanted.items():
            rows_audio = read_audio_rows(shard_paths[rel], idxs, batch_size=args.audio_batch_size)
            for idx, (data, err) in rows_audio.items():
                audio_by_cand[f"{rel}:{idx}"] = (data, err)

        def decode_one(c: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
            data, err = audio_by_cand.get(f"{c['source_shard']}:{c['source_row_index']}", (None, "not fetched"))
            if err or data is None:
                return None, err or "missing audio bytes"
            wav_path = wav_dir / f"a_{code}_{c['source_row_index']:06d}_{c['text_sha256'][:10]}.wav"
            try:
                dur, sha = write_wav_from_bytes(wav_path, data)
                if not (args.stage_a_min_duration <= dur <= args.stage_a_max_duration):
                    raise RuntimeError(f"decoded duration {dur} outside [{args.stage_a_min_duration}, {args.stage_a_max_duration}]")
            except Exception as exc:
                return None, f"{type(exc).__name__}: {exc}"
            rec = {k: v for k, v in c.items() if not k.startswith("_") and k != "duration_meta"}
            rec.update({
                "sample_id": wav_path.stem,
                "wav_path": str(wav_path.resolve()),
                "wav_rel": f"wavs/{wav_path.name}",
                "wav_sha256": sha,
                "duration": dur,
                "sample_rate": 24000,
            })
            return rec, None

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.decode_workers)) as ex:
            decoded = list(ex.map(decode_one, ordered))
        failures = 0
        valid_by_key: dict[str, dict[str, Any]] = {}
        extra_paths: list[pathlib.Path] = []
        for c, (rec, err) in zip(ordered, decoded):
            if err or rec is None:
                failures += 1
                if failures <= 5:
                    log(f"WARN stage A {code} decode failed row={c.get('clip_id')}: {err}")
                continue
            key = f"{c['source_shard']}:{c['source_row_index']}"
            if key not in valid_by_key:
                valid_by_key[key] = rec
                extra_paths.append(pathlib.Path(rec["wav_path"]))
        final_rows: list[dict[str, Any]] = []
        total_sec = 0.0
        for c in ordered:
            rec = valid_by_key.get(f"{c['source_shard']}:{c['source_row_index']}")
            if rec is None:
                continue
            if total_sec >= target_sec:
                continue
            rec = dict(rec)
            rec["split"] = "train"  # overwritten by split_stage_a_dev
            final_rows.append(rec)
            total_sec += float(rec["duration"])
        kept_paths = {pathlib.Path(r["wav_path"]) for r in final_rows}
        for p in extra_paths:
            if p not in kept_paths:
                try:
                    p.unlink()
                except OSError as exc:
                    log(f"WARN could not delete unused stage A wav {p}: {exc}")
        for r in final_rows:
            used_text_hashes.add(r["text_sha256"])
        hours = sum(float(r["duration"]) for r in final_rows) / 3600.0
        spks = {r["speaker_id"] for r in final_rows}
        reports[code] = {
            "shards_scanned": n_scan,
            "scanned_rows": scanned_rows,
            "candidates": len(candidates),
            "selected_ordered": len(ordered),
            "decode_failures": failures,
            "final_rows": len(final_rows),
            "hours": round(hours, 4),
            "speakers": len(spks),
            "target_hours": round(per_lang_target_hours, 3),
        }
        log(f"stage A {code} done: rows={len(final_rows)} hours={hours:.3f} speakers={len(spks)} decode_failures={failures} target={per_lang_target_hours:.2f}h")
        if not final_rows:
            raise RuntimeError(f"stage A {code}: zero usable rows after decode")
        if hours < per_lang_target_hours * 0.95:
            log(f"WARN stage A {code}: hours {hours:.3f} below per-language target {per_lang_target_hours:.3f}; increase --stage-a-shards-per-lang if global minimum fails")
        all_rows.extend(final_rows)
        for rel, path in shard_paths.items():
            fetcher.release(path, delete_shards=args.delete_shards)
    return all_rows, reports


def _build_stage_b(
    args: argparse.Namespace,
    manifest: dict[str, Any],
    man: dict[str, dict[str, Any]],
    fetcher: ShardFetcher,
    out_dir: pathlib.Path,
    wav_dir: pathlib.Path,
    excluded_text_hashes: set[str],
    eval_clip_ids: set[str],
    old_clip_hints: set[str],
    used_text_hashes: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rasa_rev = manifest["datasets"]["rasa"]["revision"]
    langs = list(args.stage_b_langs)
    n_langs = len(langs)
    alloc = dev_probe_allocations(n_langs, args.stage_b_dev_probes)
    all_train: list[dict[str, Any]] = []
    all_dev: list[dict[str, Any]] = []
    reports: dict[str, Any] = {}
    for li, code in enumerate(langs):
        entry = man[code]
        config_name = str(entry["stages"]["stage_b_style"]["config"])
        n_shards = int(entry["stages"]["stage_b_style"]["matching_shards"])
        dev_keys = set(dev_group_keys_for_lang(li, alloc[li]))
        pools: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        seen_in_pool: dict[str, str] = {}
        shard_paths: dict[str, pathlib.Path] = {}

        def quota(key: tuple[str, str]) -> int:
            return args.stage_b_per_group + (2 if key in dev_keys else 0) + args.stage_b_spares

        def all_full() -> bool:
            return all(len(pools[(s, g)]) >= quota((s, g)) for s in STYLES for g in GENDERS)

        scanned_shards = 0
        scanned_rows = 0
        seen_shard_idxs: set[int] = set()
        # Rasa train shards are contiguous per gender, but which gender comes
        # first differs by language (e.g. Assamese starts male, Malayalam starts
        # female). Scan from both ends so each gender gets K shards without
        # assuming a fixed male/female half order.
        for k in range(args.stage_b_max_shards_per_gender):
            if all_full():
                break
            for idx in (k, n_shards - 1 - k):
                if idx in seen_shard_idxs:
                    continue
                seen_shard_idxs.add(idx)
                if all_full():
                    break
                if idx < 0 or idx >= n_shards:
                    continue
                rel = f"{config_name}/train-{idx:05d}-of-{n_shards:05d}.parquet"
                t0 = time.time()
                path = fetcher.get("ai4bharat/Rasa", rel, rasa_rev)
                shard_paths[rel] = path
                scanned_shards += 1
                kept = 0
                for row_idx, row in read_table_rows(path, ["filename", "text", "language", "gender", "style", "duration"]):
                    scanned_rows += 1
                    cand = normalize_rasa_candidate(
                        row,
                        row_idx,
                        code=code,
                        shard_rel=rel,
                        excluded_text_hashes=excluded_text_hashes,
                        eval_clip_ids=eval_clip_ids,
                        old_clip_hints=old_clip_hints,
                        args=args,
                    )
                    if cand is None:
                        continue
                    key = (cand["style"], cand["gender"])
                    if len(pools[key]) >= quota(key):
                        continue
                    th = cand["text_sha256"]
                    if th in used_text_hashes or th in seen_in_pool:
                        continue
                    seen_in_pool[th] = cand["clip_id"]
                    pools[key].append(cand)
                    kept += 1
                log(f"stage B {code} scan {rel}: kept {kept} (shard {scanned_shards}) {time.time() - t0:.1f}s")
        deficits = []
        for s in STYLES:
            for g in GENDERS:
                key = (s, g)
                have, need = len(pools[key]), quota(key)
                if have < need:
                    deficits.append(f"{s}/{g}: {have}/{need}")
        if deficits:
            raise RuntimeError(
                f"stage B {code}: insufficient candidates after scanning {scanned_shards} shards "
                f"(max {args.stage_b_max_shards_per_gender}/gender): {deficits[:8]} ... "
                "increase --stage-b-max-shards-per-gender or inspect shard layout"
            )
        # Deterministic group order + shuffled pool per group.
        plan: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for s in STYLES:
            for g in GENDERS:
                key = (s, g)
                rng = random.Random(f"{args.seed}:rasa:{code}:{s}:{g}")
                items = list(pools[key])
                rng.shuffle(items)
                plan[key] = items[: quota(key)]
        # Extract audio for chosen candidates (+spares) per group and keep order.
        wanted: dict[str, set[int]] = defaultdict(set)
        for items in plan.values():
            for c in items:
                wanted[c["source_shard"]].add(int(c["source_row_index"]))
        audio_by_cand: dict[str, tuple[bytes | None, str | None]] = {}
        for rel, idxs in wanted.items():
            rows_audio = read_audio_rows(shard_paths[rel], idxs, batch_size=args.audio_batch_size)
            for idx, (data, err) in rows_audio.items():
                audio_by_cand[f"{rel}:{idx}"] = (data, err)

        def decode_one(c: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
            data, err = audio_by_cand.get(f"{c['source_shard']}:{c['source_row_index']}", (None, "not fetched"))
            if err or data is None:
                return None, err or "missing audio bytes"
            wav_path = wav_dir / (
                f"b_{code}_{c['style'].lower()}_{c['gender'].lower()}_{c['source_row_index']:06d}_{c['text_sha256'][:10]}.wav"
            )
            try:
                dur, sha = write_wav_from_bytes(wav_path, data)
                if not (args.stage_b_min_duration <= dur <= args.stage_b_max_duration):
                    raise RuntimeError(f"decoded duration {dur} outside [{args.stage_b_min_duration}, {args.stage_b_max_duration}]")
            except Exception as exc:
                return None, f"{type(exc).__name__}: {exc}"
            rec = {k: v for k, v in c.items() if not k.startswith("_") and k != "duration_meta"}
            rec.update({
                "sample_id": wav_path.stem,
                "wav_path": str(wav_path.resolve()),
                "wav_rel": f"wavs/{wav_path.name}",
                "wav_sha256": sha,
                "duration": dur,
                "sample_rate": 24000,
            })
            return rec, None

        flat = [(key, c) for key in sorted(plan) for c in plan[key]]
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.decode_workers)) as ex:
            decoded = list(ex.map(lambda kc: decode_one(kc[1]), flat))
        by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        decode_failures = 0
        all_wav_paths: list[pathlib.Path] = []
        for (key, c), (rec, err) in zip(flat, decoded):
            if err or rec is None:
                decode_failures += 1
                if decode_failures <= 5:
                    log(f"WARN stage B {code} decode failed row={c.get('clip_id')}: {err}")
                continue
            by_key[key].append(rec)
            all_wav_paths.append(pathlib.Path(rec["wav_path"]))
        lang_train: list[dict[str, Any]] = []
        lang_dev: list[dict[str, Any]] = []
        kept_paths: set[pathlib.Path] = set()
        bad_groups = []
        for s in STYLES:
            for g in GENDERS:
                key = (s, g)
                good = by_key.get(key, [])
                need = args.stage_b_per_group + (2 if key in dev_keys else 0)
                if len(good) < need:
                    bad_groups.append(f"{s}/{g}: usable {len(good)} < {need}")
                    continue
                train_good = good[: args.stage_b_per_group]
                for r in train_good:
                    r = dict(r)
                    r["split"] = "train"
                    lang_train.append(r)
                    kept_paths.add(pathlib.Path(r["wav_path"]))
                if key in dev_keys:
                    for r in good[args.stage_b_per_group : args.stage_b_per_group + 2]:
                        r = dict(r)
                        r["split"] = "dev"
                        lang_dev.append(r)
                        kept_paths.add(pathlib.Path(r["wav_path"]))
        if bad_groups:
            raise RuntimeError(f"stage B {code}: groups short after decode failures ({decode_failures}): {bad_groups[:8]}")
        for p in all_wav_paths:
            if p not in kept_paths:
                try:
                    p.unlink()
                except OSError as exc:
                    log(f"WARN could not delete unused stage B wav {p}: {exc}")
        for r in lang_train + lang_dev:
            used_text_hashes.add(r["text_sha256"])
        all_train.extend(lang_train)
        all_dev.extend(lang_dev)
        reports[code] = {
            "shards_scanned": scanned_shards,
            "scanned_rows": scanned_rows,
            "decode_failures": decode_failures,
            "train_rows": len(lang_train),
            "dev_rows": len(lang_dev),
            "dev_groups": [f"{s}/{g}" for s, g in sorted(dev_keys)],
            "hours": round(sum(float(r["duration"]) for r in lang_train + lang_dev) / 3600.0, 4),
        }
        log(
            f"stage B {code} done: train={len(lang_train)} dev={len(lang_dev)} "
            f"shards={scanned_shards} decode_failures={decode_failures}"
        )
        for rel, path in shard_paths.items():
            fetcher.release(path, delete_shards=args.delete_shards)
    return all_train, all_dev, reports


# --------------------------------------------------------------------------- #
# Main build
# --------------------------------------------------------------------------- #


def build(args: argparse.Namespace) -> int:
    t_start = time.time()
    out_dir = pathlib.Path(args.out).resolve()
    if out_dir.exists():
        existing = [p for p in out_dir.iterdir() if p.name != ".gitignore"]
        if existing and not args.force:
            raise SystemExit(
                f"ERROR: output dir not empty: {out_dir}. v2 data must not be silently overwritten; "
                "use a new --out or pass --force deliberately."
            )
        if existing and args.force:
            log(f"WARN --force: removing existing data dir {out_dir}")
            shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    # 1) Frozen eval exclusions (verify hashes when a pre-registered config is given).
    frozen_manifest = None
    if args.frozen_config:
        exclusions, frozen_manifest = verify_eval_freeze(args.eval_dir, args.frozen_config)
        log(f"verified frozen eval + config: freeze_sha256={frozen_manifest['freeze_sha256'][:16]}...")
    else:
        exclusions = load_eval_exclusions(args.eval_dir)
        log("WARN building without --frozen-config verification (use the pre-registered config in real runs)")
    manifest, man = load_slice_manifest(args.slice_manifest)
    old = old_exclusions(args.old_probes, args.old_train_hashes)
    excluded_text_hashes = (
        set(exclusions["all_eval_text_hashes"])
        | set(exclusions.get("old_text_hashes") or [])
        | set(old["text_hashes"])
        | set(old["train_text_hashes"])
    )
    forbidden_speakers = set(exclusions["forbidden_stage_a_speakers"])
    eval_clip_ids = set(exclusions["eval_clip_ids"])
    old_clip_hints = set(exclusions.get("old_probe_clip_hints") or old["clip_hints"])
    for lang in list(args.stage_a_langs) + list(args.stage_b_langs):
        if lang not in man:
            raise SystemExit(f"ERROR: language {lang!r} not in slice manifest")

    # 2) Shard fetchers (offline roots for self-test; pinned revisions otherwise).
    ivr_src = pathlib.Path(args.ivr_source_dir).resolve() if args.ivr_source_dir else None
    rasa_src = pathlib.Path(args.rasa_source_dir).resolve() if args.rasa_source_dir else None
    tok = None
    if ivr_src is None or rasa_src is None:
        tok = get_token(required=True) if not args.offline else None
        if tok is None:
            raise SystemExit("ERROR: offline mode requires both --ivr-source-dir and --rasa-source-dir")
    cache_root = pathlib.Path(args.cache_dir).resolve() if args.cache_dir else (out_dir / "shard_cache")
    fetcher_ivr = ShardFetcher(ivr_src, cache_root / "ivr", tok, allow_unpinned=not args.revision_pin)
    fetcher_rasa = ShardFetcher(rasa_src, cache_root / "rasa", tok, allow_unpinned=not args.revision_pin)

    used_text_hashes = set(excluded_text_hashes)

    # 3) Stage A + speaker-disjoint dev split.
    log(f"Stage A: {len(args.stage_a_langs)} languages {args.stage_a_langs}, target {args.stage_a_target_hours} h total")
    stage_a_all, stage_a_reports = _build_stage_a(
        args, manifest, man, fetcher_ivr, out_dir, wav_dir,
        excluded_text_hashes, forbidden_speakers, eval_clip_ids, old_clip_hints, used_text_hashes,
    )
    a_train, a_dev, split_summary = split_stage_a_dev(
        stage_a_all,
        dev_fraction=args.dev_fraction,
        dev_min_speakers=args.dev_min_speakers,
        seed=args.seed,
    )
    for r in a_train:
        r["split"] = "train"
    for r in a_dev:
        r["split"] = "dev"
    log(f"Stage A split: {json.dumps(split_summary, ensure_ascii=False)}")

    # 4) Stage B across all IndicF5 languages, capped by share.
    log(f"Stage B: {len(args.stage_b_langs)} languages, per_group={args.stage_b_per_group}, dev_probes={args.stage_b_dev_probes}")
    b_train, b_dev, stage_b_reports = _build_stage_b(
        args, manifest, man, fetcher_rasa, out_dir, wav_dir,
        excluded_text_hashes, eval_clip_ids, old_clip_hints, used_text_hashes,
    )
    b_train_kept, b_removed, cap_summary = enforce_stage_b_share(a_train, b_train, args.stage_b_max_share)
    for r in b_removed:
        p = pathlib.Path(r["wav_path"])
        try:
            if p.is_file():
                p.unlink()
        except OSError as exc:
            log(f"WARN could not delete trimmed Stage B wav {p}: {exc}")
    log(f"Stage B share cap: {json.dumps(cap_summary)}; removed {len(b_removed)} rows")
    b_train = b_train_kept

    # 5) Mix into one deterministic shuffled training pool; dev sorted deterministically.
    all_train = a_train + b_train
    all_dev = a_dev + b_dev
    rng = random.Random(args.seed)
    rng.shuffle(all_train)
    all_dev.sort(key=lambda r: (str(r["source_stage"]), str(r["language"]), str(r["clip_id"])))

    # 6) Dev probes.
    dev_probes = build_dev_probes(
        all_dev,
        max_clone=args.dev_max_clone_probes,
        max_style=args.dev_max_style_probes,
        seed=args.seed,
    )
    if not dev_probes:
        raise RuntimeError("no dev probes built from dev split")
    if not any(p["kind"] == "clone" for p in dev_probes) or not any(p["kind"] == "style" for p in dev_probes):
        kinds = Counter(p["kind"] for p in dev_probes)
        raise RuntimeError(f"dev probes need both clone and style probes, got {dict(kinds)}")
    missing_dev_audio = [
        p["id"] for p in dev_probes
        if not pathlib.Path(p["ref_audio"]).is_file() or not pathlib.Path(p["target_wav"]).is_file()
    ]
    if missing_dev_audio:
        raise RuntimeError(f"dev probe audio missing for {len(missing_dev_audio)} probes: {missing_dev_audio[:3]}")

    # 7) Write raw train/dev metadata and exclusion file for prepare_dataset.py.
    raw_train_dir = out_dir / "raw_train"
    raw_dev_dir = out_dir / "raw_dev"
    dev_dir = out_dir / "dev"
    raw_train_dir.mkdir(parents=True, exist_ok=True)
    raw_dev_dir.mkdir(parents=True, exist_ok=True)
    dev_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(raw_train_dir / "metadata.jsonl", all_train)
    write_jsonl(raw_dev_dir / "metadata.jsonl", all_dev)
    write_jsonl(dev_dir / "metadata.jsonl", all_dev)
    atomic_write_json(dev_dir / "dev_probes.json", dev_probes)
    dev_kinds = Counter(p["kind"] for p in dev_probes)
    dev_summary = {
        "probes": len(dev_probes),
        "clone": dev_kinds.get("clone", 0),
        "style": dev_kinds.get("style", 0),
        "languages": dict(sorted(Counter(p["language"] for p in dev_probes).items())),
        "clone_speakers": len({p["speaker_id"] for p in dev_probes if p["kind"] == "clone"}),
        "style_names": sorted({p["style"] for p in dev_probes if p["kind"] == "style"}),
        "seed": args.seed,
    }
    atomic_write_json(dev_dir / "dev_probes.summary.json", dev_summary)
    excl_lines: list[dict[str, Any]] = [{"text_sha256": h} for h in sorted(excluded_text_hashes)]
    excl_lines += [{"speaker_id": s} for s in sorted(forbidden_speakers)]
    write_jsonl(out_dir / "exclusions_metadata.jsonl", excl_lines)

    # 8) Build F5-ready train dataset via prepare_dataset.py (second-line exclusion + validation).
    train_dir = out_dir / "train"
    cmd = [
        sys.executable, str(args.prepare_script),
        "--input", str(raw_train_dir), "--out", str(train_dir),
        "--min-duration", str(args.stage_a_min_duration),
        "--max-duration", str(args.stage_a_max_duration),
        "--exclude-metadata", str(out_dir / "exclusions_metadata.jsonl"),
        "--exclude-speaker-overlap",
    ]
    log("prepare_dataset: " + " ".join(cmd))
    proc = subprocess.run(cmd, env={**__import__("os").environ}, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"prepare_dataset.py failed rc={proc.returncode}")
    stats = load_json(train_dir / "stats.json")
    dropped = {k: v for k, v in (stats.get("dropped") or {}).items() if v}
    if dropped:
        raise RuntimeError(f"prepare_dataset dropped rows unexpectedly: {dropped}; refuse silent leakage/drop")
    prepared_rows = load_jsonl(train_dir / "metadata.jsonl")
    if len(prepared_rows) != len(all_train) or int(stats.get("rows", -1)) != len(all_train):
        raise RuntimeError(
            f"prepared row count mismatch: input={len(all_train)} stats={stats.get('rows')} metadata={len(prepared_rows)}"
        )
    # Rebuild all_train from the prepared metadata so manifest/audit reflect exact prepared rows.
    all_train = prepared_rows

    # 9) Audit everything.
    audit = audit_v2_data(all_train, all_dev, exclusions, old, args=args)
    if not audit["ok"]:
        raise RuntimeError("v2 data audit FAILED:\n  " + "\n  ".join(audit["errors"][:30]))
    log(f"v2 data audit OK: {json.dumps(audit['counts'], ensure_ascii=False)}")

    # 10) Manifest + hashes.
    files_for_hash = {
        "raw_train/metadata.jsonl": out_dir / "raw_train" / "metadata.jsonl",
        "raw_dev/metadata.jsonl": out_dir / "raw_dev" / "metadata.jsonl",
        "train/metadata.jsonl": train_dir / "metadata.jsonl",
        "train/stats.json": train_dir / "stats.json",
        "train/duration.json": train_dir / "duration.json",
        "dev/metadata.jsonl": dev_dir / "metadata.jsonl",
        "dev/dev_probes.json": dev_dir / "dev_probes.json",
        "dev/dev_probes.summary.json": dev_dir / "dev_probes.summary.json",
        "exclusions_metadata.jsonl": out_dir / "exclusions_metadata.jsonl",
        "data_disjointness_report.json": out_dir / "data_disjointness_report.json",
    }
    atomic_write_json(out_dir / "data_disjointness_report.json", audit)
    files_sha256 = {name: sha256_file(path) for name, path in files_for_hash.items()}
    cfg = config_for_manifest(args)
    sources = {
        "slice_manifest_sha256": sha256_file(pathlib.Path(args.slice_manifest)),
        "ai4bharat/Rasa": manifest["datasets"]["rasa"]["revision"],
        "ai4bharat/indicvoices_r": manifest["datasets"]["indicvoices_r"]["revision"],
        "old_probes_sha256": old["sources"]["old_probes_sha256"],
        "old_train_hashes_sha256": old["sources"]["old_train_hashes_sha256"],
        "eval_frozen_manifest_sha256": (
            sha256_file(pathlib.Path(args.eval_dir) / "freeze_manifest.json")
            if (pathlib.Path(args.eval_dir) / "freeze_manifest.json").is_file()
            else None
        ),
        "eval_freeze_sha256": frozen_manifest.get("freeze_sha256") if frozen_manifest else None,
        "frozen_config_sha256": (
            frozen_manifest.get("frozen_config", {}).get("sha256") if frozen_manifest else None
        ),
    }
    stats_all = {
        "train": stage_stats(all_train),
        "dev": stage_stats(all_dev),
        "prepared_train_stats": {
            "rows": stats.get("rows"),
            "total_hours": stats.get("total_hours"),
            "unique_speakers": stats.get("unique_speakers"),
            "styles": stats.get("styles"),
            "genders": stats.get("genders"),
            "languages": stats.get("languages"),
            "metadata_sha256": stats.get("metadata_sha256"),
        },
    }
    data_sha = canonical_sha256({"config": cfg, "sources": sources, "counts": audit["counts"], "files_sha256": files_sha256})
    manifest_out = {
        "schema_version": 1,
        "status": "R&D ONLY — IndicF5 v2 train/dev data; do not release weights or audio",
        "created_at_unix": time.time(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "out_dir": str(out_dir),
        "config": cfg,
        "sources": sources,
        "counts": audit["counts"],
        "split_summary": split_summary,
        "stage_b_cap": cap_summary,
        "stage_a_reports": stage_a_reports,
        "stage_b_reports": stage_b_reports,
        "dev_probes": dev_summary,
        "stats": stats_all,
        "stats_prepared": stats,
        "audit": audit,
        "files_sha256": files_sha256,
        "data_sha256": data_sha,
        "license_note": (
            "Derived from CC-BY-4.0 datasets ai4bharat/Rasa and ai4bharat/indicvoices_r; attribution required. "
            "Training audio is not redistributed; weights derived from IndicF5 need written AI4Bharat clearance."
        ),
    }
    manifest_path = out_dir / "manifest.json"
    atomic_write_json(manifest_path, manifest_out)
    sums_names = list(files_for_hash) + ["manifest.json"]
    sums = "".join(f"{sha256_file(out_dir / name)}  {name}\n" for name in sums_names)
    atomic_write_text(out_dir / "SHA256SUMS", sums)
    # Remove shard cache dir if empty.
    try:
        if (out_dir / "shard_cache").exists() and not any((out_dir / "shard_cache").rglob("*.parquet")):
            shutil.rmtree(out_dir / "shard_cache")
    except OSError as exc:
        log(f"WARN could not clean shard_cache: {exc}")
    log(
        f"build_v2_data complete: train={len(all_train)} rows ({audit['counts']['train_hours']} h), "
        f"dev={len(all_dev)} rows, stage A={audit['counts']['stage_a_hours']} h / "
        f"{audit['counts']['stage_a_speakers']} speakers, stage B share={audit['counts']['stage_b_train_share']}, "
        f"data_sha256={data_sha[:16]}...; elapsed {time.time() - t_start:.1f}s"
    )
    log(f"wrote {manifest_path}")
    return 0


# --------------------------------------------------------------------------- #
# Synthetic CPU self-test (no network, no token)
# --------------------------------------------------------------------------- #


def _selftest(args: argparse.Namespace) -> int:
    import io
    import tempfile

    import numpy as np
    import soundfile as sf

    def wav_bytes(freq: float, seconds: float = 1.0, sr: int = 8000) -> bytes:
        t = np.arange(int(sr * seconds), dtype=np.float32) / sr
        wave = 0.25 * np.sin(2 * np.pi * freq * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 1.7 * t))
        buf = io.BytesIO()
        sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    def write_parquet(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        path.parent.mkdir(parents=True, exist_ok=True)
        data: dict[str, list[Any]] = {k: [r.get(k) for r in rows] for k in rows[0] if k != "audio"}
        arrays = [pa.array(data[k]) for k in data]
        fields = [pa.field(k, arrays[i].type) for i, k in enumerate(data)]
        audio_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
        arrays.append(pa.array([r.get("audio") for r in rows], type=audio_type))
        fields.append(pa.field("audio", audio_type))
        pq.write_table(pa.Table.from_arrays(arrays, schema=pa.schema(fields)), str(path))

    with tempfile.TemporaryDirectory(prefix="v2_build_selftest_") as td:
        tmp = pathlib.Path(td)
        ivr_src = tmp / "ivr_src"
        rasa_src = tmp / "rasa_src"
        a_langs = ["ml", "hi"]
        b_langs = ["ml", "hi"]
        man_langs = []
        for code in LANG_BY_CODE:
            cfg = LANG_BY_CODE[code]["config"]
            n_rasa = 4
            n_ivr = 3
            man_langs.append({
                "code": code,
                "language": cfg,
                "stages": {
                    "stage_a_clone": {"matching_shards": n_ivr, "config": cfg, "shard": f"{cfg}/train-00000-of-{n_ivr:05d}.parquet"},
                    "stage_b_style": {"matching_shards": n_rasa, "config": cfg},
                },
            })
        slice_manifest_f = tmp / "slice_manifest.json"
        slice_manifest_f.write_text(json.dumps({
            "schema_version": 1,
            "datasets": {"rasa": {"revision": "rev-rasa"}, "indicvoices_r": {"revision": "rev-ivr"}},
            "profiles": {}, "heldout_rules": {}, "languages": man_langs,
        }), encoding="utf-8")

        # ---- synthetic IndicVoices-R shards for ml + hi ----
        ivr_texts = {"ml": "മലയാളം പോയിന്റ് വാചകം", "hi": "हिंदी परीक्षण वाक्य"}
        poison_eval_text = {c: f"{ivr_texts[c]} ഇവാല്യുവേഷൻ" if c == "ml" else f"{ivr_texts[c]} मूल्यांकन" for c in a_langs}
        poison_old_text = {c: f"{ivr_texts[c]} പഴയത്" if c == "ml" else f"{ivr_texts[c]} पुराना" for c in a_langs}
        poison_eval_clip: dict[str, str] = {}
        for code in a_langs:
            cfg = LANG_BY_CODE[code]["config"]
            for si in range(3):
                rows = []
                if si == 0:
                    # Poison rows that MUST be filtered out.
                    rows.append({"speaker_id": "EVAL_TEXT_SPK", "text": poison_eval_text[code], "duration": "1.0", "gender": "Female",
                                 "scenario": "Read", "snr": 20.0, "cer": 0.0, "audio": {"bytes": wav_bytes(210), "path": None}})
                    rows.append({"speaker_id": "OLD_TEXT_SPK", "text": poison_old_text[code], "duration": "1.0", "gender": "Male",
                                 "scenario": "Read", "snr": 20.0, "cer": 0.0, "audio": {"bytes": wav_bytes(215), "path": None}})
                    rows.append({"speaker_id": "FORBIDDEN_SPK", "text": f"{ivr_texts[code]} നിരോധിത" if code == "ml" else f"{ivr_texts[code]} प्रतिबंधित",
                                 "duration": "1.0", "gender": "Female", "scenario": "Read", "snr": 20.0, "cer": 0.0,
                                 "audio": {"bytes": wav_bytes(220), "path": None}})
                    poison_eval_clip[code] = f"indicvoices_r:{cfg}/train-00000-of-00003.parquet:3"
                    rows.append({"speaker_id": "EVAL_CLIP_SPK", "text": f"{ivr_texts[code]} ക്ലിപ്പ്" if code == "ml" else f"{ivr_texts[code]} क्लिप",
                                 "duration": "1.0", "gender": "Male", "scenario": "Read", "snr": 20.0, "cer": 0.0,
                                 "audio": {"bytes": wav_bytes(225), "path": None}})
                    rows.append({"speaker_id": "BAD_SNR_SPK", "text": f"{ivr_texts[code]} ശബ്ദം" if code == "ml" else f"{ivr_texts[code]} शोर",
                                 "duration": "1.0", "gender": "Female", "scenario": "Read", "snr": 3.0, "cer": 0.0,
                                 "audio": {"bytes": wav_bytes(230), "path": None}})
                # 40 clean speakers x 2 distinct-text clips per shard.
                for k in range(40):
                    spk = f"{code}_spk_{si}_{k:02d}"
                    gender = "Female" if k % 2 == 0 else "Male"
                    for j in range(2):
                        txt = f"{ivr_texts[code]} {spk} {j}"
                        rows.append({
                            "speaker_id": spk, "text": txt, "duration": "1.0", "gender": gender,
                            "scenario": "Extempore" if j == 0 else "Read", "snr": 18.0, "cer": 0.05,
                            "audio": {"bytes": wav_bytes(180 + (k + j) % 60, seconds=1.0), "path": None},
                        })
                write_parquet(ivr_src / f"{cfg}/train-{si:05d}-of-00003.parquet", rows)

        # ---- synthetic Rasa train shards: first half female, second half male ----
        rasa_texts = {"ml": "മലയാളം ശൈലി വാചകം", "hi": "हिंदी शैली वाक्य"}
        for code in b_langs:
            cfg = LANG_BY_CODE[code]["config"]
            for si in range(4):
                rows = []
                gender_shard = "Female" if si < 2 else "Male"
                if si in (0, 2):
                    rows.append({
                        "filename": f"POISON_{si}.wav", "text": poison_eval_text[code],
                        "language": code, "gender": gender_shard, "style": "HAPPY", "duration": "2.2",
                        "audio": {"bytes": wav_bytes(240, seconds=2.2), "path": None},
                    })
                for style in STYLES:
                    # 12 clips per group so quota (per_group 3 + dev 2 + spares 1 = 6) is met from 1 shard/gender.
                    for j in range(12):
                        rows.append({
                            "filename": f"{code}_{gender_shard}_{style}_{si}_{j}.wav",
                            "text": f"{rasa_texts[code]} {gender_shard} {style} {si} {j}",
                            "language": code, "gender": gender_shard, "style": style, "duration": "2.2",
                            "audio": {"bytes": wav_bytes(260 + j, seconds=2.2), "path": None},
                        })
                write_parquet(rasa_src / f"{cfg}/train-{si:05d}-of-00004.parquet", rows)

        # ---- synthetic eval exclusions + old probe/hash files ----
        eval_dir = tmp / "eval_frozen"
        eval_dir.mkdir()
        all_eval_hashes = [text_hash(poison_eval_text[c]) for c in a_langs] + [text_hash(f"spot {c} sentence 0") for c in OTHER_LANGS_SAMPLE]
        old_clone = ["OLD_CLONE_SPK"]
        forbidden = ["FORBIDDEN_SPK", "OLD_CLONE_SPK"]
        exclusions = {
            "schema_version": 1,
            "eval_malayalam_probe_text_hashes": [text_hash(poison_eval_text["ml"])],
            "spotcheck_probe_text_hashes": [text_hash(f"spot {c} sentence 0") for c in OTHER_LANGS_SAMPLE],
            "all_eval_text_hashes": sorted(all_eval_hashes),
            "eval_clone_speakers": [],
            "old_clone_speakers": old_clone,
            "forbidden_stage_a_speakers": forbidden,
            "eval_clip_ids": sorted(poison_eval_clip.values()),
            "old_text_hashes": sorted([text_hash(poison_old_text[c]) for c in a_langs]),
            "old_probe_clip_hints": [],
        }
        (eval_dir / "exclusions.json").write_text(json.dumps(exclusions, ensure_ascii=False, indent=2), encoding="utf-8")
        old_probes_f = tmp / "old_probes.json"
        old_probes_f.write_text(json.dumps([{
            "id": "old_1", "kind": "clone", "speaker_id": "OLD_CLONE_SPK",
            "ref_text": "പഴയ പ്രോബ് ഒന്ന്", "target_text": "പഴയ പ്രോബ് രണ്ട്",
            "ref_audio": "/x/a.wav", "target_wav": "/x/b.wav",
        }], ensure_ascii=False), encoding="utf-8")
        old_hashes_f = tmp / "old_train_hashes.json"
        old_hashes_f.write_text(json.dumps({"all": [text_hash(poison_old_text["ml"])]}), encoding="utf-8")

        out_dir = tmp / "data_v2"
        ns_kwargs = dict(DEFAULTS)
        ns_kwargs.update(dict(
            out=str(out_dir), eval_dir=str(eval_dir), frozen_config=None,
            old_probes=str(old_probes_f), old_train_hashes=str(old_hashes_f),
            slice_manifest=str(slice_manifest_f), prepare_script=DEFAULT_PREPARE_SCRIPT,
            stage_a_langs=a_langs, stage_b_langs=b_langs,
            stage_a_target_hours=0.30, stage_a_min_hours=0.02, stage_a_max_hours=0.60,
            stage_a_min_speakers=40, stage_a_shards_per_lang=1, stage_a_max_per_speaker=4,
            stage_b_per_group=3, stage_b_spares=1, stage_b_dev_probes=2, stage_b_max_share=0.30,
            stage_b_max_shards_per_gender=2, dev_fraction=0.05, dev_min_speakers=4,
            total_max_hours=5.0, decode_workers=4, audio_batch_size=64,
            cache_dir=None, ivr_source_dir=str(ivr_src), rasa_source_dir=str(rasa_src),
            delete_shards=True, revision_pin=True, offline=True, force=True, self_test=False,
        ))
        ns = argparse.Namespace(**ns_kwargs)
        rc = build(ns)
        assert rc == 0
        manifest = load_json(out_dir / "manifest.json")
        audit = manifest["audit"]
        assert audit["ok"], audit
        counts = audit["counts"]
        assert counts["stage_a_dev_speakers"] >= 4, counts
        assert counts["stage_a_dev_pair_ready_speakers"] >= 4, counts
        assert counts["stage_b_train_share"] <= 0.30 + 1e-9, counts
        # Poison rows must never appear anywhere.
        train_rows = load_jsonl(out_dir / "train" / "metadata.jsonl")
        dev_rows = load_jsonl(out_dir / "dev" / "metadata.jsonl")
        all_rows = train_rows + dev_rows
        bad_speakers = {"EVAL_TEXT_SPK", "OLD_TEXT_SPK", "FORBIDDEN_SPK", "EVAL_CLIP_SPK", "BAD_SNR_SPK"}
        assert not (bad_speakers & {r["speaker_id"] for r in all_rows}), "poison speaker leaked"
        assert not (set(all_eval_hashes) & {r["text_sha256"] for r in all_rows}), "frozen eval text leaked"
        assert text_hash(poison_old_text["ml"]) not in {r["text_sha256"] for r in all_rows}
        assert not (set(poison_eval_clip.values()) & {r["clip_id"] for r in all_rows})
        # Stage A train/dev speakers disjoint; Stage B covers all styles/genders for both langs.
        a_tr = {r["speaker_id"] for r in train_rows if r["source_stage"] == "stage_a"}
        a_dv = {r["speaker_id"] for r in dev_rows if r["source_stage"] == "stage_a"}
        assert a_tr and a_dv and not (a_tr & a_dv)
        b_groups = Counter((r["language"], r["style"], r["gender"]) for r in train_rows if r["source_stage"] == "stage_b")
        assert len(b_groups) == len(b_langs) * len(STYLES) * len(GENDERS), len(b_groups)
        dev_probes = load_json(out_dir / "dev" / "dev_probes.json")
        assert any(p["kind"] == "clone" for p in dev_probes) and any(p["kind"] == "style" for p in dev_probes), dev_probes
        # F5 layout exists and matches row count.
        assert (out_dir / "train" / "duration.json").is_file()
        assert (out_dir / "train" / "raw").is_dir()
        stats = load_json(out_dir / "train" / "stats.json")
        assert stats["rows"] == len(train_rows) and not stats["dropped"], stats
        # Re-running without --force must refuse to overwrite.
        try:
            ns2 = argparse.Namespace(**vars(ns))
            ns2.force = False
            build(ns2)
            raise AssertionError("build() should refuse a non-empty output dir without --force")
        except SystemExit:
            pass
        # Pure selection/cap invariants: cap trims balanced and enforces share.
        fake_a = [{"duration": 1.0}] * 300
        fake_b = []
        for lang in ("ml", "hi"):
            for style in STYLES:
                for gender in GENDERS:
                    for j in range(8):
                        fake_b.append({"language": lang, "style": style, "gender": gender, "clip_id": f"{lang}:{style}:{gender}:{j}", "duration": 2.0})
        kept, removed, cap = enforce_stage_b_share(fake_a, fake_b, 0.15)
        assert cap["share_after"] <= 0.15 + 1e-9, cap
        assert len(kept) + len(removed) == len(fake_b)
        gcounts = Counter((r["language"], r["style"], r["gender"]) for r in kept)
        assert max(gcounts.values()) - min(gcounts.values()) <= 1
        assert len(gcounts) == 40
        # dev_group_keys_for_lang: per-language balance 2F/2M for default 4 dev probes.
        for li in range(len(LANG_BY_CODE)):
            keys = dev_group_keys_for_lang(li, 4)
            assert len(set(keys)) == 4
            assert Counter(g for _s, g in keys) == Counter({"Female": 2, "Male": 2}), keys
        # audit catches a tampered leak.
        tampered = [dict(r) for r in dev_rows[:1]]
        tampered[0]["text"] = poison_eval_text[dev_rows[0]["language"]]
        tampered[0]["text_sha256"] = text_hash(tampered[0]["text"])
        bad_audit = audit_v2_data(train_rows, tampered, exclusions, old_exclusions(old_probes_f, old_hashes_f), args=ns)
        assert not bad_audit["ok"], bad_audit
    print("SELF-TEST OK: build_v2_data exclusions, splits, cap, dev probes, F5 prep and audit verified.")
    return 0


OTHER_LANGS_SAMPLE = ["hi", "ta"]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="/content/voxforge-v2/data_v2", help="Output data directory")
    ap.add_argument("--eval-dir", default="/content/voxforge-v2/eval_frozen", help="Frozen v2 eval directory")
    ap.add_argument("--frozen-config", default=None, help="Pre-registered config JSON; verifies eval freeze against it")
    ap.add_argument("--old-probes", default=DEFAULT_OLD_PROBES)
    ap.add_argument("--old-train-hashes", default=DEFAULT_OLD_HASHES)
    ap.add_argument("--slice-manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--prepare-script", default=DEFAULT_PREPARE_SCRIPT)
    ap.add_argument("--stage-a-langs", default=",".join(DEFAULT_STAGE_A_LANGS))
    ap.add_argument("--stage-b-langs", default=",".join(DEFAULT_STAGE_B_LANGS))
    for key, val in DEFAULTS.items():
        if isinstance(val, bool):
            ap.add_argument(f"--{key.replace('_', '-')}", type=int, default=int(val))
        elif isinstance(val, float):
            ap.add_argument(f"--{key.replace('_', '-')}", type=float, default=val)
        else:
            ap.add_argument(f"--{key.replace('_', '-')}", type=int, default=val)
    ap.add_argument("--decode-workers", type=int, default=8)
    ap.add_argument("--audio-batch-size", type=int, default=64)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--ivr-source-dir", default=None)
    ap.add_argument("--rasa-source-dir", default=None)
    ap.add_argument("--delete-shards", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--revision-pin", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    args.stage_a_langs = [c.strip() for c in args.stage_a_langs.split(",") if c.strip()]
    args.stage_b_langs = [c.strip() for c in args.stage_b_langs.split(",") if c.strip()]
    return args


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    if args.self_test:
        return _selftest(args)
    return build(args)


if __name__ == "__main__":
    raise SystemExit(main())
