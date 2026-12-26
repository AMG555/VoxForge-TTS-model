#!/usr/bin/env python3
"""Freeze the fresh IndicF5 v2 held-out evaluation before any v2 training.

Builds, from gated test shards + held-out IndicVoices-R train shards 26+:
  * 64 Malayalam clone probes (32 speakers, 16 F + 16 M, 2 probes/speaker)
  * 120 Malayalam style probes (10 styles x 2 Rasa voices x 6 probes by default)
  * 50 retention spot-check probes (5 probes x the other 10 IndicF5 languages)

Strictly excludes every v1 probe/training transcript and v1 clone speaker, writes
frozen manifests + SHA-256 hashes, and refuses to silently overwrite an existing
freeze. No audio is committed to git (WAVs stay in the output directory).

Run on CPU (Colab session 0 or local):
  python train/freeze_v2_eval.py --out-dir /content/voxforge-v2/eval_frozen

No network / token needed for the synthetic self-test:
  python train/freeze_v2_eval.py --self-test
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from typing import Any

from v2_common import (
    GENDERS,
    LANG_BY_CODE,
    OTHER_LANG_CODES,
    STYLES,
    as_float,
    atomic_write_json,
    atomic_write_text,
    audit_eval_probes,
    compute_freeze_sha256,
    decode_to_mono_24k,
    extract_audio_bytes,
    get_token,
    load_json,
    load_slice_manifest,
    log,
    norm_text,
    old_exclusions,
    sha256_file,
    text_hash,
    verify_eval_freeze,
    write_wav_from_bytes,
)

DEFAULT_OLD_PROBES = "train/stage_ab_expanded_evidence/current_run/eval/probes.json"
DEFAULT_OLD_HASHES = "train/stage_ab_expanded_evidence/current_run/eval/train_text_hashes.json"
DEFAULT_MANIFEST = "train/slice_manifest.json"


class ShardFetcher:
    def __init__(self, source_dir: pathlib.Path | None, cache_dir: pathlib.Path, token: str | None, allow_unpinned: bool):
        self.source_dir = source_dir
        self.cache_dir = cache_dir
        self.token = token
        self.allow_unpinned = allow_unpinned
        self.downloaded: set[pathlib.Path] = set()
        cache_dir.mkdir(parents=True, exist_ok=True)

    def get(self, repo_id: str, rel_path: str, revision: str) -> pathlib.Path:
        if self.source_dir is not None:
            p = self.source_dir / rel_path
            if not p.is_file():
                raise FileNotFoundError(f"cached shard missing under --source-dir: {p}")
            return p
        from huggingface_hub import hf_hub_download

        local_existing = self.cache_dir / rel_path
        if local_existing.is_file() and local_existing.stat().st_size > 1000:
            return local_existing
        kwargs = dict(
            repo_id=repo_id,
            repo_type="dataset",
            filename=rel_path,
            token=self.token,
            local_dir=str(self.cache_dir),
        )
        try:
            path = pathlib.Path(hf_hub_download(revision=revision, **kwargs))
        except Exception as exc:
            if not self.allow_unpinned:
                raise RuntimeError(
                    f"failed to download pinned {repo_id}@{revision} {rel_path}: {exc}. "
                    "Check gated terms are accepted for this token; pass --allow-unpinned only as a deliberate fallback."
                ) from exc
            log(f"WARN pinned revision {revision} failed for {rel_path}; retrying unpinned main")
            path = pathlib.Path(hf_hub_download(**kwargs))
        self.downloaded.add(path.resolve())
        return path

    def release(self, path: pathlib.Path, *, delete_shards: bool) -> None:
        if self.source_dir is not None or not delete_shards:
            return
        try:
            if path.resolve() in self.downloaded and path.exists():
                path.unlink()
        except OSError as exc:
            log(f"WARN could not delete shard {path}: {exc}")


def read_table_rows(path: pathlib.Path, columns: list[str]):
    """Yield (row_index, dict) streaming over parquet without loading the audio column."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(path))
    available = set(pf.schema_arrow.names)
    cols = [c for c in columns if c in available]
    if "text" not in available:
        raise RuntimeError(f"parquet has no 'text' column: {path} schema={pf.schema_arrow.names}")
    idx = 0
    for batch in pf.iter_batches(batch_size=256, columns=cols):
        for row in batch.to_pylist():
            yield idx, row
            idx += 1


def read_audio_rows(path: pathlib.Path, wanted: set[int], batch_size: int = 64) -> dict[int, tuple[bytes | None, str | None]]:
    """Return row_index -> (audio bytes, error) only for wanted indices."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(path))
    if "audio" not in pf.schema_arrow.names:
        raise RuntimeError(f"parquet has no 'audio' column: {path}")
    out: dict[int, tuple[bytes | None, str | None]] = {}
    idx = 0
    remaining = set(wanted)
    for batch in pf.iter_batches(batch_size=batch_size, columns=["audio"]):
        rows = batch.to_pylist()
        for row in rows:
            if idx in remaining:
                remaining.discard(idx)
                data = extract_audio_bytes(row.get("audio"))
                if data is None:
                    out[idx] = (None, "missing audio bytes/path")
                else:
                    out[idx] = (data, None)
            idx += 1
        if not remaining:
            break
    for idx in remaining:
        out[idx] = (None, "row index not found")
    return out


def normalize_rasa_row(row: dict[str, Any], row_index: int, *, shard_rel: str, split: str) -> dict[str, Any] | None:
    text = norm_text(row.get("text"))
    if len(text) < 5:
        return None
    dur = as_float(row.get("duration"))
    if dur is not None and not (1.95 <= dur <= 8.05):
        return None
    style = str(row.get("style") or row.get("scenario") or "").strip().upper()
    gender = str(row.get("gender") or "").strip()
    if style not in STYLES or gender not in GENDERS:
        return None
    return {
        "text": text,
        "text_sha256": text_hash(text),
        "style": style,
        "gender": gender,
        "duration_meta": dur,
        "filename": str(row.get("filename") or ""),
        "clip_id": f"rasa:{shard_rel}:{row_index}",
        "source_shard": shard_rel,
        "row_index": row_index,
    }


def materialize_style_group(
    plans: dict[tuple[str, str], list[dict[str, Any]]],
    *,
    out_dir: pathlib.Path,
    audio_dir: pathlib.Path,
    rows_audio: dict[tuple[str, int], tuple[bytes | None, str | None]],
) -> None:
    """Decode selected candidate clips into WAVs in parallel, then fill plans with (path, dur, sha)."""
    def one(c: dict[str, Any]):
        data, err = rows_audio.get((c["source_shard"], c["row_index"]), (None, "not fetched"))
        if err or data is None:
            return False, err or "no audio"
        safe_style = c["style"].lower()
        name = f"style_v2_{safe_style}_{c['gender'].lower()}_{c['row_index']}_{c['text_sha256'][:8]}.wav"
        wav_path = audio_dir / name
        try:
            dur, sha = write_wav_from_bytes(wav_path, data)
            if not (1.95 <= dur <= 8.05):
                raise RuntimeError(f"decoded duration {dur} out of [1.95, 8.05]")
            c["wav_path"] = wav_path.resolve()
            c["wav_rel"] = str(wav_path.relative_to(out_dir)).replace("\\", "/")
            c["duration"] = dur
            c["wav_sha256"] = sha
            return True, None
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    flat = [(key, c) for key, items in plans.items() for c in items]
    # Materialize concurrently; preserve plan order per group by writing results back on candidates.
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(lambda kc: one(kc[1]), flat))
    failures = 0
    for (key, c), (ok, err) in zip(flat, results):
        c["_ok"] = ok
        c["_err"] = err
        if not ok:
            failures += 1
    if failures:
        log(f"WARN style candidate decode failures: {failures}/{len(flat)} (will use spares / fail if short)")


def build_style_probes(
    args: argparse.Namespace,
    fetcher: ShardFetcher,
    manifest: dict[str, Any],
    old: dict[str, Any],
    out_dir: pathlib.Path,
    man: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (probes, used_rasa_candidates_by_shard) and write style WAVs."""
    ml = man["ml"]
    n_test = int(ml["stages"]["heldout_style"]["matching_shards"])
    rasa_rev = manifest["datasets"]["rasa"]["revision"]
    old_all = set(old["text_hashes"]) | set(old["train_text_hashes"])
    audio_dir = out_dir / "audio" / "style"
    audio_dir.mkdir(parents=True, exist_ok=True)

    shard_paths: dict[str, pathlib.Path] = {}
    candidates_by_group: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    seen_hashes: set[str] = set()
    seen_clips: set[str] = set()
    for si in range(n_test):
        rel = f"Malayalam/test-{si:05d}-of-{n_test:05d}.parquet"
        path = fetcher.get("ai4bharat/Rasa", rel, rasa_rev)
        shard_paths[rel] = path
        count = 0
        for idx, row in read_table_rows(path, ["filename", "text", "gender", "style", "duration"]):
            c = normalize_rasa_row(row, idx, shard_rel=rel, split="test")
            if c is None:
                continue
            if c["text_sha256"] in old_all or c["text_sha256"] in seen_hashes:
                continue
            if c["clip_id"] in old["clip_hints"] or c["clip_id"] in seen_clips:
                continue
            seen_hashes.add(c["text_sha256"])
            seen_clips.add(c["clip_id"])
            c["_shard_path"] = path
            candidates_by_group[(c["style"], c["gender"])].append(c)
            count += 1
        log(f"style scan {rel}: kept {count} candidates (total {len(seen_clips)})")

    required_per_group = args.style_per_group * 2
    need_each = required_per_group + args.spares
    deficits = []
    for style in STYLES:
        for gender in GENDERS:
            have = len(candidates_by_group[(style, gender)])
            if have < required_per_group:
                deficits.append(f"{style}/{gender}: {have} < {required_per_group}")
    if deficits:
        raise RuntimeError("style candidate pool too small after exclusions: " + "; ".join(deficits))

    rng = random.Random(args.seed)
    plans: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for style in STYLES:
        for gender in GENDERS:
            items = list(candidates_by_group[(style, gender)])
            rng.shuffle(items)
            plans[(style, gender)] = items[:need_each]

    # Fetch audio only for planned rows, grouped by shard.
    wanted_by_shard: dict[str, set[int]] = defaultdict(set)
    for items in plans.values():
        for c in items:
            wanted_by_shard[c["source_shard"]].add(c["row_index"])
    rows_audio: dict[tuple[str, int], tuple[bytes | None, str | None]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(read_audio_rows, shard_paths[rel], idxs): rel for rel, idxs in wanted_by_shard.items()}
        for fut in concurrent.futures.as_completed(futs):
            rel = futs[fut]
            for idx, val in fut.result().items():
                rows_audio[(rel, idx)] = val
    materialize_style_group(plans, out_dir=out_dir, audio_dir=audio_dir, rows_audio=rows_audio)

    probes: list[dict[str, Any]] = []
    for style in STYLES:
        for gender in GENDERS:
            good = [c for c in plans[(style, gender)] if c.get("_ok")]
            if len(good) < required_per_group:
                bad = [c.get("_err") for c in plans[(style, gender)] if not c.get("_ok")]
                raise RuntimeError(
                    f"style probes {style}/{gender}: only {len(good)} decodable clips < {required_per_group}; "
                    f"failures sample={bad[:3]}"
                )
            chosen = good[:required_per_group]
            for j in range(args.style_per_group):
                ref, tgt = chosen[2 * j], chosen[2 * j + 1]
                assert ref["text_sha256"] != tgt["text_sha256"]
                pid = f"v2_style_{style.lower()}_{gender.lower()}_{j:02d}"
                probes.append({
                    "id": pid,
                    "kind": "style",
                    "split": "heldout_test",
                    "language": "ml",
                    "language_name": "Malayalam",
                    "style": style,
                    "gender": gender,
                    "speaker_id": f"rasa_{gender.lower()}",
                    "speaker_id_proxy": True,
                    "ref_audio": str(ref["wav_path"]),
                    "target_wav": str(tgt["wav_path"]),
                    "ref_audio_rel": ref["wav_rel"],
                    "target_audio_rel": tgt["wav_rel"],
                    "ref_text": ref["text"],
                    "target_text": tgt["text"],
                    "ref_text_sha256": ref["text_sha256"],
                    "target_text_sha256": tgt["text_sha256"],
                    "ref_clip_id": ref["clip_id"],
                    "target_clip_id": tgt["clip_id"],
                    "ref_wav_sha256": ref["wav_sha256"],
                    "target_wav_sha256": tgt["wav_sha256"],
                    "ref_row_index": ref["row_index"],
                    "target_row_index": tgt["row_index"],
                    "source_dataset": "ai4bharat/Rasa",
                    "source_shard": "Malayalam/test-*",
                    "ref_shard": ref["source_shard"],
                    "target_shard": tgt["source_shard"],
                })
    for rel, path in shard_paths.items():
        fetcher.release(path, delete_shards=args.delete_shards)
    return probes, []


def build_clone_probes(
    args: argparse.Namespace,
    fetcher: ShardFetcher,
    manifest: dict[str, Any],
    old: dict[str, Any],
    out_dir: pathlib.Path,
    man: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Mine held-out clone speakers from IndicVoices-R Malayalam train shards 26+."""
    ml = man["ml"]
    n_shards = int(ml["stages"]["stage_a_clone"]["matching_shards"])
    ivr_rev = manifest["datasets"]["indicvoices_r"]["revision"]
    old_all = set(old["text_hashes"]) | set(old["train_text_hashes"])
    old_clone_speakers = set(old["clone_speakers"])
    audio_dir = out_dir / "audio" / "clone"
    audio_dir.mkdir(parents=True, exist_ok=True)

    if args.clone_speakers % 2 != 0:
        raise SystemExit("ERROR: --clone-speakers must be even (balanced across genders)")
    quota_per_gender = args.clone_speakers // 2
    picked: dict[str, dict[str, Any]] = {}
    picked_by_gender: Counter[str] = Counter()
    used_text_hashes: set[str] = set(old_all)
    start = args.clone_start_shard
    end = min(n_shards, start + args.clone_max_shards)

    for si in range(start, end):
        if picked_by_gender["Female"] >= quota_per_gender and picked_by_gender["Male"] >= quota_per_gender:
            break
        rel = f"Malayalam/train-{si:05d}-of-{n_shards:05d}.parquet"
        path = fetcher.get("ai4bharat/indicvoices_r", rel, ivr_rev)
        by_speaker: dict[str, list[dict[str, Any]]] = defaultdict(list)
        meta_by_row: dict[int, dict[str, Any]] = {}
        scanned = 0
        for idx, row in read_table_rows(path, ["speaker_id", "text", "duration", "gender", "scenario", "task_name"]):
            scanned += 1
            spk = str(row.get("speaker_id") or row.get("speakerID") or "").strip()
            gender = str(row.get("gender") or "").strip()
            if not spk or spk in old_clone_speakers or spk in picked or gender not in GENDERS:
                continue
            if picked_by_gender[gender] >= quota_per_gender:
                continue
            text = norm_text(row.get("text"))
            if len(text) < 5:
                continue
            th = text_hash(text)
            if th in used_text_hashes:
                continue
            dur = as_float(row.get("duration"))
            if dur is not None and not (1.95 <= dur <= 10.05):
                continue
            cand = {
                "speaker_id": spk,
                "gender": gender,
                "text": text,
                "text_sha256": th,
                "duration_meta": dur,
                "row_index": idx,
                "style": str(row.get("scenario") or row.get("task_name") or "Extempore"),
                "source_shard": rel,
            }
            by_speaker[spk].append(cand)
            meta_by_row[idx] = cand
        # Eligible speakers in this shard: >= 4 clips with distinct texts.
        eligible = []
        for spk, items in by_speaker.items():
            uniq: dict[str, dict[str, Any]] = {}
            for c in items:
                uniq.setdefault(c["text_sha256"], c)
            if len(uniq) >= 4:
                eligible.append((spk, list(uniq.values())))
        eligible.sort(key=lambda kv: kv[0])
        # Only decode enough speakers to fill remaining quota (with a few spares).
        to_decode: list[tuple[str, list[dict[str, Any]]]] = []
        reserve = {g: quota_per_gender - picked_by_gender[g] for g in GENDERS}
        for spk, items in eligible:
            g = items[0]["gender"]
            if reserve[g] <= 0:
                continue
            if len(to_decode) >= sum(max(0, v) for v in reserve.values()) + 8:
                break
            to_decode.append((spk, items))
            reserve[g] -= 1
        if to_decode:
            wanted = {c["row_index"] for _spk, items in to_decode for c in items}
            audio_map = read_audio_rows(path, wanted)
            for spk, items in to_decode:
                g = items[0]["gender"]
                if picked_by_gender[g] >= quota_per_gender:
                    continue
                good: list[dict[str, Any]] = []
                seen_local: set[str] = set()
                for c in items:
                    if len(good) >= 4:
                        break
                    if c["text_sha256"] in seen_local:
                        continue
                    data, err = audio_map.get(c["row_index"], (None, "not fetched"))
                    if err or data is None:
                        continue
                    name = f"clone_v2_{spk}_{si:05d}_{c['row_index']}_{c['text_sha256'][:8]}.wav"
                    try:
                        dur, sha = write_wav_from_bytes(audio_dir / name, data)
                        if not (1.95 <= dur <= 10.05):
                            raise RuntimeError(f"decoded duration {dur} out of [1.95, 10.05]")
                    except Exception as exc:
                        log(f"WARN clone candidate {spk} row {c['row_index']} failed: {type(exc).__name__}: {exc}")
                        continue
                    seen_local.add(c["text_sha256"])
                    good.append({**c, "wav_path": (audio_dir / name).resolve(),
                                 "wav_rel": str((audio_dir / name).relative_to(out_dir)).replace("\\", "/"),
                                 "duration": dur, "wav_sha256": sha})
                if len(good) < 4:
                    continue
                # Re-check global uniqueness before committing this speaker.
                if any(c["text_sha256"] in used_text_hashes for c in good[:4]):
                    continue
                picked[spk] = {"gender": g, "clips": good[:4]}
                picked_by_gender[g] += 1
                for c in good[:4]:
                    used_text_hashes.add(c["text_sha256"])
                log(
                    f"clone speaker picked {spk} ({g}) on shard {si}: "
                    f"{len(picked)}/{args.clone_speakers} (F={picked_by_gender['Female']} M={picked_by_gender['Male']})"
                )
        log(f"clone scan shard {si}: rows={scanned} eligible_new={len(eligible)} picked={len(picked)}/{args.clone_speakers}")
        fetcher.release(path, delete_shards=args.delete_shards)
        if picked_by_gender["Female"] >= quota_per_gender and picked_by_gender["Male"] >= quota_per_gender:
            break

    if len(picked) < args.clone_speakers:
        raise RuntimeError(
            f"only found {len(picked)}/{args.clone_speakers} valid clone speakers "
            f"(F={picked_by_gender['Female']}, M={picked_by_gender['Male']}) in shards {start}..{end - 1} of {n_shards}. "
            "Increase --clone-max-shards (and make sure gated access works)."
        )
    probes: list[dict[str, Any]] = []
    for spk in sorted(picked):
        clips = picked[spk]["clips"]
        gender = picked[spk]["gender"]
        for j in range(2):
            ref, tgt = clips[2 * j], clips[2 * j + 1]
            pid = f"v2_clone_{spk}_{j:02d}"
            probes.append({
                "id": pid,
                "kind": "clone",
                "split": "train_heldout_speaker",
                "language": "ml",
                "language_name": "Malayalam",
                "style": ref["style"],
                "gender": gender,
                "speaker_id": spk,
                "ref_audio": str(ref["wav_path"]),
                "target_wav": str(tgt["wav_path"]),
                "ref_audio_rel": ref["wav_rel"],
                "target_audio_rel": tgt["wav_rel"],
                "ref_text": ref["text"],
                "target_text": tgt["text"],
                "ref_text_sha256": ref["text_sha256"],
                "target_text_sha256": tgt["text_sha256"],
                "ref_clip_id": f"indicvoices_r:{ref['source_shard']}:{ref['row_index']}",
                "target_clip_id": f"indicvoices_r:{tgt['source_shard']}:{tgt['row_index']}",
                "ref_wav_sha256": ref["wav_sha256"],
                "target_wav_sha256": tgt["wav_sha256"],
                "ref_row_index": ref["row_index"],
                "target_row_index": tgt["row_index"],
                "source_dataset": "ai4bharat/indicvoices_r",
                "source_shard": ref["source_shard"],
                "target_source_shard": tgt["source_shard"],
            })
    # Safety: exactly 2 probes per speaker and no duplicate clip use.
    clip_ids = [c for p in probes for c in (p["ref_clip_id"], p["target_clip_id"])]
    if len(clip_ids) != len(set(clip_ids)):
        raise RuntimeError("gum: duplicate clone clip ids after probe assembly")
    return probes


def build_spotcheck_probes(
    args: argparse.Namespace,
    fetcher: ShardFetcher,
    manifest: dict[str, Any],
    old: dict[str, Any],
    out_dir: pathlib.Path,
    man: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build small retention prompts for the other 10 IndicF5 languages from Rasa test shards."""
    rasa_rev = manifest["datasets"]["rasa"]["revision"]
    old_all = set(old["text_hashes"]) | set(old["train_text_hashes"])
    used_hashes: set[str] = set(old_all)
    probes: list[dict[str, Any]] = []
    for code in args.spotcheck_langs:
        if code not in LANG_BY_CODE or code == "ml":
            raise SystemExit(f"ERROR: invalid spot-check language code: {code}")
        lang = LANG_BY_CODE[code]
        config = lang["config"]
        n_test = int(man[code]["stages"]["heldout_style"]["matching_shards"])
        need = args.spot_per_language * 2
        audio_dir = out_dir / "audio" / "spotcheck" / code
        audio_dir.mkdir(parents=True, exist_ok=True)
        selected: list[dict[str, Any]] = []
        for si in range(n_test):
            if len(selected) >= need:
                break
            rel = f"{config}/test-{si:05d}-of-{n_test:05d}.parquet"
            path = fetcher.get("ai4bharat/Rasa", rel, rasa_rev)
            cands = []
            seen_local: set[str] = set()
            for idx, row in read_table_rows(path, ["filename", "text", "gender", "style", "duration"]):
                c = normalize_rasa_row(row, idx, shard_rel=rel, split="test")
                if c is None:
                    continue
                if c["text_sha256"] in used_hashes or c["text_sha256"] in seen_local:
                    continue
                seen_local.add(c["text_sha256"])
                cands.append(c)
            rng = random.Random(args.seed + 1000 + OTHER_LANG_CODES.index(code) * 31 + si)
            rng.shuffle(cands)
            wanted_c = cands[: max(0, need - len(selected)) + args.spares]
            if wanted_c:
                audio_map = read_audio_rows(path, {c["row_index"] for c in wanted_c})
                for c in wanted_c:
                    if len(selected) >= need:
                        break
                    data, err = audio_map.get(c["row_index"], (None, "not fetched"))
                    if err or data is None:
                        continue
                    name = f"spot_{code}_s{si:02d}_r{c['row_index']}_{c['text_sha256'][:8]}.wav"
                    try:
                        dur, sha = write_wav_from_bytes(audio_dir / name, data)
                        if not (1.95 <= dur <= 8.05):
                            raise RuntimeError(f"decoded duration {dur} out of [1.95, 8.05]")
                    except Exception as exc:
                        log(f"WARN spotcheck {code} row {c['row_index']} failed: {type(exc).__name__}: {exc}")
                        continue
                    if c["text_sha256"] in used_hashes:
                        continue
                    used_hashes.add(c["text_sha256"])
                    selected.append({
                        **c,
                        "wav_path": (audio_dir / name).resolve(),
                        "wav_rel": str((audio_dir / name).relative_to(out_dir)).replace("\\", "/"),
                        "duration": dur,
                        "wav_sha256": sha,
                    })
            fetcher.release(path, delete_shards=args.delete_shards)
        if len(selected) < need:
            raise RuntimeError(
                f"spotcheck {code} ({config}): only {len(selected)}/{need} decodable clips in {n_test} test shards"
            )
        for j in range(args.spot_per_language):
            ref, tgt = selected[2 * j], selected[2 * j + 1]
            probes.append({
                "id": f"v2_spot_{code}_{j:02d}",
                "kind": "spotcheck",
                "split": "heldout_test",
                "language": code,
                "language_name": lang["name"],
                "style": ref["style"],
                "gender": ref["gender"],
                "speaker_id": f"rasa_{ref['gender'].lower()}",
                "speaker_id_proxy": True,
                "ref_audio": str(ref["wav_path"]),
                "target_wav": str(tgt["wav_path"]),
                "ref_audio_rel": ref["wav_rel"],
                "target_audio_rel": tgt["wav_rel"],
                "ref_text": ref["text"],
                "target_text": tgt["text"],
                "ref_text_sha256": ref["text_sha256"],
                "target_text_sha256": tgt["text_sha256"],
                "ref_clip_id": ref["clip_id"],
                "target_clip_id": tgt["clip_id"],
                "ref_wav_sha256": ref["wav_sha256"],
                "target_wav_sha256": tgt["wav_sha256"],
                "ref_row_index": ref["row_index"],
                "target_row_index": tgt["row_index"],
                "source_dataset": "ai4bharat/Rasa",
                "source_shard": ref["source_shard"],
                "target_source_shard": tgt["source_shard"],
            })
        log(f"spotcheck {code} ({config}): {args.spot_per_language} probes from {n_test} test shard(s)")
    return probes


def freeze(args: argparse.Namespace) -> int:
    out_dir = pathlib.Path(args.out_dir).resolve()
    if out_dir.exists():
        existing = [p for p in out_dir.iterdir() if p.name != ".gitignore"]
        if existing and not args.force:
            raise SystemExit(
                f"ERROR: output dir is not empty: {out_dir}. Frozen eval must not be silently overwritten; "
                "use a new --out-dir or pass --force deliberately."
            )
        if existing and args.force:
            log(f"WARN --force: removing existing frozen eval dir {out_dir}")
            shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source_dir = pathlib.Path(args.source_dir).resolve() if args.source_dir else None
    cache_dir = pathlib.Path(args.cache_dir).resolve() if args.cache_dir else (out_dir.parent / "v2_shard_cache")
    tok = None if (source_dir is not None and args.offline) else get_token(required=source_dir is None)
    fetcher = ShardFetcher(source_dir, cache_dir, tok, allow_unpinned=not args.revision_pin)
    manifest, man = load_slice_manifest(args.slice_manifest)
    old = old_exclusions(args.old_probes, args.old_train_hashes)
    log(
        f"old exclusions: probes={old['counts']['old_probes']} probe_hashes={old['counts']['old_probe_text_hashes']} "
        f"train_hashes={old['counts']['old_train_text_hashes']} old_clone_speakers={old['counts']['old_clone_speakers']}"
    )

    t0 = time.time()
    log(f"building style probes ({len(STYLES)} styles x 2 genders x {args.style_per_group} = {len(STYLES) * 2 * args.style_per_group})")
    style_probes, _ = build_style_probes(args, fetcher, manifest, old, out_dir, man)
    log(f"building clone probes ({args.clone_speakers} speakers from IV-R Malayalam train shards {args.clone_start_shard}+)")
    clone_probes = build_clone_probes(args, fetcher, manifest, old, out_dir, man)
    probes = style_probes + clone_probes
    log(f"building spotcheck probes ({len(args.spotcheck_langs)} languages x {args.spot_per_language})")
    spotcheck = build_spotcheck_probes(args, fetcher, manifest, old, out_dir, man)

    # Attach paths only for audit (do not persist _out_dir in JSON).
    audit = audit_eval_probes(probes, spotcheck, old, audio_root=out_dir)
    if not audit["ok"]:
        raise RuntimeError("frozen eval audit FAILED:\n  " + "\n  ".join(audit["errors"][:30]))
    # Extra exact-count checks so a silently truncated set cannot be frozen.
    expected_ml = len(STYLES) * 2 * args.style_per_group + args.clone_speakers * 2
    checks = {
        "malayalam_probe_count": len(probes) == expected_ml,
        "clone_probe_count": sum(p["kind"] == "clone" for p in probes) == args.clone_speakers * 2,
        "clone_speaker_count": audit["clone_speakers"] == args.clone_speakers,
        "clone_gender_balance": all(audit["clone_speakers_by_gender"].get(g, 0) == args.clone_speakers // 2 for g in GENDERS),
        "style_probe_count": sum(p["kind"] == "style" for p in probes) == len(STYLES) * 2 * args.style_per_group,
        "all_styles_present": set(audit["style_names"]) == set(STYLES),
        "spotcheck_count": len(spotcheck) == len(args.spotcheck_langs) * args.spot_per_language,
        "spotcheck_languages": audit["spotcheck_languages"] == sorted(args.spotcheck_langs),
    }
    failed_checks = [k for k, ok in checks.items() if not ok]
    if failed_checks:
        raise RuntimeError(f"frozen eval count checks FAILED: {failed_checks} audit={audit}")

    # Exclusions file consumed by build_v2_data.py (never excludes Rasa proxy voices from Rasa).
    all_probe_hashes = {p[k] for p in probes for k in ("ref_text_sha256", "target_text_sha256")}
    spot_hashes = {p[k] for p in spotcheck for k in ("ref_text_sha256", "target_text_sha256")}
    v2_clone_speakers = sorted({str(p["speaker_id"]) for p in probes if p["kind"] == "clone"})
    forbidden_stage_a = sorted(set(v2_clone_speakers) | set(old["clone_speakers"]))
    eval_clip_ids = sorted({p[k] for p in probes + spotcheck for k in ("ref_clip_id", "target_clip_id")})
    exclusions = {
        "schema_version": 1,
        "created_at_unix": time.time(),
        "eval_malayalam_probe_text_hashes": sorted(all_probe_hashes),
        "spotcheck_probe_text_hashes": sorted(spot_hashes),
        "all_eval_text_hashes": sorted(all_probe_hashes | spot_hashes),
        "eval_clone_speakers": v2_clone_speakers,
        "old_clone_speakers": sorted(old["clone_speakers"]),
        "forbidden_stage_a_speakers": forbidden_stage_a,
        "eval_clip_ids": eval_clip_ids,
        "old_text_hashes": sorted(set(old["text_hashes"]) | set(old["train_text_hashes"])),
        "old_probe_clip_hints": sorted(old["clip_hints"]),
        "counts": {
            "eval_malayalam_probe_text_hashes": len(all_probe_hashes),
            "spotcheck_probe_text_hashes": len(spot_hashes),
            "all_eval_text_hashes": len(all_probe_hashes | spot_hashes),
            "eval_clone_speakers": len(v2_clone_speakers),
            "forbidden_stage_a_speakers": len(forbidden_stage_a),
            "eval_clip_ids": len(eval_clip_ids),
            "old_text_hashes": len(set(old["text_hashes"]) | set(old["train_text_hashes"])),
        },
        "notes": [
            "Rasa proxy speaker ids (rasa_female/rasa_male) are intentionally NOT in forbidden_stage_a_speakers: Rasa has only two voices and its exclusion is by text/clip.",
            "forbidden_stage_a_speakers must be excluded from every IndicVoices-R train/dev row.",
            "all_eval_text_hashes and eval_clip_ids must be excluded from every v2 train/dev row in every language.",
        ],
    }

    frozen_config_info = None
    frozen_config_sha = None
    if args.frozen_config:
        cfg_path = pathlib.Path(args.frozen_config).resolve()
        frozen_config_info = {"path": str(cfg_path), "sha256": sha256_file(cfg_path)}
        frozen_config_sha = frozen_config_info["sha256"]

    probes_path = out_dir / "probes.json"
    spot_path = out_dir / "spotcheck_probes.json"
    ex_path = out_dir / "exclusions.json"
    audit_path = out_dir / "eval_disjointness_report.json"
    atomic_write_json(probes_path, probes)
    atomic_write_json(spot_path, spotcheck)
    atomic_write_json(ex_path, exclusions)
    atomic_write_json(audit_path, audit)

    manifest_out = {
        "schema_version": 1,
        "status": "FROZEN — do not edit; train/eval on this set once",
        "created_at_unix": time.time(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "out_dir": str(out_dir),
        "config": {
            "style_per_group": args.style_per_group,
            "clone_speakers": args.clone_speakers,
            "clone_start_shard": args.clone_start_shard,
            "clone_max_shards": args.clone_max_shards,
            "spot_per_language": args.spot_per_language,
            "spotcheck_langs": args.spotcheck_langs,
            "seed": args.seed,
        },
        "counts": {
            "malayalam_probes": len(probes),
            "clone_probes": sum(p["kind"] == "clone" for p in probes),
            "style_probes": sum(p["kind"] == "style" for p in probes),
            "clone_speakers": audit["clone_speakers"],
            "clone_speakers_by_gender": audit["clone_speakers_by_gender"],
            "spotcheck_probes": len(spotcheck),
            "spotcheck_languages": len(args.spotcheck_langs),
        },
        "source_revisions": {
            "ai4bharat/Rasa": manifest["datasets"]["rasa"]["revision"],
            "ai4bharat/indicvoices_r": manifest["datasets"]["indicvoices_r"]["revision"],
            "slice_manifest_sha256": sha256_file(pathlib.Path(args.slice_manifest)),
        },
        "old_exclusions": {"sources": old["sources"], "counts": old["counts"]},
        "frozen_config": frozen_config_info,
        "audit": audit,
        "checks": checks,
        "files_sha256": {
            "probes.json": sha256_file(probes_path),
            "spotcheck_probes.json": sha256_file(spot_path),
            "exclusions.json": sha256_file(ex_path),
            "eval_disjointness_report.json": sha256_file(audit_path),
        },
        "license_note": (
            "Evaluation audio is derived from CC-BY-4.0 datasets (ai4bharat/Rasa, ai4bharat/indicvoices_r); "
            "do not redistribute WAVs without attribution/terms; never upload to public repos."
        ),
    }
    manifest_out["freeze_sha256"] = compute_freeze_sha256(
        files_sha256=manifest_out["files_sha256"],
        config=manifest_out["config"],
        counts=manifest_out["counts"],
        source_revisions=manifest_out["source_revisions"],
        frozen_config_sha256=frozen_config_sha,
    )
    manifest_path = out_dir / "freeze_manifest.json"
    atomic_write_json(manifest_path, manifest_out)
    freeze_sha = sha256_file(manifest_path)
    atomic_write_text(out_dir / "v2_eval_freeze.sha256", f"{freeze_sha}  freeze_manifest.json\n")
    sums = "".join(
        f"{sha256_file(out_dir / name)}  {name}\n"
        for name in ("probes.json", "spotcheck_probes.json", "exclusions.json", "eval_disjointness_report.json", "freeze_manifest.json")
    )
    atomic_write_text(out_dir / "SHA256SUMS", sums)
    log(
        f"FROZEN eval written: {len(probes)} Malayalam probes "
        f"({sum(p['kind'] == 'clone' for p in probes)} clone, {sum(p['kind'] == 'style' for p in probes)} style) + "
        f"{len(spotcheck)} spotcheck probes; freeze_sha256={manifest_out['freeze_sha256'][:16]}...; "
        f"elapsed {time.time() - t0:.1f}s"
    )
    log(f"audit: {json.dumps(audit, ensure_ascii=False)}")
    return 0


# --------------------------------------------------------------------------- #
# Synthetic self-test (no network, no token, CPU only)
# --------------------------------------------------------------------------- #


def _make_wav_bytes(freq: float, seconds: float = 2.4, sr: int = 16000) -> bytes:
    import io

    import numpy as np

    from v2_common import TARGET_SR
    from scipy.signal import resample_poly

    t = np.arange(int(sr * seconds), dtype=np.float32) / sr
    # Add an envelope so RMS is non-zero and audio is not a pure constant.
    wave = 0.25 * np.sin(2 * np.pi * freq * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 1.7 * t))
    buf = io.BytesIO()
    sf_write(buf, wave, sr)
    return buf.getvalue()


def sf_write(buf, wave, sr):
    import soundfile as sf

    sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
    return buf


def _write_parquet(
    path: pathlib.Path,
    rows: list[dict[str, Any]],
    with_audio: bool = True,
    schema_cols: list[str] | None = None,
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        cols = schema_cols or ["text", "language", "gender", "style", "duration", "filename"]
        arrays = [pa.array([], type=pa.string()) for _ in cols]
        fields = [pa.field(c, pa.string()) for c in cols]
        if with_audio:
            audio_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
            arrays.append(pa.array([], type=audio_type))
            fields.append(pa.field("audio", audio_type))
        pq.write_table(pa.Table.from_arrays(arrays, schema=pa.schema(fields)), str(path))
        return
    data: dict[str, list[Any]] = {k: [r.get(k) for r in rows] for k in rows[0] if k != "audio"}
    arrays = [pa.array(data[k]) for k in data]
    fields = [pa.field(k, arrays[i].type) for i, k in enumerate(data)]
    if with_audio:
        audio_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
        audio_vals = [r.get("audio") for r in rows]
        arrays.append(pa.array(audio_vals, type=audio_type))
        fields.append(pa.field("audio", audio_type))
    table = pa.Table.from_arrays(arrays, schema=pa.schema(fields))
    pq.write_table(table, str(path))


def self_test(args: argparse.Namespace) -> int:
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v2_freeze_selftest_") as td:
        tmp = pathlib.Path(td)
        old_probes_f = tmp / "old_probes.json"
        old_hashes_f = tmp / "old_train_hashes.json"
        slice_manifest_f = tmp / "slice_manifest.json"
        # Minimal manifest with the real structure/names the script reads.
        languages = []
        for code in LANG_BY_CODE:
            cfg = LANG_BY_CODE[code]["config"]
            n_rasa = 8
            n_ivr = 40 if code == "ml" else 2
            languages.append({
                "code": code,
                "language": cfg,
                "stages": {
                    "stage_a_clone": {"matching_shards": n_ivr},
                    "heldout_style": {"matching_shards": n_rasa, "shard": f"{cfg}/test-00000-of-{n_rasa:05d}.parquet"},
                    "stage_b_style": {"matching_shards": n_rasa},
                },
            })
        slice_manifest_f.write_text(json.dumps({
            "schema_version": 1,
            "datasets": {"rasa": {"revision": "rev-rasa"}, "indicvoices_r": {"revision": "rev-ivr"}},
            "profiles": {}, "heldout_rules": {}, "languages": languages,
        }), encoding="utf-8")
        # Old probe: 1 clone speaker + 2 texts; old train hashes: 1 text.
        old_probes = [{
            "id": "old_clone_X", "kind": "clone", "speaker_id": "OLD_SPK", "gender": "Female",
            "style": "Extempore", "ref_text": "പഴയ വാചകം ഒന്ന്", "target_text": "പഴയ വാചകം രണ്ട്",
            "ref_audio": "/x/old_a.wav", "target_wav": "/x/old_b.wav",
        }]
        old_probes_f.write_text(json.dumps(old_probes, ensure_ascii=False), encoding="utf-8")
        old_hashes_f.write_text(json.dumps({"all": [text_hash("പഴയ ട്രെയിൻ വാചകം")]}), encoding="utf-8")

        rasa_src = tmp / "rasa_src"
        ivr_src = tmp / "ivr_src"
        # --- synthetic IndicVoices-R: shards 26-28 with extra speakers, 4 clips each ---
        global_row = 0
        for si in range(26, 29):
            rows = []
            n_spk = 8 if si < 28 else 4
            for k in range(n_spk):
                gender = "Female" if (si + k) % 2 == 0 else "Male"
                spk = f"V2_{gender[0]}_{si}_{k:02d}"
                if spk == "OLD_SPK":
                    continue
                for j in range(4):
                    global_row += 1
                    text = f"മലയാളം പുതിയ വാചകം {spk} {j}"
                    rows.append({
                        "speaker_id": spk, "text": text, "duration": "3.0", "gender": gender,
                        "scenario": "Extempore" if j % 2 else "Read",
                        "audio": {"bytes": _make_wav_bytes(200 + (global_row % 50)), "path": None},
                    })
            _write_parquet(ivr_src / f"Malayalam/train-{si:05d}-of-00040.parquet", rows)
        # Also make a shard 0-25 that must never be needed (old stage A territory).
        _write_parquet(ivr_src / "Malayalam/train-00000-of-00040.parquet", [
            {"speaker_id": "OLD_A_SPK", "text": f"പഴയ ട്രെയിൻ വാചകം {j}", "duration": "3.0",
             "gender": "Female", "scenario": "Extempore",
             "audio": {"bytes": _make_wav_bytes(300), "path": None}} for j in range(4)
        ])
        # --- synthetic Rasa Malayalam test: 2 shards x 10 styles x 2 genders x 22 clips ---
        for si in range(8):
            rows = []
            if si < 2:
                for style in STYLES:
                    for gender in GENDERS:
                        n_clips = 22 if si == 0 else 4
                        for j in range(n_clips):
                            # Seed old texts in the first clips to exercise exclusion.
                            text = (f"പഴയ വാചകം ഒന്ന്" if (si == 0 and style == "HAPPY" and gender == "Female" and j == 0)
                                    else f"പുതിയ ശൈലി വാചകം {style} {gender} {si} {j}")
                            rows.append({
                                "filename": f"MAL_{gender[0]}_{style}_{si}_{j}.wav", "text": text,
                                "language": "ml", "gender": gender, "style": style, "duration": "3.0",
                                "audio": {"bytes": _make_wav_bytes(180 + j), "path": None},
                            })
            _write_parquet(rasa_src / f"Malayalam/test-{si:05d}-of-00008.parquet", rows)
        # --- synthetic Rasa other languages: 1 test shard each, 12 clips ---
        for code in OTHER_LANG_CODES:
            cfg = LANG_BY_CODE[code]["config"]
            rows = []
            for j in range(12):
                style = STYLES[j % len(STYLES)]
                gender = GENDERS[j % 2]
                rows.append({
                    "filename": f"{code}_{j}.wav", "text": f"spot {code} sentence {j}",
                    "language": code, "gender": gender, "style": style, "duration": "3.0",
                    "audio": {"bytes": _make_wav_bytes(220 + j), "path": None},
                })
            _write_parquet(rasa_src / f"{cfg}/test-00000-of-00008.parquet", rows)

        out_dir = tmp / "eval_frozen"
        frozen_cfg = tmp / "frozen_config.json"
        frozen_cfg.write_text(json.dumps({"selftest_config": True}), encoding="utf-8")
        ns = argparse.Namespace(
            out_dir=str(out_dir), force=False, source_dir=None, cache_dir=None, offline=False,
            old_probes=str(old_probes_f), old_train_hashes=str(old_hashes_f),
            slice_manifest=str(slice_manifest_f), revision_pin=True, delete_shards=False,
            style_per_group=2, clone_speakers=4, clone_start_shard=26, clone_max_shards=3,
            spot_per_language=2, spotcheck_langs=list(OTHER_LANG_CODES), spares=2, seed=123,
            frozen_config=str(frozen_cfg),
            rasa_source_dir=str(rasa_src), ivr_source_dir=str(ivr_src), _selftest=True,
        )
        # Separate source roots for Rasa vs IV-R: ShardFetcher needs a tweak via wrapper below.
        orig_fetcher_get = ShardFetcher.get

        def routed_get(self, repo_id, rel_path, revision):
            if repo_id == "ai4bharat/Rasa":
                p = pathlib.Path(ns.rasa_source_dir) / rel_path
            else:
                p = pathlib.Path(ns.ivr_source_dir) / rel_path
            if not p.is_file():
                raise FileNotFoundError(f"selftest shard missing: {p}")
            return p

        ShardFetcher.get = routed_get
        # This direct call needs offline source routing; freeze() reads --source-dir only.
        # Patch source_dir to a marker and make routed_get ignore it.
        ns.source_dir = str(tmp)
        try:
            rc = _freeze_with_routed(args=ns, out_dir=out_dir)
        finally:
            ShardFetcher.get = orig_fetcher_get
        if rc != 0:
            raise RuntimeError(f"self-test freeze returned {rc}")
        frozen = load_json(out_dir / "freeze_manifest.json")
        assert frozen["audit"]["ok"], frozen["audit"]
        assert frozen["frozen_config"]["sha256"] == sha256_file(frozen_cfg)
        ex_verify, verified_manifest = verify_eval_freeze(out_dir, frozen_cfg)
        assert verified_manifest["freeze_sha256"] == frozen["freeze_sha256"]
        assert "all_eval_text_hashes" in ex_verify
        # A different pre-registered config must be rejected.
        other_cfg = tmp / "other_config.json"
        other_cfg.write_text(json.dumps({"selftest_config": False}), encoding="utf-8")
        try:
            verify_eval_freeze(out_dir, other_cfg)
            raise AssertionError("verify_eval_freeze should reject a config hash mismatch")
        except RuntimeError:
            pass
        probes = load_json(out_dir / "probes.json")
        spot = load_json(out_dir / "spotcheck_probes.json")
        assert len(probes) == 2 * 2 * 10 + 4 * 2, len(probes)  # 2 style/group -> 40 style + 8 clone
        assert len(spot) == len(OTHER_LANG_CODES) * 2
        assert all((out_dir / p["ref_audio_rel"]).is_file() for p in probes + spot)
        # Ensure old texts/speakers never appear.
        old_hashes = {text_hash("പഴയ വാചകം ഒന്ന്"), text_hash("പഴയ വാചകം രണ്ട്"), text_hash("പഴയ ട്രെയിൻ വാചകം")}
        for p in probes + spot:
            for f in ("ref_text", "target_text"):
                assert text_hash(p[f]) not in old_hashes, (p["id"], f)
        assert all(p["speaker_id"] != "OLD_SPK" for p in probes if p["kind"] == "clone")
        # Refuse silent overwrite.
        try:
            freeze(ns)
            raise AssertionError("freeze should have refused non-empty output dir")
        except SystemExit:
            pass
        print("SELF-TEST OK: synthetic freeze built, audited, and overwrite protection verified.")
    return 0


def _freeze_with_routed(args: argparse.Namespace, out_dir: pathlib.Path) -> int:
    """Self-test helper: call freeze() but resolve routed source shards via ShardFetcher.get."""
    return freeze(args)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="/content/voxforge-v2/eval_frozen")
    ap.add_argument("--old-probes", default=DEFAULT_OLD_PROBES)
    ap.add_argument("--old-train-hashes", default=DEFAULT_OLD_HASHES)
    ap.add_argument("--slice-manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--style-per-group", type=int, default=6, help="Malayalam style probes per style x gender (default 6 -> 120 style probes; HAPPY/Male test pool is 13 after exclusions)")
    ap.add_argument("--clone-speakers", type=int, default=32, help="Held-out clone speakers (default 32 -> 64 probes)")
    ap.add_argument("--clone-start-shard", type=int, default=26, help="IndicVoices-R Malayalam train shard to start speaker mining (old v1 used 0-25)")
    ap.add_argument("--clone-max-shards", type=int, default=16)
    ap.add_argument("--spot-per-language", type=int, default=5)
    ap.add_argument("--spotcheck-langs", default=",".join(OTHER_LANG_CODES))
    ap.add_argument("--spares", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--frozen-config", default=None, help="Pre-registered config JSON; its SHA-256 is recorded in freeze_manifest.json")
    ap.add_argument("--source-dir", default=None, help="Offline shard cache laid out as <Config>/<split>-...parquet for both repos (self-test/advanced use); use --rasa-source-dir/--ivr-source-dir for separate roots")
    ap.add_argument("--rasa-source-dir", default=None, help="Optional separate cached Rasa shard root (used by self-test)")
    ap.add_argument("--ivr-source-dir", default=None, help="Optional separate cached IndicVoices-R shard root (used by self-test)")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--delete-shards", action=argparse.BooleanOptionalAction, default=True, help="Delete downloaded shards after extracting WAVs (saves Colab disk)")
    ap.add_argument("--revision-pin", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--offline", action="store_true", help="With --source-dir, never ask for an HF token")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    args.spotcheck_langs = [c.strip() for c in args.spotcheck_langs.split(",") if c.strip()]
    return args


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    if args.self_test:
        return self_test(args)
    # Support separate roots for offline cached mode by patching ShardFetcher.get when --source-dir is split.
    if args.rasa_source_dir or args.ivr_source_dir:
        if not (args.rasa_source_dir and args.ivr_source_dir):
            raise SystemExit("ERROR: pass both --rasa-source-dir and --ivr-source-dir, or neither")
        rasa_root = pathlib.Path(args.rasa_source_dir).resolve()
        ivr_root = pathlib.Path(args.ivr_source_dir).resolve()
        orig_get = ShardFetcher.get

        def routed_get(self, repo_id, rel_path, revision):
            root = rasa_root if repo_id == "ai4bharat/Rasa" else ivr_root
            p = root / rel_path
            if not p.is_file():
                raise FileNotFoundError(f"cached shard missing: {p}")
            return p

        ShardFetcher.get = routed_get
        args.source_dir = str(rasa_root)
        args.offline = True
        try:
            return freeze(args)
        finally:
            ShardFetcher.get = orig_get
    return freeze(args)


if __name__ == "__main__":
    raise SystemExit(main())
