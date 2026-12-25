#!/usr/bin/env python3
"""Prepare bounded Indic-Mio LoRA SFT features from public held-in Rasa Malayalam.

Reads the already-cached `ai4bharat/Rasa` Malayalam test shards (no network
fetch), excludes every clip/text that overlaps the 112-probe evaluation set,
encodes target waveforms with the pinned MioCodec-25Hz-24kHz model into 25 Hz
content tokens, and writes prompt/target token IDs for conditional SFT.

Leakage guards:
  * exclude Rasa source clip IDs used by any style probe (`ref_audio` or
    `target_wav`) because those clips are the held-out targets/references;
  * exclude rows whose normalized transcript equals any probe `target_text` or
    `ref_text`;
  * optionally exclude rows from the IndicVoices-R test cache when their
    speaker_id is used by a clone probe (all cached IVR test rows here).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import math
import pathlib
import random
import re
import statistics
import time
import unicodedata

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from scipy.signal import resample_poly

MIO_MODEL_ID = "SPRINGLab/Indic-Mio"
MIO_MODEL_REV = "25feace00ca76c71c40b1e8d921fd3c2943c545e"
CODEC_MODEL_ID = "Aratako/MioCodec-25Hz-24kHz"
CODEC_MODEL_REV = "3a737f0de2c6324cb2fe40c1fbd1056c7add423d"
SPEECH_OFFSET = 151669
NUM_SPEECH_CODES = 12800
CODEC_SR = 24000

EMOTION_TAG_MAP = {
    "HAPPY": "<happy>",
    "SAD": "<sad>",
    "ANGER": "<angry>",
    "DISGUST": "<disgust>",
    "FEAR": "<fear>",
    "SURPRISE": "<surprise>",
}

DEFAULT_RASA_DIR = (
    "/root/.cache/huggingface/hub/datasets--ai4bharat--Rasa/snapshots/"
    "632f55c7ac590219d41cd7adffce5b440e4604f5/Malayalam"
)
DEFAULT_IVR_DIR = (
    "/root/.cache/huggingface/hub/datasets--ai4bharat--indicvoices_r/snapshots/"
    "5f4495c91d500742a58d1be2ab07d77f73c0acf8/Malayalam"
)


def norm_text(text: str | None) -> str:
    s = unicodedata.normalize("NFC", text or "")
    return "".join(ch for ch in s if ch.isalnum())


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_probe_guards(probes_path: pathlib.Path) -> tuple[set[str], set[str], set[str]]:
    probes = json.loads(probes_path.read_text(encoding="utf-8"))
    style_src_ids: set[str] = set()
    probe_texts: set[str] = set()
    clone_speakers: set[str] = set()
    for p in probes:
        for key in ("target_text", "ref_text"):
            t = norm_text(p.get(key))
            if t:
                probe_texts.add(t)
        if p.get("kind") == "clone":
            clone_speakers.add(str(p.get("speaker_id")))
        if p.get("kind") == "style":
            for key in ("ref_audio", "target_wav"):
                stem = pathlib.Path(str(p.get(key, ""))).stem
                m = re.search(r"(MAL_[FM]_[A-Z_ ]+_\d+)", stem)
                if m:
                    style_src_ids.add(m.group(1))
    return style_src_ids, probe_texts, clone_speakers


def _prompt_ids(tokenizer, text: str, style: str) -> tuple[str, list[int]]:
    tag = EMOTION_TAG_MAP.get(style.strip().upper())
    content = f"{text.strip()} {tag}" if tag else text.strip()
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    return content, ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", default="/content/indic-mio-eval/probes_local.json")
    ap.add_argument("--rasa-dir", default=DEFAULT_RASA_DIR)
    ap.add_argument("--ivr-dir", default=DEFAULT_IVR_DIR)
    ap.add_argument("--out-dir", default="/content/indic-mio-train")
    ap.add_argument("--min-duration", type=float, default=0.8)
    ap.add_argument("--max-duration", type=float, default=12.0)
    ap.add_argument("--dev-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--disable-ivr", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("ERROR: CUDA GPU required to encode training audio with MioCodec.")
    torch.manual_seed(args.seed)

    from transformers import AutoTokenizer
    from miocodec import MioCodecModel

    t_start = time.time()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    probes_path = pathlib.Path(args.probes)
    style_src_ids, probe_texts, clone_speakers = load_probe_guards(probes_path)
    if not style_src_ids or not probe_texts:
        raise SystemExit("ERROR: failed to derive probe exclusion guards.")

    tokenizer = AutoTokenizer.from_pretrained(MIO_MODEL_ID, revision=MIO_MODEL_REV)
    eos_id = int(tokenizer.eos_token_id)
    if eos_id != 151645:
        raise SystemExit(f"ERROR: unexpected EOS id {eos_id}")

    codec = MioCodecModel.from_pretrained(CODEC_MODEL_ID, revision=CODEC_MODEL_REV).eval().cuda()
    if int(codec.config.sample_rate) != CODEC_SR:
        raise SystemExit(f"ERROR: unexpected codec sample rate {codec.config.sample_rate}")

    rasa_dir = pathlib.Path(args.rasa_dir)
    shards = sorted(rasa_dir.glob("*.parquet"))
    if not shards:
        raise SystemExit(f"ERROR: no Rasa parquet shards under {rasa_dir}")

    stats = {
        "rasa_shards": len(shards),
        "rasa_rows_total": 0,
        "excluded_source_overlap": 0,
        "excluded_text_overlap": 0,
        "excluded_duration": 0,
        "excluded_empty_text": 0,
        "excluded_audio_decode": 0,
        "excluded_codec_len": 0,
        "used_rows": 0,
        "ivr_rows_total": 0,
        "ivr_excluded_speaker_overlap": 0,
        "ivr_excluded_text_overlap": 0,
        "ivr_used_rows": 0,
    }
    candidates: list[dict] = []

    for shard in shards:
        table = pq.read_table(
            shard,
            columns=["filename", "text", "style", "gender", "duration", "audio"],
        )
        for row in table.to_pylist():
            stats["rasa_rows_total"] += 1
            style = str(row.get("style") or "").strip().upper()
            text = (row.get("text") or "").strip()
            dur = float(row.get("duration") or 0.0)
            if str(row["filename"]) in style_src_ids:
                stats["excluded_source_overlap"] += 1
                continue
            if not text:
                stats["excluded_empty_text"] += 1
                continue
            if norm_text(text) in probe_texts:
                stats["excluded_text_overlap"] += 1
                continue
            if not (args.min_duration <= dur <= args.max_duration):
                stats["excluded_duration"] += 1
                continue
            candidates.append(
                {
                    "source": "rasa",
                    "id": str(row["filename"]),
                    "text": text,
                    "style": style,
                    "gender": str(row.get("gender") or ""),
                    "duration": dur,
                    "audio_bytes": row["audio"]["bytes"],
                }
            )

    ivr_dir = pathlib.Path(args.ivr_dir)
    if not args.disable_ivr and ivr_dir.is_dir():
        ivr_shards = sorted(ivr_dir.glob("*.parquet"))
        for shard in ivr_shards:
            cols = ["text", "speaker_id", "gender", "style", "duration", "audio"]
            available = set(pq.ParquetFile(shard).schema_arrow.names)
            if "style" not in available:
                # IndicVoices-R test cache calls this column `scenario`.
                cols = [c for c in cols if c != "style"] + ["scenario"]
            table = pq.read_table(shard, columns=cols)
            for row in table.to_pylist():
                stats["ivr_rows_total"] += 1
                speaker_id = str(row.get("speaker_id") or "")
                style = str(row.get("style") or row.get("scenario") or row.get("task_name") or "CONV").strip().upper()
                text = (row.get("text") or "").strip()
                dur = float(row.get("duration") or 0.0)
                if speaker_id in clone_speakers:
                    stats["ivr_excluded_speaker_overlap"] += 1
                    continue
                if not text or norm_text(text) in probe_texts:
                    stats["ivr_excluded_text_overlap"] += 1
                    continue
                if not (args.min_duration <= dur <= args.max_duration):
                    continue
                candidates.append(
                    {
                        "source": "indicvoices_r",
                        "id": f"{speaker_id}:{row.get('duration')}:{norm_text(text)[:24]}",
                        "text": text,
                        "style": style,
                        "gender": str(row.get("gender") or ""),
                        "duration": dur,
                        "audio_bytes": row["audio"]["bytes"],
                    }
                )

    print(
        f"Rasa rows={stats['rasa_rows_total']} kept={len(candidates)} "
        f"excluded src/text/dur={stats['excluded_source_overlap']}/"
        f"{stats['excluded_text_overlap']}/{stats['excluded_duration']} | "
        f"IVR rows={stats['ivr_rows_total']} excluded_speaker={stats['ivr_excluded_speaker_overlap']}",
        flush=True,
    )

    records: list[dict] = []
    enc_times: list[float] = []
    code_lens: list[int] = []
    t_enc = time.time()
    for i, c in enumerate(candidates, 1):
        try:
            wav, sr = sf.read(io.BytesIO(c["audio_bytes"]), dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if sr != CODEC_SR:
                g = math.gcd(int(sr), CODEC_SR)
                wav = resample_poly(wav, CODEC_SR // g, int(sr) // g).astype(np.float32)
            wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        except Exception as exc:  # noqa: BLE001 - logged and skipped, never silent
            stats["excluded_audio_decode"] += 1
            print(f"WARN decode failed {c['id']}: {type(exc).__name__}: {exc}", flush=True)
            continue
        t0 = time.time()
        wt = torch.from_numpy(wav).cuda()
        with torch.inference_mode():
            feat = codec.encode(wt, return_content=True, return_global=False)
        torch.cuda.synchronize()
        enc_times.append(time.time() - t0)
        codes = feat.content_token_indices.detach().to("cpu").tolist()
        if not (8 <= len(codes) <= 400) or min(codes) < 0 or max(codes) >= NUM_SPEECH_CODES:
            stats["excluded_codec_len"] += 1
            continue
        content, prompt_ids = _prompt_ids(tokenizer, c["text"], c["style"])
        target_ids = [SPEECH_OFFSET + int(v) for v in codes] + [eos_id]
        if len(prompt_ids) + len(target_ids) > 2048:
            stats["excluded_codec_len"] += 1
            continue
        records.append(
            {
                "id": c["id"],
                "source": c["source"],
                "text": c["text"],
                "content": content,
                "style": c["style"],
                "gender": c["gender"],
                "duration": round(float(len(wav) / CODEC_SR), 3),
                "dataset_duration": round(c["duration"], 3),
                "num_codes": len(codes),
                "prompt_ids": prompt_ids,
                "target_ids": target_ids,
                "codes": codes,
            }
        )
        code_lens.append(len(codes))
        if c["source"] == "indicvoices_r":
            stats["ivr_used_rows"] += 1
        if i % 250 == 0 or i == len(candidates):
            print(
                f"[{i}/{len(candidates)}] used={len(records)} "
                f"enc_sum={sum(enc_times):.1f}s last={enc_times[-1]:.3f}s",
                flush=True,
            )

    if not records:
        raise SystemExit("ERROR: zero usable training records after filtering.")

    # Deterministic stratified dev split by (source, style, gender).
    rng = random.Random(args.seed)
    groups: dict[tuple[str, str, str], list[int]] = collections.defaultdict(list)
    for idx, r in enumerate(records):
        groups[(r["source"], r["style"], r["gender"])].append(idx)
    dev_indices: set[int] = set()
    for key in sorted(groups):
        idxs = groups[key]
        rng.shuffle(idxs)
        n_dev = int(round(len(idxs) * args.dev_frac))
        if len(idxs) >= 8:
            n_dev = max(1, n_dev)
        dev_indices.update(idxs[:n_dev])
    train_n = 0
    dev_n = 0
    for idx, r in enumerate(records):
        r["split"] = "dev" if idx in dev_indices else "train"
        if r["split"] == "train":
            train_n += 1
        else:
            dev_n += 1
    if train_n == 0 or dev_n == 0:
        raise SystemExit(f"ERROR: degenerate split train={train_n} dev={dev_n}")

    # Stable ordering + JSONL output.
    records.sort(key=lambda r: (r["split"], r["source"], r["id"]))
    feat_path = out_dir / "features.jsonl"
    with feat_path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    stats["used_rows"] = len(records)
    stats["train_rows"] = train_n
    stats["dev_rows"] = dev_n
    stats["total_audio_hours"] = round(sum(r["duration"] for r in records) / 3600.0, 3)
    stats["code_len_min"] = min(code_lens)
    stats["code_len_median"] = round(statistics.median(code_lens), 2)
    stats["code_len_max"] = max(code_lens)
    stats["encode_elapsed_s"] = round(sum(enc_times), 2)
    stats["encode_mean_s_per_clip"] = round(statistics.mean(enc_times), 4)
    stats["encode_elapsed_wall_s"] = round(time.time() - t_enc, 2)
    stats["train_style_counts"] = dict(collections.Counter(r["style"] for r in records if r["split"] == "train"))
    stats["dev_style_counts"] = dict(collections.Counter(r["style"] for r in records if r["split"] == "dev"))
    stats["train_gender_counts"] = dict(collections.Counter(r["gender"] for r in records if r["split"] == "train"))
    stats["dev_gender_counts"] = dict(collections.Counter(r["gender"] for r in records if r["split"] == "dev"))
    stats["speech_offset"] = SPEECH_OFFSET
    stats["eos_id"] = eos_id
    stats["prompt_example"] = records[0]["content"]
    stats["prompt_ids_example"] = records[0]["prompt_ids"]
    stats["target_ids_example_head"] = records[0]["target_ids"][:5]
    stats["target_ids_example_len"] = len(records[0]["target_ids"])
    stats["probe_exclusions"] = {
        "style_source_ids": len(style_src_ids),
        "probe_texts": len(probe_texts),
        "clone_speakers": len(clone_speakers),
    }
    stats["features_sha256"] = sha256_file(feat_path)
    stats["features_bytes"] = feat_path.stat().st_size
    stats["probes_sha256"] = sha256_file(probes_path)
    stats["elapsed_s"] = round(time.time() - t_start, 2)

    meta = {
        "schema": "indic_mio_lora_dataset_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": args.seed,
        "min_duration_s": args.min_duration,
        "max_duration_s": args.max_duration,
        "dev_frac": args.dev_frac,
        "model_id": MIO_MODEL_ID,
        "model_rev": MIO_MODEL_REV,
        "codec_id": CODEC_MODEL_ID,
        "codec_rev": CODEC_MODEL_REV,
        "codec_sample_rate": CODEC_SR,
        "rasa_dir": str(rasa_dir),
        "rasa_shards": [p.name for p in shards],
        "ivr_dir": str(ivr_dir),
        "ivr_used": stats["ivr_used_rows"],
        "stats": stats,
        "leakage_guard_policy": (
            "Exclude any Rasa row whose filename matches probe ref/target source id, "
            "any row whose normalized text matches probe target_text/ref_text, and any "
            "IndicVoices-R row from a speaker_id used by a clone probe."
        ),
    }
    (out_dir / "prep_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Indic-Mio LoRA SFT Data Prep",
        "",
        f"- Rasa rows total: {stats['rasa_rows_total']} ({stats['rasa_shards']} test shards, cached)",
        f"- Excluded source-overlap / text-overlap / duration: {stats['excluded_source_overlap']} / {stats['excluded_text_overlap']} / {stats['excluded_duration']}",
        f"- IndicVoices-R cached test rows: {stats['ivr_rows_total']}; excluded speaker-overlap: {stats['ivr_excluded_speaker_overlap']}; used: {stats['ivr_used_rows']}",
        f"- Usable rows: {stats['used_rows']} = train {stats['train_rows']} + dev {stats['dev_rows']}",
        f"- Audio hours: {stats['total_audio_hours']} h (encoded {stats['encode_elapsed_s']} s wall {stats['encode_elapsed_wall_s']} s)",
        f"- Codec token length min/median/max: {stats['code_len_min']} / {stats['code_len_median']} / {stats['code_len_max']}",
        f"- Features: `features.jsonl` ({stats['features_bytes']} bytes, SHA-256 `{stats['features_sha256']}`)",
        "",
        "## Guard checks",
        "",
        f"- Probe style source IDs excluded: {len(style_src_ids)}",
        f"- Probe target/ref texts excluded: {len(probe_texts)}",
        f"- Clone-probe speaker IDs excluded: {len(clone_speakers)}",
        "- Train/dev split is stratified by (source, style, gender).",
    ]
    (out_dir / "PREP_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
