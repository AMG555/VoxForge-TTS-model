#!/usr/bin/env python3
"""Build the bounded IndicF5 fine-tune slice manifest from live HF metadata.

The manifest never downloads audio. It records verified dataset revisions,
licenses, feature schemas, and the exact first shard for each role/language so
Colab jobs can fetch a bounded slice instead of multi-hundred-GB datasets.

Usage:
  python train/build_slice_manifest.py \
      --out train/slice_manifest.json \
      --token-env HF_TOKEN
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
import yaml

HF_API = "https://huggingface.co/api"
HF_DATASETS = "https://huggingface.co/datasets"

LANGUAGES: list[dict[str, str]] = [
    {"code": "as", "language": "Assamese"},
    {"code": "bn", "language": "Bengali"},
    {"code": "gu", "language": "Gujarati"},
    {"code": "hi", "language": "Hindi"},
    {"code": "kn", "language": "Kannada"},
    {"code": "ml", "language": "Malayalam"},
    {"code": "mr", "language": "Marathi"},
    {"code": "or", "language": "Odia"},
    {"code": "pa", "language": "Punjabi"},
    {"code": "ta", "language": "Tamil"},
    {"code": "te", "language": "Telugu"},
]

DATASETS = {
    "rasa": "ai4bharat/Rasa",
    "indicvoices_r": "ai4bharat/indicvoices_r",
    "indicvoices": "ai4bharat/IndicVoices",
    "vaani": "ARTPARK-IISc/Vaani",
}

RASA_STYLES = [
    "HAPPY",
    "ANGER",
    "SAD",
    "FEAR",
    "SURPRISE",
    "DISGUST",
    "CONV",
    "NEWS",
    "WIKI",
    "BOOK",
]


def require_token(cli_token_env: str) -> str:
    token = os.environ.get(cli_token_env) or os.environ.get("HF_TOKEN")
    if not token:
        try:
            from huggingface_hub import get_token

            token = get_token()
        except Exception:
            token = None
    if not token:
        raise SystemExit(
            f"ERROR: HF token missing. Set {cli_token_env} or HF_TOKEN, or log in with `hf auth login`."
        )
    return token


def get_json(url: str, token: str, what: str) -> Any:
    resp = requests.get(url, headers={"Authorization": f"Bearer {token}"}, timeout=60)
    if resp.status_code != 200:
        raise RuntimeError(f"{what}: HTTP {resp.status_code}: {resp.text[:200]}")
    return resp.json()


def get_text(url: str, token: str, what: str) -> str:
    resp = requests.get(url, headers={"Authorization": f"Bearer {token}"}, timeout=60)
    if resp.status_code != 200:
        raise RuntimeError(f"{what}: HTTP {resp.status_code}: {resp.text[:200]}")
    return resp.text


def parse_frontmatter(readme: str) -> dict[str, Any]:
    match = re.match(r"^---\n(.*?)\n---\n", readme, re.S)
    if not match:
        raise RuntimeError("README has no YAML frontmatter")
    return yaml.safe_load(match.group(1)) or {}


def dataset_metadata(repo_id: str, token: str) -> dict[str, Any]:
    info = get_json(f"{HF_API}/datasets/{repo_id}", token, f"metadata {repo_id}")
    readme = get_text(f"{HF_DATASETS}/{repo_id}/resolve/main/README.md", token, f"README {repo_id}")
    front = parse_frontmatter(readme)
    raw_info = front.get("dataset_info")
    configs: list[dict[str, Any]] = []
    if isinstance(raw_info, dict):
        raw_info = [raw_info]
    for cfg in raw_info or []:
        configs.append(
            {
                "config_name": cfg.get("config_name"),
                "features": [f.get("name") for f in cfg.get("features", [])],
                "splits": [
                    {
                        "name": s.get("name"),
                        "num_examples": s.get("num_examples"),
                        "num_bytes": s.get("num_bytes"),
                    }
                    for s in cfg.get("splits", [])
                ],
            }
        )
    return {
        "repo_id": repo_id,
        "revision": info.get("sha"),
        "last_modified": info.get("lastModified"),
        "gated": info.get("gated"),
        "private": info.get("private"),
        "license": (info.get("cardData") or {}).get("license"),
        "extra_gated_fields": front.get("extra_gated_fields"),
        "configs": configs,
    }


def list_tree(repo_id: str, path: str, token: str) -> list[dict[str, Any]]:
    url = f"{HF_API}/datasets/{repo_id}/tree/main/{path}"
    items: list[dict[str, Any]] = []
    while url:
        resp = requests.get(url, headers={"Authorization": f"Bearer {token}"}, timeout=60)
        if resp.status_code != 200:
            raise RuntimeError(f"tree {repo_id}/{path}: HTTP {resp.status_code}: {resp.text[:160]}")
        page = resp.json()
        items.extend(page)
        url = resp.links.get("next", {}).get("url")
    return [x for x in items if x.get("type") == "file"]


def pick_shard(files: list[dict[str, Any]], prefix: str, source: str, lang: str) -> dict[str, Any]:
    matches = sorted(
        (x for x in files if x["path"].split("/")[-1].startswith(prefix)),
        key=lambda x: x["path"],
    )
    if not matches:
        raise RuntimeError(f"No {prefix}* shard for {source} {lang}")
    first = matches[0]
    return {
        "shard": first["path"],
        "shard_bytes": first.get("size"),
        "matching_shards": len(matches),
        "total_matching_bytes": sum(x.get("size", 0) for x in matches),
    }


def style_meta(meta: dict[str, Any], config_name: str) -> dict[str, Any]:
    for cfg in meta["configs"]:
        if cfg["config_name"] == config_name:
            return cfg
    raise RuntimeError(f"config {config_name} not found in {meta['repo_id']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="train/slice_manifest.json")
    parser.add_argument("--token-env", default="HF_TOKEN")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    token = require_token(args.token_env)
    out_path = Path(args.out)

    print("Querying dataset metadata...", flush=True)
    metas = {key: dataset_metadata(repo, token) for key, repo in DATASETS.items()}
    for key, meta in metas.items():
        print(
            f"  {key}: {meta['repo_id']} rev={str(meta['revision'])[:12]} gated={meta['gated']} license={meta['license']}",
            flush=True,
        )

    entries: list[dict[str, Any]] = []
    for lang in LANGUAGES:
        code = lang["code"]
        name = lang["language"]
        iv_cfg = name.lower()
        print(f"Listing shards for {name} ({code})...", flush=True)

        rasa_files = list_tree(DATASETS["rasa"], name, token)
        ivr_files = list_tree(DATASETS["indicvoices_r"], name, token)
        iv_files = list_tree(DATASETS["indicvoices"], iv_cfg, token)
        vaani_files = list_tree(DATASETS["vaani"], f"audio/{name}", token)

        rasa_train = pick_shard(rasa_files, "train-", "Rasa", name)
        rasa_test = pick_shard(rasa_files, "test-", "Rasa", name)
        ivr_train = pick_shard(ivr_files, "train-", "indicvoices_r", name)
        ivr_test = pick_shard(ivr_files, "test-", "indicvoices_r", name)
        iv_valid = pick_shard(iv_files, "valid-", "IndicVoices", name)
        vaani_train = pick_shard(vaani_files, "train-", "Vaani", name)

        ivr_features = style_meta(metas["indicvoices_r"], name)["features"]
        iv_features = style_meta(metas["indicvoices"], iv_cfg)["features"]
        rasa_features = style_meta(metas["rasa"], name)["features"]
        vaani_features = style_meta(metas["vaani"], f"audio/{name}")["features"]

        stage_a = {
            "role": "stage_a_clone",
            "dataset": DATASETS["indicvoices_r"],
            "config": name,
            "split": "train",
            "use_for": "training (multi-speaker clone base)",
            **ivr_train,
            "max_clips": 600,
            "filters": {
                "min_duration_s": 2.0,
                "max_duration_s": 10.0,
                "text_field": "text",
                "min_snr": 10.0,
                "max_cer": 0.2,
                "max_per_speaker": 4,
                "min_distinct_speakers": 30,
                "metadata_fields": ["speaker_id", "gender", "district", "state", "scenario", "snr", "cer"],
            },
            "schema_has_fields": {
                k: (k in ivr_features) for k in ["speaker_id", "district", "state", "snr", "cer", "audio"]
            },
        }
        stage_b = {
            "role": "stage_b_style",
            "dataset": DATASETS["rasa"],
            "config": name,
            "split": "train",
            "use_for": "training (expressive styles)",
            **rasa_train,
            "max_clips": 400,
            "filters": {
                "min_duration_s": 2.0,
                "max_duration_s": 8.0,
                "text_field": "text",
                "styles": RASA_STYLES,
                "balance_by": ["style", "gender"],
                "metadata_fields": ["filename", "style", "gender", "duration"],
            },
            "schema_has_fields": {k: (k in rasa_features) for k in ["text", "style", "gender", "duration", "audio"]},
        }
        heldout_rasa = {
            "role": "heldout_style",
            "dataset": DATASETS["rasa"],
            "config": name,
            "split": "test",
            "use_for": "evaluation only (sentence-disjoint style prompts)",
            **rasa_test,
            "max_clips": 100,
            "filters": {
                "min_duration_s": 2.0,
                "max_duration_s": 10.0,
                "styles": RASA_STYLES,
                "speaker_disjoint": False,
                "sentence_disjoint": True,
                "exclude_text_hash_overlap_with": ["stage_b_style"],
            },
        }
        heldout_ivr = {
            "role": "heldout_speaker",
            "dataset": DATASETS["indicvoices_r"],
            "config": name,
            "split": "test",
            "use_for": "evaluation only (speaker-disjoint clone prompts)",
            **ivr_test,
            "max_clips": 150,
            "filters": {
                "min_duration_s": 2.0,
                "max_duration_s": 10.0,
                "speaker_disjoint": True,
                "sentence_disjoint": True,
                "exclude_text_hash_overlap_with": ["stage_a_clone"],
            },
        }
        dialect_iv = {
            "role": "dialect_prompt_pool",
            "dataset": DATASETS["indicvoices"],
            "config": iv_cfg,
            "split": "valid",
            "use_for": "dialect/region evaluation prompts only (not training)",
            **iv_valid,
            "max_clips": 100,
            "filters": {
                "min_duration_s": 2.0,
                "max_duration_s": 10.0,
                "text_field": "text",
                "require_nonempty_any": ["district", "state"],
                "metadata_fields": ["speaker_id", "district", "state", "gender", "scenario", "verification_report"],
            },
            "schema_has_fields": {
                k: (k in iv_features) for k in ["speaker_id", "district", "state", "verification_report", "audio_filepath"]
            },
        }
        dialect_vaani = {
            "role": "dialect_prompt_pool",
            "dataset": DATASETS["vaani"],
            "config": f"audio/{name}",
            "split": "train",
            "use_for": "dialect/region evaluation prompts only (not training)",
            **vaani_train,
            "max_clips": 100,
            "filters": {
                "min_duration_s": 2.0,
                "max_duration_s": 10.0,
                "text_field": "transcript",
                "require_nonempty_any": ["district", "state"],
                "is_transcription_available": True,
                "metadata_fields": ["speakerID", "district", "state", "gender"],
            },
            "schema_has_fields": {
                k: (k in vaani_features)
                for k in ["transcript", "isTranscriptionAvailable", "speakerID", "district", "state", "audio"]
            },
        }

        entries.append(
            {
                "code": code,
                "language": name,
                "configs": {
                    "rasa": name,
                    "indicvoices_r": name,
                    "indicvoices": iv_cfg,
                    "vaani": f"audio/{name}",
                },
                "stages": {
                    "stage_a_clone": stage_a,
                    "stage_b_style": stage_b,
                    "heldout_style": heldout_rasa,
                    "heldout_speaker": heldout_ivr,
                    "dialect_indicvoices": dialect_iv,
                    "dialect_vaani": dialect_vaani,
                },
            }
        )

    # Aggregate download budgets for the bounded profiles.
    def profile_shards(stage_names: list[str]) -> dict[str, Any]:
        total = 0
        per_lang = {}
        for entry in entries:
            lang_total = 0
            for stage_name in stage_names:
                stage = entry["stages"][stage_name]
                size = stage.get("shard_bytes") or 0
                total += size
                lang_total += size
            per_lang[entry["language"]] = lang_total
        return {
            "stages": stage_names,
            "total_bytes": total,
            "total_gb": round(total / 1e9, 2),
            "per_language_gb": {k: round(v / 1e9, 2) for k, v in per_lang.items()},
            "note": "Parquet shard download size before row filtering; no full dataset is downloaded.",
        }

    manifest = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "purpose": "Bounded IndicF5 fine-tune / evaluation slice manifest for free Colab T4",
        "constraints": {
            "languages": [x["language"] for x in LANGUAGES],
            "never_download": ["full Rasa (~388 GB)", "full IndicVoices-R (~1.05 TB)", "full IndicVoices (~745 GB)", "full Vaani (~3.6 TB)"],
            "license_attribution": [
                "ai4bharat/Rasa CC-BY-4.0",
                "ai4bharat/indicvoices_r CC-BY-4.0",
                "ai4bharat/IndicVoices CC-BY-4.0",
                "ARTPARK-IISc/Vaani CC-BY-4.0",
            ],
            "release_gate": "IndicF5 weight license/provenance must be confirmed against official AI4Bharat/IndicF5 before releasing weights; mirror Aditya02/IndicF5 is not clearance.",
            "token_policy": "Use a temporary read-only HF account; accept gated dataset terms in browser; no uploads; rotate tokens shared in chat.",
        },
        "datasets": {
            key: {
                "repo_id": meta["repo_id"],
                "revision": meta["revision"],
                "last_modified": meta["last_modified"],
                "gated": meta["gated"],
                "license": meta["license"],
                "features_by_config": {c["config_name"]: c["features"] for c in meta["configs"]},
                "splits_by_config": {c["config_name"]: c["splits"] for c in meta["configs"]},
            }
            for key, meta in metas.items()
        },
        "profiles": {
            "smoke": {
                "description": "No parquet shard download. Authenticated datasets-server rows API, bounded clips.",
                "default_language": "Malayalam",
                "train": {"dataset": "ai4bharat/Rasa", "config": "Malayalam", "split": "train", "max_clips": 12, "scan_pages": 4},
                "eval": {"dataset": "ai4bharat/Rasa", "config": "Malayalam", "split": "test", "max_clips": 4, "scan_pages": 2},
                "train_steps_target": 5,
                "colab_max_minutes_target": 10,
            },
            "train_slice": profile_shards(["stage_a_clone", "stage_b_style", "heldout_style", "heldout_speaker"]),
            "dialect_pool": profile_shards(["dialect_indicvoices", "dialect_vaani"]),
        },
        "heldout_rules": {
            "sentence_disjoint": "Drop any train row whose normalized transcript hash appears in the held-out manifest.",
            "speaker_disjoint": "For IndicVoices-R evaluation, drop any train row whose speaker_id appears in held-out speakers.",
            "rasa_caveat": "Rasa has only two voices per language/gender; Rasa held-out is sentence-disjoint, not speaker-disjoint.",
            "dialect_caveat": "district/state are geographic labels, not phonetic dialect labels; prompts stay out of training.",
        },
        "languages": entries,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {out_path} ({len(entries)} languages); train_slice={manifest['profiles']['train_slice']['total_gb']} GB, "
        f"dialect_pool={manifest['profiles']['dialect_pool']['total_gb']} GB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
