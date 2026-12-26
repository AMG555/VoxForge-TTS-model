#!/usr/bin/env python3
"""Dev-only evaluation and checkpoint selection for IndicF5 fine-tune v2.

The dev set is speaker-disjoint for IndicVoices-R rows and text/clip-disjoint
for Rasa rows. Dev probes are used ONLY to screen checkpoints during training
and to apply the pre-registered pilot stop rule. Never grade the frozen fresh
eval here.

Subcommands:
  make-probes  Build balanced dev probes (clone pairs from held-out dev speakers,
               style pairs from dev Rasa rows) from prepared dev metadata.
  grade        Grade per-model dev outputs (CER via Whisper, speaker cosine via
               Resemblyzer, F0/energy/health) and write dev_grade_report.json.
  select       Apply the pre-registered dev composite selection rule or pilot
               stop rule (pure, no GPU needed).
  --self-test  CPU-only synthetic test of probe builder + selection rules.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
from collections import defaultdict
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from v2_common import atomic_write_json, load_json, load_jsonl, log, norm_text, text_hash  # noqa: E402
from v2_grade_common import (  # noqa: E402
    GradingBackend,
    WHISPER_SUPPORTED_LANGS,
    add_clone_top1,
    grade_probe_pair,
    summarize_rows,
)

DEV_PROBE_DEFAULT_MAX_CLONE = 48
DEV_PROBE_DEFAULT_MAX_STYLE = 48
DEV_PROBE_SEED = 20261226


def _row_kind(row: dict[str, Any]) -> str:
    stage = str(row.get("source_stage") or row.get("stage") or "")
    if stage in {"stage_b", "b"}:
        return "style"
    if stage in {"stage_a", "a"}:
        return "clone"
    if row.get("style") and str(row.get("source_dataset", "")).lower().endswith("rasa"):
        return "style"
    return "clone"


def build_dev_probes(
    rows: list[dict[str, Any]],
    *,
    max_clone: int = DEV_PROBE_DEFAULT_MAX_CLONE,
    max_style: int = DEV_PROBE_DEFAULT_MAX_STYLE,
    seed: int = DEV_PROBE_SEED,
    wav_key: str = "wav_path",
) -> list[dict[str, Any]]:
    """Deterministically build dev probes from dev rows (CPU-only, pure)."""
    if max_clone < 0 or max_style < 0 or (max_clone == 0 and max_style == 0):
        raise ValueError("max_clone/max_style must be non-negative and not both zero")
    rng = random.Random(seed)
    clone_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    style_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        wav = row.get(wav_key) or row.get("wav_path")
        if not wav or not row.get("text") or not row.get("speaker_id"):
            continue
        if _row_kind(row) == "style":
            key = (str(row.get("language") or ""), str(row.get("style") or ""), str(row.get("gender") or ""))
            style_groups[key].append(row)
        else:
            clone_groups[str(row["speaker_id"])].append(row)

    clone_candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for spk in sorted(clone_groups):
        items = sorted(clone_groups[spk], key=lambda r: (str(r.get("wav_path", "")), str(r.get("text_sha256", ""))))
        # Deduplicate identical transcripts inside a speaker before pairing.
        seen_hashes: set[str] = set()
        uniq: list[dict[str, Any]] = []
        for r in items:
            th = r.get("text_sha256") or text_hash(r["text"])
            if th in seen_hashes:
                continue
            seen_hashes.add(th)
            uniq.append(r)
        rng.shuffle(uniq)
        lang = str(uniq[0].get("language") or "ml") if uniq else "ml"
        for j in range(len(uniq) // 2):
            ref, tgt = uniq[2 * j], uniq[2 * j + 1]
            if norm_text(ref.get("text")) == norm_text(tgt.get("text")):
                continue
            clone_candidates[lang].append({
                "id": f"dev_clone_{spk}_{j:02d}",
                "kind": "clone",
                "language": lang,
                "style": ref.get("style") or "Read",
                "gender": ref.get("gender") or "",
                "speaker_id": spk,
                "ref_audio": ref[wav_key],
                "target_wav": tgt[wav_key],
                "ref_text": ref["text"],
                "target_text": tgt["text"],
                "ref_clip_id": ref.get("clip_id") or ref.get("sample_id") or "",
                "target_clip_id": tgt.get("clip_id") or tgt.get("sample_id") or "",
            })

    style_candidates: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for key in sorted(style_groups):
        items = sorted(
            style_groups[key],
            key=lambda r: (str(r.get("wav_path", "")), str(r.get("text_sha256", ""))),
        )
        seen_hashes = set()
        uniq = []
        for r in items:
            th = r.get("text_sha256") or text_hash(r["text"])
            if th in seen_hashes:
                continue
            seen_hashes.add(th)
            uniq.append(r)
        rng.shuffle(uniq)
        lang, style, gender = key
        probes_group: list[dict[str, Any]] = []
        for j in range(len(uniq) // 2):
            ref, tgt = uniq[2 * j], uniq[2 * j + 1]
            if norm_text(ref.get("text")) == norm_text(tgt.get("text")):
                continue
            probes_group.append({
                "id": f"dev_style_{lang}_{style.lower()}_{gender.lower()}_{j:02d}",
                "kind": "style",
                "language": lang,
                "style": style,
                "gender": gender,
                "speaker_id": ref.get("speaker_id") or f"rasa_{lang}_{gender.lower()}",
                "ref_audio": ref[wav_key],
                "target_wav": tgt[wav_key],
                "ref_text": ref["text"],
                "target_text": tgt["text"],
                "ref_clip_id": ref.get("clip_id") or ref.get("sample_id") or "",
                "target_clip_id": tgt.get("clip_id") or tgt.get("sample_id") or "",
            })
        if probes_group:
            style_candidates[key] = probes_group

    def round_robin(groups: list[list[dict[str, Any]]], cap: int) -> list[dict[str, Any]]:
        queues = [list(rng.sample(g, len(g))) for g in groups if g]
        out: list[dict[str, Any]] = []
        idx = 0
        while len(out) < cap and any(queues):
            for q in queues:
                if q and len(out) < cap:
                    out.append(q.pop(0))
        return out

    clone_groups_ordered = [clone_candidates[lang] for lang in sorted(clone_candidates)]
    style_groups_ordered = [style_candidates[k] for k in sorted(style_candidates)]
    clones = round_robin(clone_groups_ordered, max_clone)
    styles = round_robin(style_groups_ordered, max_style)
    probes = clones + styles
    ids = [p["id"] for p in probes]
    if len(set(ids)) != len(ids):
        raise RuntimeError("duplicate dev probe ids generated")
    return probes


def select_candidate(report: dict[str, Any], *, mode: str = "selection", base_model: str = "base") -> dict[str, Any]:
    """Pure pre-registered selection / pilot-stop rule over a dev grade report."""
    models = report.get("models") or {}
    if base_model not in models:
        raise ValueError(f"base model {base_model!r} missing from dev grade report")
    base = models[base_model]["summary"]

    def num(d: dict[str, Any], key: str) -> float | None:
        v = d.get(key)
        return None if v is None else float(v)

    base_cer = num(base, "cer_mean")
    base_ref = num(base, "speaker_cos_gen_ref_mean")
    base_tgt = num(base, "speaker_cos_gen_target_real_mean")
    base_top1 = num(base, "clone_top1_correct_n")
    base_f0 = num(base, "style_abs_f0_std_st")
    base_en = num(base, "style_abs_energy_std_db")
    decisions: dict[str, Any] = {
        "mode": mode,
        "base_model": base_model,
        "base_summary": base,
        "candidates": {},
    }
    eligible: list[tuple[tuple[Any, ...], str]] = []
    pilot_signal_any = False
    for model in sorted(models):
        if model == base_model:
            continue
        s = models[model]["summary"]
        reasons: list[str] = []
        if s.get("n_outputs_unusable", 0) != 0:
            reasons.append("unusable_outputs")
        if num(s, "n_asr_graded") != num(base, "n_asr_graded"):
            reasons.append("asr_graded_count_mismatch")
        cer = num(s, "cer_mean")
        ref = num(s, "speaker_cos_gen_ref_mean")
        tgt = num(s, "speaker_cos_gen_target_real_mean")
        top1 = num(s, "clone_top1_correct_n")
        f0 = num(s, "style_abs_f0_std_st")
        en = num(s, "style_abs_energy_std_db")
        clipped = int(s.get("clipped_clips") or 0)
        if cer is None or base_cer is None:
            reasons.append("missing_cer")
        elif cer >= base_cer:
            reasons.append(f"cer_not_lower({cer:.4f}>={base_cer:.4f})")
        if ref is None or base_ref is None:
            reasons.append("missing_ref_spk")
        elif ref < base_ref:
            reasons.append(f"ref_spk_worse({ref:.4f}<{base_ref:.4f})")
        if tgt is None or base_tgt is None:
            reasons.append("missing_target_real_spk")
        elif tgt < base_tgt:
            reasons.append(f"target_real_spk_worse({tgt:.4f}<{base_tgt:.4f})")
        if top1 is None or base_top1 is None:
            reasons.append("missing_clone_top1")
        elif top1 < base_top1:
            reasons.append(f"clone_top1_worse({int(top1)}<{int(base_top1)})")
        if f0 is None or base_f0 is None:
            if f0 is not None or base_f0 is not None:
                reasons.append("missing_f0_dev")
        elif f0 > base_f0:
            reasons.append(f"f0_dev_worse({f0:.3f}>{base_f0:.3f})")
        if en is None or base_en is None:
            if en is not None or base_en is not None:
                reasons.append("missing_energy_dev")
        elif en > base_en:
            reasons.append(f"energy_dev_worse({en:.3f}>{base_en:.3f})")
        if clipped > 0:
            reasons.append(f"clipped_outputs({clipped})")

        cer_improved = cer is not None and base_cer is not None and cer < base_cer
        ref_improved = ref is not None and base_ref is not None and ref > base_ref
        tgt_improved = tgt is not None and base_tgt is not None and tgt > base_tgt
        pilot_signal = bool((cer_improved or ref_improved or tgt_improved) and s.get("n_outputs_unusable", 0) == 0)
        if pilot_signal:
            pilot_signal_any = True

        is_eligible = not reasons
        decisions["candidates"][model] = {
            "eligible": is_eligible,
            "reasons": reasons,
            "pilot_signal": pilot_signal,
            "deltas_vs_base": {
                "cer": round(cer - base_cer, 4) if cer is not None and base_cer is not None else None,
                "speaker_cos_gen_ref": round(ref - base_ref, 4) if ref is not None and base_ref is not None else None,
                "speaker_cos_gen_target_real": round(tgt - base_tgt, 4) if tgt is not None and base_tgt is not None else None,
                "clone_top1_correct_n": int(top1 - base_top1) if top1 is not None and base_top1 is not None else None,
                "style_abs_f0_std_st": round(f0 - base_f0, 3) if f0 is not None and base_f0 is not None else None,
                "style_abs_energy_std_db": round(en - base_en, 3) if en is not None and base_en is not None else None,
            },
            "summary": s,
        }
        if is_eligible:
            # Pre-registered composite order: lowest CER, then higher speaker
            # fidelity/top-1, then lower F0/energy deviation, then model name.
            eligible.append((
                (cer, -(ref or 0.0), -(tgt or 0.0), -(top1 or 0.0), f0 or 1e9, en or 1e9, model),
                model,
            ))

    decisions["pilot_signal_any"] = bool(pilot_signal_any)
    if mode == "pilot":
        decisions["verdict"] = "continue_to_full_run" if pilot_signal_any else "stop_keep_base"
        decisions["selected_model"] = None
        return decisions

    if mode != "selection":
        raise ValueError(f"unknown selection mode: {mode}")
    eligible.sort(key=lambda item: item[0])
    if eligible:
        decisions["verdict"] = "promote_candidate"
        decisions["selected_model"] = eligible[0][1]
        decisions["ranked_eligible"] = [m for _k, m in eligible]
    else:
        decisions["verdict"] = "keep_base"
        decisions["selected_model"] = None
        decisions["ranked_eligible"] = []
    return decisions


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def cmd_make_probes(args: argparse.Namespace) -> int:
    rows = load_jsonl(args.dev_metadata)
    if args.probes_subset:
        # Optional path to dev_probes.json for filtering rows? Not needed; cap handles size.
        pass
    probes = build_dev_probes(
        rows,
        max_clone=args.max_clone,
        max_style=args.max_style,
        seed=args.seed,
    )
    if not probes:
        raise SystemExit("ERROR: no dev probes built; check dev metadata")
    missing = [p["id"] for p in probes if not pathlib.Path(p["ref_audio"]).is_file() or not pathlib.Path(p["target_wav"]).is_file()]
    if missing:
        raise SystemExit(f"ERROR: dev probe audio missing for {len(missing)} probes, e.g. {missing[:3]}")
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out, probes)
    summary = {
        "out": str(out),
        "probes": len(probes),
        "clone": sum(1 for p in probes if p["kind"] == "clone"),
        "style": sum(1 for p in probes if p["kind"] == "style"),
        "languages": sorted({p["language"] for p in probes}),
        "clone_speakers": len({p["speaker_id"] for p in probes if p["kind"] == "clone"}),
    }
    atomic_write_json(pathlib.Path(args.summary_out) if args.summary_out else out.with_suffix(".summary.json"), summary)
    log(f"dev probes: {json.dumps(summary)}")
    return 0


def cmd_grade(args: argparse.Namespace) -> int:
    probes = load_json(args.probes)
    if not isinstance(probes, list) or not probes:
        raise SystemExit("ERROR: dev probes JSON is empty or not a list")
    base_out = pathlib.Path(args.outputs_dir)
    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else sorted(
        p.name for p in base_out.iterdir() if p.is_dir()
    )
    if args.base_model not in models:
        raise SystemExit(f"ERROR: base model {args.base_model!r} not in models {models}")
    if len(models) < 2:
        raise SystemExit("ERROR: need base plus at least one candidate model output dir")
    supported = {c.strip() for c in args.asr_supported_langs.split(",") if c.strip()} if args.asr_supported_langs else set(WHISPER_SUPPORTED_LANGS)
    backend = GradingBackend(
        whisper_model=args.asr_model,
        asr_device=args.asr_device,
        asr_compute_type=args.asr_compute_type,
        speaker_device=args.speaker_device,
    )

    def resolver(probe: dict[str, Any], which: str) -> pathlib.Path:
        key = "ref_audio" if which == "ref" else "target_wav"
        p = pathlib.Path(probe[key])
        if not p.is_absolute() and args.audio_root:
            return pathlib.Path(args.audio_root) / p
        return p

    report: dict[str, Any] = {
        "probes": str(args.probes),
        "base_model": args.base_model,
        "asr_supported_langs": sorted(supported),
        "models": {},
    }
    for model in models:
        rows: list[dict[str, Any]] = []
        for probe in probes:
            wav = base_out / model / f"{probe['id']}.wav"
            row = grade_probe_pair(
                probe,
                gen_wav=wav,
                backend=backend,
                audio_resolver=resolver,
                supported_langs=supported,
            )
            if row.get("output_usable"):
                row["_gen_path"] = str(wav)
            rows.append(row)
            log(f"dev grade {model}: {probe['id']} cer={row.get('asr_cer')} usable={row.get('output_usable')}")
        add_clone_top1(rows, probes, backend, resolver)
        report["models"][model] = {"summary": summarize_rows(rows), "rows": rows}
    report["backend"] = {
        "asr": backend.asr_label,
        "speaker": backend.speaker_label,
        "whisper_model": args.asr_model,
    }
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out, report)
    log(f"wrote dev grade report {out}")
    return 0


def cmd_select(args: argparse.Namespace) -> int:
    report = load_json(args.report)
    decision = select_candidate(report, mode=args.mode, base_model=args.base_model)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out, decision)
    print(json.dumps({
        "mode": decision["mode"],
        "verdict": decision["verdict"],
        "selected_model": decision["selected_model"],
        "pilot_signal_any": decision["pilot_signal_any"],
        "candidates": {k: {"eligible": v["eligible"], "pilot_signal": v["pilot_signal"], "reasons": v["reasons"]} for k, v in decision["candidates"].items()},
    }, ensure_ascii=False, indent=2))
    return 0


def self_test() -> int:
    rows = []
    # 4 speakers x 2 clips, two languages -> 4 clone probes (one per speaker)
    for lang in ("ml", "hi"):
        for si in range(2):
            spk = f"{lang}_spk_{si}"
            for j in range(2):
                rows.append({
                    "sample_id": f"{spk}_{j}",
                    "wav_path": f"/tmp/{spk}_{j}.wav",
                    "text": f"{lang} dev sentence {si} {j}",
                    "text_sha256": text_hash(f"{lang} dev sentence {si} {j}"),
                    "language": lang,
                    "speaker_id": spk,
                    "gender": "Female" if si % 2 == 0 else "Male",
                    "style": "Read",
                    "source_stage": "stage_a",
                })
    # 2 style groups x 2 clips -> 2 style probes
    for lang in ("ml", "hi"):
        for j in range(2):
            rows.append({
                "sample_id": f"rasa_{lang}_{j}",
                "wav_path": f"/tmp/rasa_{lang}_{j}.wav",
                "text": f"{lang} style dev {j}",
                "text_sha256": text_hash(f"{lang} style dev {j}"),
                "language": lang,
                "speaker_id": f"rasa_{lang}_female",
                "gender": "Female",
                "style": "HAPPY",
                "source_stage": "stage_b",
            })
    probes = build_dev_probes(rows, max_clone=10, max_style=10, seed=7)
    assert sum(p["kind"] == "clone" for p in probes) == 4, probes
    assert sum(p["kind"] == "style" for p in probes) == 2, probes
    assert all(p["ref_text"] != p["target_text"] for p in probes)
    capped = build_dev_probes(rows, max_clone=2, max_style=1, seed=7)
    assert len(capped) == 3, capped

    base_summary = {
        "n_outputs_unusable": 0, "n_asr_graded": 10, "cer_mean": 0.10,
        "speaker_cos_gen_ref_mean": 0.85, "speaker_cos_gen_target_real_mean": 0.84,
        "clone_top1_correct_n": 6, "style_abs_f0_std_st": 0.60,
        "style_abs_energy_std_db": 0.65, "clipped_clips": 0,
    }
    better = dict(base_summary, cer_mean=0.09, speaker_cos_gen_ref_mean=0.86, speaker_cos_gen_target_real_mean=0.841)
    worse_top1 = dict(better, clone_top1_correct_n=5)
    worse_f0 = dict(better, style_abs_f0_std_st=0.62)
    clipped = dict(better, clipped_clips=1)
    missing = dict(better, n_outputs_unusable=1)
    tie_cer = dict(better, cer_mean=0.10, speaker_cos_gen_ref_mean=0.90)
    report = {
        "base_model": "base",
        "models": {
            "base": {"summary": base_summary},
            "step_500": {"summary": better},
            "step_250": {"summary": worse_top1},
            "step_750": {"summary": worse_f0},
            "step_600": {"summary": clipped},
            "step_650": {"summary": missing},
            "step_1000": {"summary": tie_cer},
        },
    }
    sel = select_candidate(report, mode="selection", base_model="base")
    assert sel["selected_model"] == "step_500", sel
    assert not sel["candidates"]["step_250"]["eligible"]
    assert any("clone_top1" in r for r in sel["candidates"]["step_250"]["reasons"])
    assert any("f0_dev" in r for r in sel["candidates"]["step_750"]["reasons"])
    assert any("clipped" in r for r in sel["candidates"]["step_600"]["reasons"])
    assert any("unusable" in r for r in sel["candidates"]["step_650"]["reasons"])
    # Primary must be strictly lower CER; higher speaker cos alone is not selected.
    assert not sel["candidates"]["step_1000"]["eligible"]
    assert sel["candidates"]["step_1000"]["pilot_signal"] is True

    worse_all = dict(
        base_summary,
        cer_mean=0.11,
        speaker_cos_gen_ref_mean=0.84,
        speaker_cos_gen_target_real_mean=0.83,
        clone_top1_correct_n=5,
    )
    # Pilot rule: CER and speaker cosine both fail to improve -> stop, even though
    # the stricter selection guards (top-1) also failed. Speaker cos alone improving
    # is enough to continue the pilot (worse_top1 has lower CER + higher speaker cos).
    no_win = {"base_model": "base", "models": {"base": {"summary": base_summary}, "step_250": {"summary": worse_all}}}
    sel2 = select_candidate(no_win, mode="selection", base_model="base")
    assert sel2["verdict"] == "keep_base" and sel2["selected_model"] is None
    pilot = select_candidate(no_win, mode="pilot", base_model="base")
    assert pilot["verdict"] == "stop_keep_base" and pilot["pilot_signal_any"] is False, pilot
    pilot_top1 = select_candidate(no_win, mode="pilot", base_model="base")
    assert pilot_top1["verdict"] == "stop_keep_base"
    worse_top1_pilot = {"base_model": "base", "models": {"base": {"summary": base_summary}, "step_250": {"summary": worse_top1}}}
    assert select_candidate(worse_top1_pilot, mode="pilot", base_model="base")["verdict"] == "continue_to_full_run"
    pilot2 = select_candidate(report, mode="pilot", base_model="base")
    assert pilot2["verdict"] == "continue_to_full_run" and pilot2["pilot_signal_any"] is True
    print("SELF-TEST OK: dev probe builder + selection/pilot rules verified.")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command")
    p = sub.add_parser("make-probes")
    p.add_argument("--dev-metadata", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--summary-out", default=None)
    p.add_argument("--max-clone", type=int, default=DEV_PROBE_DEFAULT_MAX_CLONE)
    p.add_argument("--max-style", type=int, default=DEV_PROBE_DEFAULT_MAX_STYLE)
    p.add_argument("--seed", type=int, default=DEV_PROBE_SEED)
    p.add_argument("--probes-subset", default=None)

    g = sub.add_parser("grade")
    g.add_argument("--probes", required=True)
    g.add_argument("--outputs-dir", required=True, help="Directory with <model>/<probe_id>.wav subdirs")
    g.add_argument("--models", default=None, help="Comma list; default all subdirs of --outputs-dir")
    g.add_argument("--base-model", default="base")
    g.add_argument("--out", required=True)
    g.add_argument("--asr-model", required=True, help="faster-whisper model path/name (use multilingual medium for dev)")
    g.add_argument("--asr-device", default="cuda")
    g.add_argument("--asr-compute-type", default="int8")
    g.add_argument("--asr-supported-langs", default=",".join(WHISPER_SUPPORTED_LANGS))
    g.add_argument("--speaker-device", default="cuda")
    g.add_argument("--audio-root", default=None)

    s = sub.add_parser("select")
    s.add_argument("--report", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--mode", choices=["selection", "pilot"], default="selection")
    s.add_argument("--base-model", default="base")

    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        args.command = "self-test"
    if not args.self_test and not args.command:
        ap.error("a subcommand is required (or pass --self-test)")
    return args


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    if args.command == "self-test":
        return self_test()
    if args.command == "make-probes":
        return cmd_make_probes(args)
    if args.command == "grade":
        return cmd_grade(args)
    if args.command == "select":
        return cmd_select(args)
    raise SystemExit(f"ERROR: unknown command {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
