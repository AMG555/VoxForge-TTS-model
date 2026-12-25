#!/usr/bin/env python3
"""Best-of-N selector for the Indic-Mio grader output.

Given per-candidate `shootout_results.json` files from the same 112-probe
evaluation, selects one candidate per probe using a deployment-safe composite
score that only uses target text + reference audio (ASR CER, speaker cosine,
clipping/script penalties).  No held-out target audio is used for selection.

Also reports ablations (`min_cer`, `max_spk`) and oracle bounds over the same
candidate pool, plus 5,000-resample paired bootstrap deltas vs IndicF5 base.

Optional flags add IndicF5 base to the candidate pool (`--include-base-in-pool`),
a parameter-free Pareto gate (`--policies balanced,pareto`; swap only when a
candidate has strictly lower CER and higher reference-speaker cosine than base),
and a clone guard (`--guard-clone-base`; keep base for `clone` probes).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import shutil

import numpy as np

BOOT_SEED = 20261224
BOOT_N = 5000
POLICIES = ("balanced", "min_cer", "max_spk")
VALID_POLICIES = ("balanced", "min_cer", "max_spk", "pareto")
BASE_LABEL = "base"
BALANCED_CER_WEIGHT = 0.5
CLIP_PENALTY = 0.02
NON_ML_PENALTY = 0.05


def mean(vals):
    vals = [v for v in vals if v is not None]
    return round(float(np.mean(vals)), 4) if vals else None


def is_clipped(row: dict) -> int:
    return 1 if ((row.get("feat") or {}).get("clipped_samples") or 0) > 0 else 0


def is_non_ml(row: dict) -> int:
    return 1 if row.get("asr_got_script") not in (None, "MALAYALAM") else 0


def candidate_score(row: dict, policy: str) -> float:
    cer = float(row.get("asr_cer") if row.get("asr_cer") is not None else 1.0)
    spk = float(row.get("speaker_cos_gen_ref") if row.get("speaker_cos_gen_ref") is not None else 0.0)
    if policy == "min_cer":
        return -cer
    if policy == "max_spk":
        return spk
    if policy == "balanced":
        return spk - BALANCED_CER_WEIGHT * cer - CLIP_PENALTY * is_clipped(row) - NON_ML_PENALTY * is_non_ml(row)
    raise ValueError(f"Unknown policy {policy}")


def _cer(row: dict) -> float:
    return float(row.get("asr_cer") if row.get("asr_cer") is not None else 1.0)


def _spk(row: dict) -> float:
    return float(row.get("speaker_cos_gen_ref") if row.get("speaker_cos_gen_ref") is not None else 0.0)


def select_rows(
    probe_ids: list[str],
    cand_rows: dict[str, dict[str, dict]],
    policy: str,
    *,
    base_label: str | None = None,
    guard_clone_base: bool = False,
    kind_by_id: dict[str, str] | None = None,
) -> dict[str, dict]:
    labels = sorted(cand_rows)
    if guard_clone_base and base_label is None:
        raise ValueError("guard_clone_base requires base_label")
    if policy == "pareto" and base_label is None:
        raise ValueError("pareto policy requires base_label")
    chosen = {}
    for pid in probe_ids:
        avail = [(lab, cand_rows[lab][pid]) for lab in labels if pid in cand_rows[lab]]
        if not avail:
            raise RuntimeError(f"No candidates available for probe {pid}")
        if guard_clone_base and kind_by_id is not None and kind_by_id.get(pid) == "clone":
            if base_label not in cand_rows or pid not in cand_rows[base_label]:
                raise RuntimeError(f"Missing base row for clone guard on probe {pid}")
            chosen[pid] = {"label": base_label, "row": cand_rows[base_label][pid]}
            continue
        if policy == "pareto":
            assert base_label is not None
            base_row = cand_rows[base_label][pid]
            b_cer, b_spk = _cer(base_row), _spk(base_row)
            doms = [
                (lab, row) for lab, row in avail
                if lab != base_label and _cer(row) < b_cer and _spk(row) > b_spk
            ]
            if doms:
                lab, row = max(doms, key=lambda lr: (candidate_score(lr[1], "balanced"), lr[0]))
            else:
                lab, row = base_label, base_row
        else:
            lab, row = max(avail, key=lambda lr: (candidate_score(lr[1], policy), lr[0]))
        chosen[pid] = {"label": lab, "row": row}
    return chosen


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
        "clipped_clips": sum(1 for r in rows if is_clipped(r)),
        "non_ml_script": sum(1 for r in rows if is_non_ml(r)),
        "speaker_top1_correct_n": sum(1 for r in csub if r["speaker_top1_correct"]) if csub else None,
        "speaker_top1_acc": mean([1.0 if r["speaker_top1_correct"] else 0.0 for r in csub]) if csub else None,
        "speaker_top1_margin_mean": mean([r["speaker_top1_margin"] for r in csub]) if csub else None,
    }


def bootstrap_metric(pairs: list[tuple[dict, dict]], fn, rng: random.Random) -> dict | None:
    vals = [float(fn(m)) - float(fn(b)) for b, m in pairs if fn(b) is not None and fn(m) is not None]
    if not vals:
        return None
    n = len(vals)
    sims = sorted(float(np.mean([vals[rng.randrange(n)] for _ in range(n)])) for _ in range(BOOT_N))
    return {
        "mean_delta": round(float(np.mean(vals)), 4),
        "ci95_low": round(sims[int(0.025 * BOOT_N)], 4),
        "ci95_high": round(sims[int(0.975 * BOOT_N) - 1], 4),
        "n": n,
    }


def metric_fns():
    return [
        ("asr_cer", lambda r: r["asr_cer"]),
        ("asr_char_sim", lambda r: r["asr_char_sim"]),
        ("speaker_cos_gen_ref", lambda r: r["speaker_cos_gen_ref"]),
        ("speaker_cos_gen_target_real", lambda r: r["speaker_cos_gen_target_real"]),
        ("style_abs_f0_std_st", lambda r: r["style_vs_ref"]["abs_f0_std_st"]),
        ("style_abs_f0_mean_st", lambda r: r["style_vs_ref"]["abs_f0_mean_st"]),
        ("style_abs_energy_std_db", lambda r: r["style_vs_ref"]["abs_energy_std_db"]),
        ("style_rate_rel_err", lambda r: r["style_vs_ref"]["rate_rel_err"]),
    ]


def run_bootstrap(base_rows: list[dict], target_rows: list[dict]) -> dict:
    base_by_id = {r["probe_id"]: r for r in base_rows}
    target_by_id = {r["probe_id"]: r for r in target_rows}
    rng = random.Random(BOOT_SEED)
    out = {}
    for kind in ("all", "clone", "style"):
        pairs = [
            (base_by_id[pid], target_by_id[pid])
            for pid in target_by_id
            if pid in base_by_id and (kind == "all" or target_by_id[pid]["kind"] == kind)
        ]
        if not pairs:
            continue
        out[kind] = {}
        for name, fn in metric_fns():
            res = bootstrap_metric(pairs, fn, rng)
            if res is not None:
                out[kind][name] = res
    return out


def table_row(label: str, a: dict) -> str:
    return (
        f"| {label} | {a['n']} | `{a['asr_cer_mean']}` | `{a['asr_char_sim_mean']}` | "
        f"`{a['speaker_cos_gen_ref_mean']}` | `{a['style_vs_ref_abs_f0_std_st']}` | "
        f"`{a['style_vs_ref_abs_f0_mean_st']}` | `{a['style_vs_ref_abs_energy_std_db']}` | "
        f"{a['clipped_clips']} |"
    )


def parse_label_path(items: list[str], argname: str) -> dict[str, pathlib.Path]:
    out = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"{argname} must be LABEL=PATH, got: {item}")
        label, path = item.split("=", 1)
        if not label or not path:
            raise SystemExit(f"{argname} must be LABEL=PATH, got: {item}")
        out[label] = pathlib.Path(path)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", required=True)
    ap.add_argument("--base-results", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--candidate-results", action="append", required=True, help="LABEL=results.json")
    ap.add_argument("--candidate-audio", action="append", default=[], help="LABEL=dir containing <probe_id>.wav")
    ap.add_argument("--copy-audio", action="store_true")
    ap.add_argument("--include-base-in-pool", action="store_true",
                    help="also make the IndicF5 base rows a selectable candidate named 'base'")
    ap.add_argument("--policies", default=",".join(POLICIES),
                    help=f"comma-separated policies from {VALID_POLICIES} (default: {','.join(POLICIES)})")
    ap.add_argument("--deployed-policy", default="balanced", help="policy used for the selected/report rows")
    ap.add_argument("--guard-clone-base", action="store_true",
                    help="force base on clone probes (requires --include-base-in-pool)")
    args = ap.parse_args()

    policies = tuple(p.strip() for p in args.policies.split(",") if p.strip())
    if not policies or len(set(policies)) != len(policies):
        raise SystemExit(f"ERROR: --policies must list unique policies, got {args.policies!r}")
    bad = [p for p in policies if p not in VALID_POLICIES]
    if bad:
        raise SystemExit(f"ERROR: unknown policies {bad}; valid: {VALID_POLICIES}")
    if args.deployed_policy not in policies:
        raise SystemExit(f"ERROR: --deployed-policy {args.deployed_policy!r} must be in --policies {policies}")
    if args.guard_clone_base and not args.include_base_in_pool:
        raise SystemExit("ERROR: --guard-clone-base requires --include-base-in-pool")
    if "pareto" in policies and not args.include_base_in_pool:
        raise SystemExit("ERROR: pareto policy requires --include-base-in-pool")

    probes = json.loads(pathlib.Path(args.probes).read_text(encoding="utf-8"))
    probe_ids = [p["id"] for p in probes]
    probe_by_id = {p["id"]: p for p in probes}
    kind_by_id = {p["id"]: p.get("kind") for p in probes}
    base_rows = [
        r for r in json.loads(pathlib.Path(args.base_results).read_text(encoding="utf-8"))
        if r.get("model") == "base"
    ]
    base_by_id = {r["probe_id"]: r for r in base_rows}

    result_paths = parse_label_path(args.candidate_results, "--candidate-results")
    audio_dirs = parse_label_path(args.candidate_audio, "--candidate-audio")
    cand_rows: dict[str, dict[str, dict]] = {}
    if args.include_base_in_pool:
        if BASE_LABEL in result_paths:
            raise SystemExit(f"ERROR: candidate label {BASE_LABEL!r} conflicts with --include-base-in-pool")
        cand_rows[BASE_LABEL] = base_by_id
        audio_dirs.setdefault(BASE_LABEL, pathlib.Path(args.base_results).parent / "outputs" / "base")
    for label, path in result_paths.items():
        rows = json.loads(path.read_text(encoding="utf-8"))
        cand_rows[label] = {r["probe_id"]: r for r in rows}
    if args.copy_audio:
        missing_dirs = [lab for lab in cand_rows if lab not in audio_dirs]
        if missing_dirs:
            raise SystemExit(f"--copy-audio requires --candidate-audio for: {missing_dirs}")

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Predefined deployable policy = balanced; ablations reported side-by-side.
    select_kwargs = {
        "base_label": BASE_LABEL if args.include_base_in_pool else None,
        "guard_clone_base": args.guard_clone_base,
        "kind_by_id": kind_by_id,
    }
    selections = {policy: select_rows(probe_ids, cand_rows, policy, **select_kwargs) for policy in policies}
    deployed_policy = args.deployed_policy
    selected = selections[deployed_policy]
    selected_rows = []
    selection_meta = {}
    for pid in probe_ids:
        entry = selected[pid]
        row = dict(entry["row"])
        row["bon_candidate"] = entry["label"]
        row["bon_pool_size"] = len(cand_rows)
        selected_rows.append(row)
        selection_meta[pid] = {
            "kind": probe_by_id[pid]["kind"],
            "style": probe_by_id[pid]["style"],
            "selected": entry["label"],
            "score": round(candidate_score(entry["row"], "balanced"), 4),
            "candidates": {
                lab: {
                    "asr_cer": cand_rows[lab][pid].get("asr_cer"),
                    "speaker_cos_gen_ref": cand_rows[lab][pid].get("speaker_cos_gen_ref"),
                    "balanced_score": round(candidate_score(cand_rows[lab][pid], "balanced"), 4),
                }
                for lab in sorted(cand_rows)
                if pid in cand_rows[lab]
            },
        }

    if args.copy_audio:
        wav_out = out_dir / "outputs" / "indic_mio"
        wav_out.mkdir(parents=True, exist_ok=True)
        for pid in probe_ids:
            lab = selected[pid]["label"]
            src = audio_dirs[lab] / f"{pid}.wav"
            if not src.is_file():
                raise FileNotFoundError(f"Missing candidate audio for {pid} ({lab}): {src}")
            shutil.copy2(src, wav_out / f"{pid}.wav")

    # Aggregates for base, each single candidate, each policy, and oracle bounds.
    summaries = {"splits": ("all", "clone", "style"), "base": {}, "singles": {}, "policies": {}, "oracle": {}}
    for kind in summaries["splits"]:
        sel = lambda rows: [r for r in rows if kind == "all" or r["kind"] == kind]
        summaries["base"][kind] = agg(sel(base_rows))
        summaries["singles"][kind] = {
            lab: agg(sel(list(cand_rows[lab].values()))) for lab in sorted(cand_rows)
        }
        summaries["policies"][kind] = {}
        for policy in policies:
            rows = [selections[policy][pid]["row"] for pid in probe_ids]
            summaries["policies"][kind][policy] = agg(sel(rows))
        # Oracle bounds across candidates (not simultaneously achievable unless CER and Spk align).
        best_cer_rows, best_spk_rows = [], []
        for pid in probe_ids:
            avail = [cand_rows[lab][pid] for lab in cand_rows if pid in cand_rows[lab]]
            best_cer_rows.append(min(avail, key=lambda r: float(r["asr_cer"])))
            best_spk_rows.append(max(avail, key=lambda r: float(r["speaker_cos_gen_ref"])))
        summaries["oracle"][kind] = {
            "min_cer": agg(sel(best_cer_rows)),
            "max_spk": agg(sel(best_spk_rows)),
        }

    # Selection counts and compute cost.
    pool_size = len(cand_rows)
    sel_counts = {kind: {} for kind in ("all", "clone", "style")}
    for policy in policies:
        counts = {lab: 0 for lab in sorted(cand_rows)}
        for pid in probe_ids:
            lab = selections[policy][pid]["label"]
            for kind in ("all", "clone", "style"):
                if kind == "all" or probe_by_id[pid]["kind"] == kind:
                    if policy == deployed_policy:
                        sel_counts[kind][lab] = sel_counts[kind].get(lab, 0) + 1
    total_pool_elapsed = []
    for pid in probe_ids:
        times = [
            cand_rows[lab][pid].get("synth_elapsed_s")
            for lab in cand_rows
            if pid in cand_rows[lab] and cand_rows[lab][pid].get("synth_elapsed_s") is not None
        ]
        if times:
            total_pool_elapsed.append(sum(float(t) for t in times))
    summaries["pool"] = {
        "labels": sorted(cand_rows),
        "size": pool_size,
        "selection_counts_balanced": sel_counts,
        "mean_total_candidate_elapsed_s_per_probe": round(float(np.mean(total_pool_elapsed)), 3) if total_pool_elapsed else None,
        "balanced_policy": {
            "cer_weight": BALANCED_CER_WEIGHT,
            "clip_penalty": CLIP_PENALTY,
            "non_ml_script_penalty": NON_ML_PENALTY,
        },
    }
    if args.include_base_in_pool or args.guard_clone_base or deployed_policy != "balanced" or policies != POLICIES:
        summaries["pool"]["policy_config"] = {
            "policies": list(policies),
            "deployed_policy": deployed_policy,
            "include_base_in_pool": bool(args.include_base_in_pool),
            "guard_clone_base": bool(args.guard_clone_base),
        }

    # Bootstrap: deployed selection vs base, and vs single t04 (if present).
    rng = random.Random(BOOT_SEED)
    boot = {f"{deployed_policy}_minus_base": {}, f"{deployed_policy}_minus_t04_single": {}}
    for kind in ("all", "clone", "style"):
        sel_bal = [selected[pid]["row"] for pid in probe_ids]
        sel_bal_k = [r for r in sel_bal if kind == "all" or r["kind"] == kind]
        base_k = [r for r in base_rows if kind == "all" or r["kind"] == kind]
        base_by_pid = {r["probe_id"]: r for r in base_k}
        pairs = [(base_by_pid[r["probe_id"]], r) for r in sel_bal_k if r["probe_id"] in base_by_pid]
        boot[f"{deployed_policy}_minus_base"][kind] = {
            name: res for name, fn in metric_fns()
            if (res := bootstrap_metric(pairs, fn, random.Random(BOOT_SEED))) is not None
        }
        t04_label = next((lab for lab in cand_rows if lab.lower().startswith("t04")), None)
        if t04_label:
            t04_rows = {r["probe_id"]: r for r in cand_rows[t04_label].values()}
            pairs_t04 = [(t04_rows[r["probe_id"]], r) for r in sel_bal_k if r["probe_id"] in t04_rows]
            boot[f"{deployed_policy}_minus_t04_single"][kind] = {
                name: res for name, fn in metric_fns()
                if (res := bootstrap_metric(pairs_t04, fn, random.Random(BOOT_SEED))) is not None
            }

    (out_dir / "best_of_n_results.json").write_text(json.dumps(selected_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "best_of_n_selection.json").write_text(json.dumps(selection_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "best_of_n_summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "best_of_n_bootstrap.json").write_text(json.dumps(boot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def candidate_label(lab: str) -> str:
        if lab == BASE_LABEL:
            return "IndicF5 base (pool candidate)"
        return f"Indic-Mio `{lab}` single"

    if deployed_policy == "balanced":
        deployed_line = "- Deployable policy: `balanced = speaker_cos_gen_ref - 0.5*asr_cer - 0.02*clipped - 0.05*non_ml_script`"
        heading_policy = "Balanced"
    else:
        deployed_line = (
            "- Deployable policy: `pareto` gate: keep IndicF5 base unless a candidate has strictly lower ASR CER "
            "and higher reference-speaker cosine; among dominators pick the best balanced score"
            + ("; `clone` probes always keep base (clone guard)." if args.guard_clone_base else ".")
        )
        heading_policy = deployed_policy

    lines = [
        "# Indic-Mio Best-of-N Candidate Rerank Report",
        "",
        f"- Candidate pool: {pool_size} (`{', '.join(sorted(cand_rows))}`)",
        deployed_line,
        "- Selection uses only target text (ASR CER), reference audio (speaker cosine), and audio health (clipping/script); target real audio is never used.",
        f"- Mean candidate-pool generation time per probe: `{summaries['pool']['mean_total_candidate_elapsed_s_per_probe']}` s (single-candidate RTF is reported in each arm's report)",
        "",
        f"## Selected {heading_policy} Policy vs Pool (All 112 Probes)",
        "",
        "| Model | n | CER ↓ | Char-Sim ↑ | Spk Cos ↑ | F0 SD dev ↓ | F0 Mean dev ↓ | Energy SD dev ↓ | Clipped |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        table_row("IndicF5 base", summaries["base"]["all"]),
    ]
    for lab in sorted(cand_rows):
        if lab == BASE_LABEL:
            continue
        lines.append(table_row(candidate_label(lab), summaries["singles"]["all"][lab]))
    for policy in policies:
        label = f"Indic-Mio Best-of-{pool_size} `{policy}`"
        if policy == deployed_policy:
            label += " (deployed)"
        lines.append(table_row(label, summaries["policies"]["all"][policy]))
    lines.append(table_row("Oracle min-CER per probe (upper bound)", summaries["oracle"]["all"]["min_cer"]))
    lines.append(table_row("Oracle max-SpK per probe (upper bound)", summaries["oracle"]["all"]["max_spk"]))

    for kind, title in (("clone", "Clone (n=32)"), ("style", "Style (n=80)")):
        lines += [
            "",
            f"## {title}",
            "",
            "| Model | n | CER ↓ | Char-Sim ↑ | Spk Cos ↑ | F0 SD dev ↓ | F0 Mean dev ↓ | Energy SD dev ↓ | Clipped |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            table_row("IndicF5 base", summaries["base"][kind]),
        ]
        for lab in sorted(cand_rows):
            if lab == BASE_LABEL:
                continue
            lines.append(table_row(candidate_label(lab), summaries["singles"][kind][lab]))
        lines.append(table_row(f"Indic-Mio Best-of-{pool_size} `{deployed_policy}`", summaries["policies"][kind][deployed_policy]))
        lines.append(table_row("Oracle min-CER per probe", summaries["oracle"][kind]["min_cer"]))
        lines.append(table_row("Oracle max-SpK per probe", summaries["oracle"][kind]["max_spk"]))

    lines += [
        "",
        f"## {heading_policy} Selection Counts (All 112)",
        "",
        "| Candidate | Selected probes |",
        "| --- | ---: |",
    ]
    for lab, n in sorted(summaries["pool"]["selection_counts_balanced"]["all"].items()):
        lines.append(f"| `{lab}` | {n} |")

    lines += [
        "",
        "## Clone Speaker Top-1 (n=32)",
        "",
        "| Model | Top-1 correct | Top-1 margin |",
        "| --- | ---: | ---: |",
        f"| IndicF5 base | {summaries['base']['clone']['speaker_top1_correct_n']}/32 | `{summaries['base']['clone']['speaker_top1_margin_mean']}` |",
    ]
    for lab in sorted(cand_rows):
        if lab == BASE_LABEL:
            continue
        s = summaries["singles"]["clone"][lab]
        lines.append(f"| {candidate_label(lab)} | {s['speaker_top1_correct_n']}/32 | `{s['speaker_top1_margin_mean']}` |")
    s = summaries["policies"]["clone"][deployed_policy]
    lines.append(f"| Indic-Mio Best-of-{pool_size} `{deployed_policy}` | {s['speaker_top1_correct_n']}/32 | `{s['speaker_top1_margin_mean']}` |")

    lines += [
        "",
        f"## Paired Bootstrap ({deployed_policy} Best-of-N − IndicF5 base)",
        "",
        "| Split | Metric | Δ mean | 95% CI low | 95% CI high | n |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for kind in ("all", "clone", "style"):
        for name, b in boot[f"{deployed_policy}_minus_base"].get(kind, {}).items():
            lines.append(f"| {kind} | {name} | `{b['mean_delta']}` | `{b['ci95_low']}` | `{b['ci95_high']}` | {b['n']} |")

    t04_boot = boot[f"{deployed_policy}_minus_t04_single"]
    if t04_boot:
        lines += [
            "",
            f"## Paired Bootstrap ({deployed_policy} Best-of-N − single t0.4 tagged)",
            "",
            "| Split | Metric | Δ mean | 95% CI low | 95% CI high | n |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for kind in ("all", "clone", "style"):
            for name, b in t04_boot.get(kind, {}).items():
                lines.append(f"| {kind} | {name} | `{b['mean_delta']}` | `{b['ci95_low']}` | `{b['ci95_high']}` | {b['n']} |")

    lines += [
        "",
        "## Notes",
        "",
        "- Best-of-N improves objective selection metrics by spending N× generation compute; it does not add model capacity.",
        "- Native-listener preference and emotion/style naturalness still require a blind listening pass.",
    ]
    if args.include_base_in_pool or args.guard_clone_base or deployed_policy != "balanced" or policies != POLICIES:
        lines.append("- The base-in-pool / guarded policy options were specified after inspecting these same 112 probes; treat the result as exploratory until confirmed on fresh held-out probes and a native-listener pass.")
    (out_dir / "BEST_OF_N_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
