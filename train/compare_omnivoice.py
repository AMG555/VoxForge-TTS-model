#!/usr/bin/env python3
"""R&D-only same-probe comparison: OmniVoice zero-shot vs IndicF5 base.

Pipeline (fresh Colab T4):
  1. Restore frozen eval from a session0 snapshot (or reuse an existing eval dir)
     and verify hashes against train/v2_eval_frozen_config.json pins.
  2. Download + hash-verify the pinned official AI4Bharat/IndicF5 base weights
     and the pinned VoxForge sidecar script.
  3. Synthesize IndicF5 base on frozen fresh (184 Malayalam) + spot-check (50).
  4. Download pinned k2-fsa/OmniVoice weights and synthesize the same probes with
     the same steps (32) and seed (1234) through train/omnivoice_synth.py.
  5. Grade both models with the same v2_eval.py backend (Whisper medium int8,
     speaker encoder, clone top-1, F0/energy, bootstrap), writing separate
     fresh + spot-check reports.
  6. Build a blind A/B listening kit (fresh style+clone) for manual review.

Nothing is uploaded. Outputs stay in --workdir. R&D-only:
  * OmniVoice weights are CC-BY-NC (Emilia) -> no release without permission.
  * IndicF5 source has no license file -> release still needs written clearance.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

OMNI_REPO = "k2-fsa/OmniVoice"
OMNI_REV = "3fc979d1cd72492cd679c5ac2611e0d7ac047ba1"
OMNI_TAG = "omnivoice_zs"
BASE_TAG = "base"

STATE_NAME = "compare_state.json"
LOG_NAME = "compare.log"


def utc_now() -> str:
    import datetime

    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Runner:
    def __init__(self, args: argparse.Namespace) -> None:
        import v2_colab_driver as drv

        self.drv = drv
        self.args = args
        self.train_dir = HERE
        self.config_path = self.train_dir / "v2_eval_frozen_config.json"
        self.cfg = drv.load_json(self.config_path)
        drv.validate_config(self.cfg)
        drv.verify_config_pins(self.cfg, REPO, self.train_dir)
        self.workdir = pathlib.Path(args.workdir).resolve()
        self.eval_dir = self.workdir / "eval_frozen"
        self.logs = self.workdir / "logs"
        self.reports = self.workdir / "reports"
        self.fresh_dir = self.workdir / "eval_outputs_fresh"
        self.spot_dir = self.workdir / "eval_outputs_spot"
        self.base_dir = self.workdir / "base_model"
        self.sidecar_script = self.workdir / "sidecar" / "neural_sidecar.py"
        self.omni_dir = self.workdir / "omnivoice_model"
        self.kit_dir = self.workdir / "listener_kit_omnivoice_vs_indicf5"
        self.token = drv.resolve_token(None)
        for d in (self.workdir, self.logs, self.reports, self.fresh_dir, self.spot_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.log_path = self.logs / LOG_NAME
        self.state_path = self.workdir / STATE_NAME
        self.state = drv.load_json(self.state_path) if self.state_path.is_file() else {
            "schema_version": 1,
            "status": "running",
            "started_utc": utc_now(),
            "workdir": str(self.workdir),
            "base_model": self.cfg["base_model"]["repo_id"],
            "base_revision": self.cfg["base_model"]["revision"],
            "omnivoice_model": OMNI_REPO,
            "omnivoice_revision": OMNI_REV,
            "stages": {},
        }
        self.state["status"] = "running"
        self.state["updated_utc"] = utc_now()

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def save_state(self) -> None:
        self.state["updated_utc"] = utc_now()
        tmp = self.state_path.with_name(self.state_path.name + ".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.state_path)

    def restore_eval(self) -> None:
        drv = self.drv
        manifest = self.eval_dir / "freeze_manifest.json"
        if not manifest.is_file():
            snapshot = pathlib.Path(self.args.snapshot).resolve() if self.args.snapshot else None
            if snapshot is None or not snapshot.is_file():
                raise RuntimeError(
                    f"frozen eval missing at {self.eval_dir} and no valid --snapshot zip provided: {snapshot}"
                )
            if self.eval_dir.exists() and any(p.name != ".gitignore" for p in self.eval_dir.iterdir()):
                raise RuntimeError(f"eval dir non-empty without freeze_manifest.json: {self.eval_dir}")
            n = 0
            with zipfile.ZipFile(snapshot, "r") as zf:
                for info in zf.infolist():
                    name = info.filename.replace("\\", "/")
                    if not name.startswith("eval_frozen/"):
                        continue
                    rel = name[len("eval_frozen/"):]
                    if not rel or info.is_dir():
                        continue
                    parts = pathlib.PurePosixPath(rel).parts
                    if rel.startswith("/") or ".." in parts or ":" in rel:
                        raise RuntimeError(f"unsafe path in snapshot: {name}")
                    dest = (self.eval_dir / rel).resolve()
                    if self.eval_dir.resolve() not in dest.parents:
                        raise RuntimeError(f"snapshot path escapes eval dir: {name}")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info) as src, dest.open("wb") as dst:
                        while True:
                            chunk = src.read(1 << 20)
                            if not chunk:
                                break
                            dst.write(chunk)
                    n += 1
            self.log(f"restored eval_frozen from {snapshot}: files={n}")
        _excl, man = drv.verify_eval_freeze(self.train_dir, self.eval_dir, self.config_path)
        self.state["freeze_sha256"] = man["freeze_sha256"]
        self.state["eval_counts"] = man.get("counts")
        self.log(f"frozen eval verified: freeze_sha256={man['freeze_sha256'][:16]}... counts={man.get('counts')}")
        self.save_state()

    def ensure_assets(self) -> None:
        drv = self.drv
        t0 = time.time()
        base = drv.ensure_base_model(self.base_dir, self.cfg, self.token)
        sidecar = drv.ensure_sidecar_script(self.sidecar_script, self.cfg)
        self.state["assets"] = {"base": base, "sidecar": sidecar, "elapsed_s": round(time.time() - t0, 2)}
        self.log(f"IndicF5 base + sidecar verified in {time.time() - t0:.1f}s")
        self.save_state()

    def _probes(self) -> tuple[pathlib.Path, list[str], pathlib.Path, list[str]]:
        fresh_probes = self.eval_dir / "probes.json"
        spot_probes = self.eval_dir / "spotcheck_probes.json"
        fresh_ids = [str(p["id"]) for p in self.drv.load_json(fresh_probes)]
        spot_ids = [str(p["id"]) for p in self.drv.load_json(spot_probes)]
        return fresh_probes, fresh_ids, spot_probes, spot_ids

    def synth_base(self) -> None:
        drv = self.drv
        fresh_probes, fresh_ids, spot_probes, spot_ids = self._probes()
        jobs = [
            ("fresh", fresh_probes, fresh_ids, self.fresh_dir),
            ("spotcheck", spot_probes, spot_ids, self.spot_dir),
        ]
        pending = [(kind, probes, ids, out_dir) for kind, probes, ids, out_dir in jobs
                   if not drv.synth_complete(out_dir / BASE_TAG, ids)]
        if not pending:
            self.log("IndicF5 base synth already complete for fresh + spotcheck")
            self.state["stages"].setdefault("indicf5_base_synth", {})["reused"] = True
            self.save_state()
            return
        ev = self.cfg["eval"]
        t0 = time.time()
        with drv.start_sidecar(
            self.sidecar_script, self.base_dir, token=self.token,
            log_path=self.logs / "sidecar_base.log", require_cuda=True,
        ) as sidecar:
            for kind, probes, ids, out_dir in pending:
                cmd = drv.build_synth_cmd(
                    self.train_dir, port=sidecar.port, tag=BASE_TAG, probes=probes, eval_dir=self.eval_dir,
                    outputs_dir=out_dir, steps=int(ev["steps"]), seed=int(ev["seed"]),
                    retries=int(ev.get("retries", 1)), timeout=float(ev.get("timeout", 600.0)),
                    frozen_config=self.config_path,
                )
                drv.run_cmd(
                    cmd, env=drv.child_env(self.token), cwd=self.train_dir,
                    log_path=self.logs / f"synth_base_{kind}.log",
                )
                if not drv.synth_complete(out_dir / BASE_TAG, ids):
                    raise RuntimeError(f"IndicF5 base synth incomplete for {kind}: {out_dir / BASE_TAG}")
                self.log(f"IndicF5 base synth complete: {kind} probes={len(ids)}")
        elapsed = round(time.time() - t0, 2)
        self.state["stages"]["indicf5_base_synth"] = {"elapsed_s": elapsed, "reused": False}
        self.log(f"IndicF5 base synth all done in {elapsed:.1f}s")
        self.save_state()

    def ensure_omnivoice_model(self) -> None:
        need = ["config.json", "model.safetensors", "audio_tokenizer/model.safetensors"]
        if all((self.omni_dir / name).is_file() for name in need):
            self.log("OmniVoice local snapshot already present")
        else:
            from huggingface_hub import snapshot_download

            t0 = time.time()
            self.log(f"downloading {OMNI_REPO}@{OMNI_REV[:12]} -> {self.omni_dir}")
            snapshot_download(
                repo_id=OMNI_REPO, revision=OMNI_REV, local_dir=str(self.omni_dir),
                token=self.token,
            )
            self.log(f"OmniVoice snapshot downloaded in {time.time() - t0:.1f}s")
        missing = [name for name in need if not (self.omni_dir / name).is_file()]
        if missing:
            raise RuntimeError(f"OmniVoice snapshot missing required files: {missing}")
        files = [p for p in self.omni_dir.rglob("*") if p.is_file()]
        self.state["omnivoice_assets"] = {
            "dir": str(self.omni_dir),
            "files": len(files),
            "bytes": sum(p.stat().st_size for p in files),
            "revision": OMNI_REV,
        }
        self.log(f"OmniVoice assets OK: files={len(files)} bytes={sum(p.stat().st_size for p in files)}")
        self.save_state()

    def synth_omni(self) -> None:
        drv = self.drv
        if not self.args.skip_omnivoice_install:
            check = [sys.executable, "-c", "import omnivoice"]
            probe_proc = __import__("subprocess").run(check, capture_output=True, text=True)
            if probe_proc.returncode != 0:
                self.log("omnivoice module missing; installing omnivoice==0.2.1 (--no-deps; requirements-v2 provides deps)")
                drv.run_cmd(
                    [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "omnivoice==0.2.1"],
                    env=drv.child_env(), cwd=self.train_dir, log_path=self.logs / "pip_omnivoice.log",
                )
                drv.run_cmd(
                    check, env=drv.child_env(), cwd=self.train_dir, log_path=self.logs / "omnivoice_import.log",
                )
        self.ensure_omnivoice_model()
        fresh_probes, fresh_ids, spot_probes, spot_ids = self._probes()
        ev = self.cfg["eval"]
        jobs = [
            ("fresh", fresh_probes, fresh_ids, self.fresh_dir),
            ("spotcheck", spot_probes, spot_ids, self.spot_dir),
        ]
        pending = [(kind, probes, ids, out_dir) for kind, probes, ids, out_dir in jobs
                   if not drv.synth_complete(out_dir / OMNI_TAG, ids)]
        if not pending:
            self.log("OmniVoice synth already complete for fresh + spotcheck")
            self.state["stages"].setdefault("omnivoice_synth", {})["reused"] = True
            self.save_state()
            return
        elapsed_total = 0.0
        for kind, probes, ids, out_dir in pending:
            t0 = time.time()
            cmd = [
                sys.executable, self.train_dir / "omnivoice_synth.py",
                "--model-dir", self.omni_dir,
                "--model-id", OMNI_REPO,
                "--model-revision", OMNI_REV,
                "--eval-dir", self.eval_dir,
                "--probes", probes,
                "--outputs-dir", out_dir,
                "--tag", OMNI_TAG,
                "--steps", int(ev["steps"]),
                "--seed", int(ev["seed"]),
            ]
            drv.run_cmd(
                cmd, env=drv.child_env(self.token), cwd=self.train_dir,
                log_path=self.logs / f"synth_omnivoice_{kind}.log",
            )
            if not drv.synth_complete(out_dir / OMNI_TAG, ids):
                raise RuntimeError(f"OmniVoice synth incomplete for {kind}: {out_dir / OMNI_TAG}")
            elapsed = round(time.time() - t0, 2)
            elapsed_total += elapsed
            self.log(f"OmniVoice synth complete: {kind} probes={len(ids)} elapsed={elapsed:.1f}s")
        self.state["stages"]["omnivoice_synth"] = {"elapsed_s": round(elapsed_total, 2), "reused": False}
        self.save_state()

    def _fresh_grade_cmd(self, probes: pathlib.Path, out: pathlib.Path, kind: str) -> list:
        ev = self.cfg["eval"]
        return [
            sys.executable, str(self.train_dir / "v2_eval.py"), "grade",
            "--eval-dir", str(self.eval_dir), "--frozen-config", str(self.config_path),
            "--probes", str(probes), "--outputs-dir", str(self.fresh_dir if kind == "fresh" else self.spot_dir),
            "--models", f"{BASE_TAG},{OMNI_TAG}", "--base-model", BASE_TAG, "--candidate-model", OMNI_TAG,
            "--report-kind", kind, "--out", str(out),
            "--asr-model", str(ev["asr_model"]), "--asr-device", "cuda",
            "--asr-compute-type", str(ev.get("asr_compute_type", "int8")), "--speaker-device", "cuda",
            "--boot-seed", str(ev["boot_seed"]), "--boot-n", str(ev["boot_n"]),
        ]

    def grade(self) -> None:
        drv = self.drv
        fresh_probes, _, spot_probes, _ = self._probes()
        jobs = [
            ("fresh", fresh_probes, self.reports / "frozen_fresh_grade_omnivoice_vs_indicf5.json"),
            ("spotcheck", spot_probes, self.reports / "frozen_spotcheck_grade_omnivoice_vs_indicf5.json"),
        ]
        elapsed_total = 0.0
        for kind, probes, out in jobs:
            if out.is_file() and not self.args.force:
                try:
                    old = drv.load_json(out)
                    if set((old.get("models") or {}).keys()) == {BASE_TAG, OMNI_TAG}:
                        self.log(f"grade already present, reusing: {out}")
                        continue
                except Exception:
                    pass
            t0 = time.time()
            drv.run_cmd(
                self._fresh_grade_cmd(probes, out, kind), env=drv.child_env(self.token),
                cwd=self.train_dir, log_path=self.logs / f"grade_{kind}.log", allowed=(0, 2),
            )
            if not out.is_file():
                raise RuntimeError(f"grade report missing after run: {out}")
            elapsed = round(time.time() - t0, 2)
            elapsed_total += elapsed
            rep = drv.load_json(out)
            self.log(f"grade {kind}: verdict={((rep.get('gates') or {}).get('verdict'))} elapsed={elapsed:.1f}s")
        self.state["stages"]["grade"] = {"elapsed_s": round(elapsed_total, 2)}
        self.save_state()

    def kit(self) -> None:
        drv = self.drv
        fresh_probes, _, _, _ = self._probes()
        if (
            (self.kit_dir / "build_report.json").is_file()
            and (self.kit_dir / "ab_answer_key.json").is_file()
            and not self.args.force
        ):
            self.log(f"listener kit already built: {self.kit_dir}")
            return
        if self.kit_dir.exists() and any(p.name != ".gitignore" for p in self.kit_dir.iterdir()) and not self.args.force:
            raise RuntimeError(f"kit dir exists but incomplete: {self.kit_dir}; pass --force to rebuild")
        ev = self.cfg["eval"]
        t0 = time.time()
        cmd = [
            sys.executable, str(self.train_dir / "v2_eval.py"), "kit",
            "--eval-dir", str(self.eval_dir), "--frozen-config", str(self.config_path),
            "--probes", str(fresh_probes), "--kinds", str(ev["kit_kinds"]),
            "--base-dir", str(self.fresh_dir / BASE_TAG),
            "--cand-dir", str(self.fresh_dir / OMNI_TAG),
            "--out-dir", str(self.kit_dir),
            "--arm-a-label", "indicf5_base", "--arm-b-label", OMNI_TAG,
            "--title", "VoxForge OmniVoice zero-shot vs IndicF5 base (R&D) Malayalam blind A/B",
            "--salt", "voxforge-omnivoice-vs-indicf5-20261227",
            "--make-ab-script", str(REPO / "eval_indic_mio" / "make_ab_sheet.py"),
        ]
        if self.args.force:
            cmd.append("--force")
        drv.run_cmd(cmd, env=drv.child_env(self.token), cwd=self.train_dir,
                    log_path=self.logs / "listener_kit_build.log")
        if not (self.kit_dir / "build_report.json").is_file() or not (self.kit_dir / "ab_answer_key.json").is_file():
            raise RuntimeError(f"kit outputs missing after build: {self.kit_dir}")
        elapsed = round(time.time() - t0, 2)
        build = drv.load_json(self.kit_dir / "build_report.json")
        self.state["stages"]["listener_kit"] = {
            "elapsed_s": elapsed,
            "items_built": build.get("items_built"),
            "clone_items": build.get("clone_items"),
            "style_items": build.get("style_items"),
        }
        self.log(f"listener kit built in {elapsed:.1f}s items={build.get('items_built')}")
        self.save_state()

    def write_summary(self) -> None:
        drv = self.drv
        summary: dict = {
            "schema_version": 1,
            "created_utc": utc_now(),
            "status": "ok",
            "rnd_only": True,
            "freeze_sha256": self.state.get("freeze_sha256"),
            "config_sha256": drv.sha256_file(self.config_path),
            "base_model": {
                "repo_id": self.cfg["base_model"]["repo_id"],
                "revision": self.cfg["base_model"]["revision"],
                "tag": BASE_TAG,
                "engine": "IndicF5 zero-shot via pinned sidecar",
            },
            "candidate_model": {
                "repo_id": OMNI_REPO,
                "revision": OMNI_REV,
                "tag": OMNI_TAG,
                "engine": "OmniVoice zero-shot (fp16, T4 SDPA, steps=32 seed=1234)",
                "license_block": "weights CC-BY-NC (Emilia) -> R&D-only; no release without permission",
            },
            "decode": {
                "steps": self.cfg["eval"]["steps"],
                "seed": self.cfg["eval"]["seed"],
                "asr_model": self.cfg["eval"]["asr_model"],
                "asr_compute_type": self.cfg["eval"].get("asr_compute_type", "int8"),
                "boot_seed": self.cfg["eval"]["boot_seed"],
                "boot_n": self.cfg["eval"]["boot_n"],
            },
            "stages": self.state.get("stages"),
            "grades": {},
            "limits": [
                "Same frozen probes + same v2_eval grading; no native-listener ratings yet.",
                "OmniVoice weights CC-BY-NC -> R&D-only; IndicF5 base weights need written AI4Bharat clearance.",
                "Odia (or) exists only in spot-check; Whisper medium lacks Odia so it is audio-health only.",
                "OmniVoice input language code for Odia is mapped or->ory.",
            ],
        }
        for kind, name in (
            ("fresh", "frozen_fresh_grade_omnivoice_vs_indicf5.json"),
            ("spotcheck", "frozen_spotcheck_grade_omnivoice_vs_indicf5.json"),
        ):
            path = self.reports / name
            if not path.is_file():
                continue
            rep = drv.load_json(path)
            block = {
                "report": str(path),
                "freeze_sha256": rep.get("freeze_sha256"),
                "models": {},
                "gates": {
                    "verdict": (rep.get("gates") or {}).get("verdict"),
                    "passed": (rep.get("gates") or {}).get("passed"),
                    "failed": (rep.get("gates") or {}).get("failed"),
                },
            }
            for tag in (BASE_TAG, OMNI_TAG):
                m = (rep.get("models") or {}).get(tag) or {}
                block["models"][tag] = m.get("summary")
            summary["grades"][kind] = block
        kit_br = self.kit_dir / "build_report.json"
        if kit_br.is_file():
            summary["listener_kit"] = {
                "dir": str(self.kit_dir),
                "build_report": drv.load_json(kit_br),
            }
        out = self.reports / "omnivoice_vs_indicf5_summary.json"
        tmp = out.with_name(out.name + ".tmp")
        tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, out)
        self.state["summary"] = str(out)
        self.log(f"summary written: {out}")
        for kind in ("fresh", "spotcheck"):
            g = summary["grades"].get(kind)
            if not g:
                continue
            self.log(f"=== {kind} gates={g['gates']} ===")
            for tag in (BASE_TAG, OMNI_TAG):
                s = g["models"].get(tag) or {}
                keys = (
                    "n_probes", "n_outputs_unusable", "cer_mean", "speaker_cos_gen_ref_mean",
                    "speaker_cos_gen_target_real_mean", "clone_top1_correct_n",
                    "style_abs_f0_std_st", "style_abs_energy_std_db", "clipped_clips",
                    "non_expected_script_clips",
                )
                self.log(f"{kind} {tag}: " + json.dumps({k: s.get(k) for k in keys if k in s}))

    def run(self) -> int:
        stages = self.args.only or "all"
        wanted = {"indicf5", "omnivoice", "grade", "kit"} if stages == "all" else {x.strip() for x in stages.split(",") if x.strip()}
        if not wanted <= {"indicf5", "omnivoice", "grade", "kit"}:
            raise RuntimeError(f"unknown --only stages: {sorted(wanted)}")
        try:
            if not self.args.skip_install:
                self.drv.install_requirements(self.train_dir, skip=False, log_path=self.logs / "pip_v2.log")
            self.restore_eval()
            self.ensure_assets()
            if "indicf5" in wanted:
                self.synth_base()
            if "omnivoice" in wanted:
                self.synth_omni()
            if "grade" in wanted:
                self.grade()
            if "kit" in wanted:
                self.kit()
            self.write_summary()
            self.state["status"] = "ok"
            self.state["finished_utc"] = utc_now()
            self.save_state()
            self.log("compare pipeline complete")
            return 0
        except Exception as exc:
            self.state["status"] = "failed"
            self.state["error"] = f"{type(exc).__name__}: {exc}"
            self.state["finished_utc"] = utc_now()
            self.save_state()
            self.log(f"FAILED: {type(exc).__name__}: {exc}")
            raise


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workdir", default="/content/voxforge-compare")
    ap.add_argument("--snapshot", default=None, help="session0 snapshot zip containing eval_frozen/")
    ap.add_argument("--only", default=None, help="comma list: indicf5,omnivoice,grade,kit (default all)")
    ap.add_argument("--skip-install", action="store_true", help="skip pip install requirements-v2.txt")
    ap.add_argument("--skip-omnivoice-install", action="store_true", help="do not auto-install omnivoice")
    ap.add_argument("--force", action="store_true", help="rebuild/regrade existing outputs")
    return ap


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    runner = Runner(args)
    return runner.run()


if __name__ == "__main__":
    raise SystemExit(main())
