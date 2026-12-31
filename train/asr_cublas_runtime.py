#!/usr/bin/env python3
"""CUDA 12 cuBLAS runtime prerequisite for CTranslate2 ASR on Colab CUDA 13.

Context: v3 pinned `faster-whisper>=1.0.0` resolved to faster-whisper 1.2.1 /
CTranslate2 4.9.5 on a `torch 2.14.1+cu130` Colab runtime. CTranslate2 4.9.5
dynamically loads `libcublas.so.12`, which the CUDA 13 runtime does not provide,
so all 10 CTranslate2-graded languages failed validation with:
    Library libcublas.so.12 is not found or cannot be loaded.

Fix: install `nvidia-cublas-cu12==12.9.3.13` (provides `libcublas.so.12` and
`libcublasLt.so.12` under `site-packages/nvidia/cublas/lib`) and launch ASR
processes with that directory prepended to `LD_LIBRARY_PATH` at process start.
glibc reads `LD_LIBRARY_PATH` when the child process starts; setting it inside a
running Python process after `ctranslate2` has loaded is too late / unreliable.

This module is standalone and non-pinned: it does not modify the frozen v3 files
or gates. It never reads, prints, or writes tokens and never uploads anything.
`--self-test` is CPU-only, synthetic, and network-free.
"""
from __future__ import annotations

import argparse
import importlib.metadata as importlib_metadata
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping

REQUIRED_VERSIONS: dict[str, str] = {
    "ctranslate2": "4.9.5",
    "faster-whisper": "1.2.1",
    "nvidia-cublas-cu12": "12.9.3.13",
}
REQUIRED_LIBS: tuple[str, ...] = ("libcublas.so.12", "libcublasLt.so.12")
PROBE_PREFIX = "ASR_RUNTIME_PROBE "


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _dist_version(name: str) -> str:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError as exc:
        raise RuntimeError(f"required package not installed: {name}") from exc


def verify_installed_versions(
    expected: Mapping[str, str] | None = None,
    *,
    version_getter: Callable[[str], str] | None = None,
) -> dict[str, str]:
    """Require exact tested versions; fail closed on missing or drifted packages."""
    want = dict(REQUIRED_VERSIONS if expected is None else expected)
    getter = version_getter or _dist_version
    out: dict[str, str] = {}
    errors: list[str] = []
    for name, target in want.items():
        try:
            got = str(getter(name))
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
            continue
        out[name] = got
        if got != target:
            errors.append(f"{name} version mismatch: got {got!r}, expected {target!r}")
    if errors:
        raise RuntimeError("ASR runtime version check FAILED: " + "; ".join(errors))
    return out


def locate_cublas_lib_dir(
    *,
    extra_roots: list[str | pathlib.Path] | tuple[str | pathlib.Path, ...] = (),
    search_path: list[str] | None = None,
    include_distribution: bool = True,
) -> pathlib.Path:
    """Find the nvidia-cublas-cu12 `nvidia/cublas/lib` directory.

    Distribution metadata is authoritative when available; sys.path roots are
    checked as a fallback (needed with `pip install --target` + PYTHONPATH).
    """
    candidates: list[pathlib.Path] = []
    if include_distribution:
        try:
            dist = importlib_metadata.distribution("nvidia-cublas-cu12")
            located = pathlib.Path(dist.locate_file("nvidia/cublas/lib"))
            candidates.append(located)
        except importlib_metadata.PackageNotFoundError:
            pass
    roots: list[str] = list(search_path if search_path is not None else sys.path)
    roots.extend(str(x) for x in extra_roots)
    roots.extend(os.environ.get("PYTHONPATH", "").split(os.pathsep))
    for root in roots:
        if not root:
            continue
        candidates.append(pathlib.Path(root) / "nvidia" / "cublas" / "lib")
    seen: set[pathlib.Path] = set()
    for cand in candidates:
        try:
            resolved = cand.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_dir():
            return resolved
    raise RuntimeError(
        "nvidia/cublas/lib not found; install nvidia-cublas-cu12==12.9.3.13 "
        "into the same environment/target used to run ASR"
    )


def verify_cublas_lib_dir(lib_dir: pathlib.Path | str) -> dict[str, Any]:
    """Verify both required cuBLAS 12 shared libraries exist and are non-empty."""
    root = pathlib.Path(lib_dir)
    if not root.is_dir():
        raise RuntimeError(f"cuBLAS lib dir missing: {root}")
    root = root.resolve()
    libs: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for name in REQUIRED_LIBS:
        p = root / name
        if not p.exists():
            errors.append(f"missing {name} in {root}")
            continue
        try:
            resolved = p.resolve(strict=True)
        except OSError as exc:
            errors.append(f"{name}: cannot resolve: {exc}")
            continue
        if root not in resolved.parents and resolved != root:
            errors.append(f"{name}: resolved path escapes lib dir: {resolved}")
            continue
        if not resolved.is_file():
            errors.append(f"{name}: not a regular file: {resolved}")
            continue
        size = resolved.stat().st_size
        if size <= 0:
            errors.append(f"{name}: empty file: {resolved}")
            continue
        libs[name] = {
            "path": str(p),
            "resolved": str(resolved),
            "size": size,
        }
    if errors:
        raise RuntimeError("cuBLAS library check FAILED: " + "; ".join(errors))
    return {"lib_dir": str(root), "libs": libs}


def build_loader_env(
    base_env: Mapping[str, str] | None = None,
    lib_dir: pathlib.Path | str = "",
) -> dict[str, str]:
    """Prepend lib_dir to LD_LIBRARY_PATH, preserving/deduplicating existing entries."""
    env = dict(os.environ if base_env is None else base_env)
    first = str(lib_dir).strip()
    if not first:
        raise ValueError("lib_dir must be non-empty")
    existing = [x for x in env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if x]
    ordered: list[str] = []
    for item in [first, *existing]:
        if item not in ordered:
            ordered.append(item)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(ordered)
    return env


def _probe_code() -> str:
    libs = list(REQUIRED_LIBS)
    return (
        "import ctypes, json, sys\n"
        f"libs = {libs!r}\n"
        "out = {'ok': False, 'python': sys.version.split()[0], 'loaded_libs': [],\n"
        "       'ctranslate2_version': None, 'cuda_device_count': None,\n"
        "       'torch_version': None, 'torch_cuda_available': None}\n"
        "try:\n"
        "    import ctranslate2\n"
        "    out['ctranslate2_version'] = getattr(ctranslate2, '__version__', None)\n"
        "    try:\n"
        "        out['cuda_device_count'] = int(ctranslate2.get_cuda_device_count())\n"
        "    except Exception as exc:\n"
        "        out['cuda_device_count_error'] = f'{type(exc).__name__}: {exc}'\n"
        "    for name in libs:\n"
        "        ctypes.CDLL(name)\n"
        "        out['loaded_libs'].append(name)\n"
        "    try:\n"
        "        import torch\n"
        "        out['torch_version'] = torch.__version__\n"
        "        out['torch_cuda_available'] = bool(torch.cuda.is_available())\n"
        "        if out['torch_cuda_available']:\n"
        "            out['torch_gpu_name'] = str(torch.cuda.get_device_name(0))\n"
        "    except Exception as exc:\n"
        "        out['torch_error'] = f'{type(exc).__name__}: {exc}'\n"
        "    out['ok'] = True\n"
        "except Exception as exc:\n"
        "    out['error'] = f'{type(exc).__name__}: {exc}'\n"
        f"print({PROBE_PREFIX!r} + json.dumps(out, ensure_ascii=False))\n"
        "if not out['ok']:\n"
        "    raise SystemExit(1)\n"
    )


def parse_probe_output(stdout: str) -> dict[str, Any] | None:
    for line in str(stdout or "").splitlines():
        if line.startswith(PROBE_PREFIX):
            try:
                data = json.loads(line[len(PROBE_PREFIX):])
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"invalid child probe JSON: {exc}") from exc
            if not isinstance(data, dict):
                raise RuntimeError("child probe JSON is not an object")
            return data
    return None


def run_child_probe(
    env: Mapping[str, str],
    *,
    python: str = sys.executable,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Run the probe in a fresh process so LD_LIBRARY_PATH applies at loader start."""
    try:
        proc = subprocess.run(
            [python, "-c", _probe_code()],
            env=dict(env),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "error": f"child probe timed out after {timeout}s",
            "returncode": None,
            "stderr_tail": (exc.stderr or "")[-500:] if isinstance(exc.stderr, str) else "",
        }
    except OSError as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "returncode": None}
    parsed = parse_probe_output(proc.stdout or "") or {
        "ok": False,
        "error": "child probe produced no JSON result",
    }
    parsed["returncode"] = int(proc.returncode)
    if proc.returncode != 0:
        parsed["ok"] = False
        parsed.setdefault("error", f"child probe exited rc={proc.returncode}")
    if proc.returncode != 0 or not parsed.get("ok"):
        parsed["stderr_tail"] = (proc.stderr or "")[-800:]
    return parsed


def check_runtime(
    *,
    lib_dir: pathlib.Path | str | None = None,
    require_gpu: bool = False,
    expected_versions: Mapping[str, str] | None = None,
    base_env: Mapping[str, str] | None = None,
    python: str = sys.executable,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Verify pinned versions/libs, then prove dynamic loader resolution in a child."""
    versions = verify_installed_versions(expected_versions)
    root = pathlib.Path(lib_dir).resolve() if lib_dir else locate_cublas_lib_dir()
    lib_info = verify_cublas_lib_dir(root)
    base = dict(os.environ if base_env is None else base_env)
    fixed_env = build_loader_env(base, root)
    with_env = run_child_probe(fixed_env, python=python, timeout=timeout)
    without_env = run_child_probe(base, python=python, timeout=timeout)
    torch_cuda = bool(with_env.get("torch_cuda_available"))
    cuda_count = with_env.get("cuda_device_count")
    gpu_ok = bool(torch_cuda or (isinstance(cuda_count, int) and cuda_count > 0))
    errors: list[str] = []
    if not with_env.get("ok"):
        errors.append(f"loader probe with LD_LIBRARY_PATH failed: {with_env.get('error')}")
    for lib in REQUIRED_LIBS:
        if lib not in (with_env.get("loaded_libs") or []):
            errors.append(f"loader probe did not load {lib}")
    if with_env.get("ctranslate2_version") != versions["ctranslate2"]:
        errors.append(
            f"child ctranslate2 version {with_env.get('ctranslate2_version')!r} "
            f"!= {versions['ctranslate2']!r}"
        )
    if require_gpu and not gpu_ok:
        errors.append(
            "GPU required but not available "
            f"(torch_cuda_available={with_env.get('torch_cuda_available')}, "
            f"cuda_device_count={cuda_count})"
        )
    if errors:
        raise RuntimeError("ASR cuBLAS runtime check FAILED: " + "; ".join(errors))
    return {
        "schema_version": 1,
        "ok": True,
        "versions": versions,
        "lib_dir": lib_info["lib_dir"],
        "libs": lib_info["libs"],
        "ld_library_path_prepend": str(root),
        "probe_with_env": with_env,
        "probe_without_env": without_env,
        "loader_fix_needed": not bool(without_env.get("ok")),
        "gpu_available": gpu_ok,
        "gpu_required": bool(require_gpu),
        "note": (
            "LD_LIBRARY_PATH must be set at child-process start; setting it inside "
            "a running process after CTranslate2 loads is unreliable."
        ),
    }


def write_json_atomic(path: pathlib.Path | str, obj: Any) -> pathlib.Path:
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out)
    return out


def _cmd_check(args: argparse.Namespace) -> int:
    report = check_runtime(
        lib_dir=args.lib_dir,
        require_gpu=args.require_gpu,
        timeout=args.timeout,
    )
    if args.out:
        write_json_atomic(args.out, report)
        log(f"wrote runtime check report: {args.out}")
    summary = {
        "ok": report["ok"],
        "versions": report["versions"],
        "lib_dir": report["lib_dir"],
        "loader_fix_needed": report["loader_fix_needed"],
        "gpu_available": report["gpu_available"],
        "gpu_required": report["gpu_required"],
        "loaded_libs": report["probe_with_env"].get("loaded_libs"),
        "cuda_device_count": report["probe_with_env"].get("cuda_device_count"),
        "torch_cuda_available": report["probe_with_env"].get("torch_cuda_available"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    cmd = list(args.cmd or [])
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise SystemExit("ERROR: pass a command after --")
    # Verify the pinned runtime and libraries before launching the child process.
    check_runtime(lib_dir=args.lib_dir, require_gpu=args.require_gpu, timeout=args.check_timeout)
    root = pathlib.Path(args.lib_dir).resolve() if args.lib_dir else locate_cublas_lib_dir()
    env = build_loader_env(os.environ, root)
    log(f"running with LD_LIBRARY_PATH prepended: {root}")
    try:
        proc = subprocess.run(cmd, env=env)
    except OSError as exc:
        log(f"failed to launch command: {type(exc).__name__}: {exc}")
        return 127
    return int(proc.returncode)


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--self-test", action="store_true", help="Run CPU-only synthetic self-test")
    sub = ap.add_subparsers(dest="command")

    c = sub.add_parser("check", help="Verify pinned packages + child loader resolution")
    c.add_argument("--lib-dir", default=None, help="Explicit nvidia/cublas/lib directory")
    c.add_argument("--require-gpu", action="store_true", help="Fail unless a CUDA GPU is available")
    c.add_argument("--timeout", type=float, default=120.0)
    c.add_argument("--out", default=None, help="Optional JSON report path")
    c.set_defaults(func=_cmd_check)

    r = sub.add_parser("run", help="Run a command with cuBLAS LD_LIBRARY_PATH set at launch")
    r.add_argument("--lib-dir", default=None, help="Explicit nvidia/cublas/lib directory")
    r.add_argument("--require-gpu", action="store_true", help="Fail unless a CUDA GPU is available")
    r.add_argument("--check-timeout", type=float, default=120.0)
    r.add_argument("cmd", nargs=argparse.REMAINDER, help="Command after --")
    r.set_defaults(func=_cmd_run)
    return ap


# --------------------------------------------------------------------------- #
# CPU-only synthetic self-test (no network, no GPU, no heavy imports)
# --------------------------------------------------------------------------- #


def self_test() -> int:
    # Pin constants are the diagnosed/fixed stack.
    assert REQUIRED_VERSIONS == {
        "ctranslate2": "4.9.5",
        "faster-whisper": "1.2.1",
        "nvidia-cublas-cu12": "12.9.3.13",
    }
    assert REQUIRED_LIBS == ("libcublas.so.12", "libcublasLt.so.12")

    # Version verification accepts exact matches and fails closed on drift/missing.
    exact = verify_installed_versions(
        version_getter=lambda name: REQUIRED_VERSIONS[name],
    )
    assert exact == REQUIRED_VERSIONS
    for bad in (
        lambda name: "4.9.4" if name == "ctranslate2" else REQUIRED_VERSIONS[name],
        lambda name: (_ for _ in ()).throw(RuntimeError("not installed")) if name == "faster-whisper" else REQUIRED_VERSIONS[name],
    ):
        try:
            verify_installed_versions(version_getter=bad)
            raise AssertionError("expected version verification failure")
        except RuntimeError as exc:
            assert "FAILED" in str(exc)

    # LD_LIBRARY_PATH prepend preserves order, deduplicates, never mutates input.
    base = {"LD_LIBRARY_PATH": os.pathsep.join(["/b", "/a"]), "KEEP": "1"}
    base_copy = dict(base)
    env = build_loader_env(base, "/cublas")
    assert base == base_copy
    assert env["KEEP"] == "1"
    assert env["LD_LIBRARY_PATH"] == os.pathsep.join(["/cublas", "/b", "/a"])
    env2 = build_loader_env({}, "/cublas")
    assert env2["LD_LIBRARY_PATH"] == "/cublas"
    try:
        build_loader_env({}, "")
        raise AssertionError("empty lib dir must fail")
    except ValueError:
        pass

    with tempfile.TemporaryDirectory(prefix="asr_cublas_selftest_") as td:
        tmp = pathlib.Path(td)
        good = tmp / "cublas" / "lib"
        good.mkdir(parents=True)
        for name in REQUIRED_LIBS:
            (good / name).write_bytes(b"x")
        info = verify_cublas_lib_dir(good)
        assert info["lib_dir"] == str(good.resolve())
        assert sorted(info["libs"]) == sorted(REQUIRED_LIBS)
        assert all(v["size"] == 1 for v in info["libs"].values())

        # locate_cublas_lib_dir finds a site-packages-like root without package metadata.
        fake_root = tmp / "site-packages"
        fake_dir = fake_root / "nvidia" / "cublas" / "lib"
        fake_dir.mkdir(parents=True)
        located = locate_cublas_lib_dir(
            search_path=[str(fake_root)], include_distribution=False
        )
        assert located == fake_dir.resolve()

        # Missing/empty/escape failures.
        missing = tmp / "missing"
        missing.mkdir()
        (missing / "libcublas.so.12").write_bytes(b"x")
        try:
            verify_cublas_lib_dir(missing)
            raise AssertionError("missing libcublasLt must fail")
        except RuntimeError as exc:
            assert "libcublasLt.so.12" in str(exc)
        empty = tmp / "empty"
        empty.mkdir()
        for name in REQUIRED_LIBS:
            (empty / name).write_bytes(b"")
        try:
            verify_cublas_lib_dir(empty)
            raise AssertionError("empty libs must fail")
        except RuntimeError as exc:
            assert "empty" in str(exc)
        outside = tmp / "outside.so"
        outside.write_bytes(b"x")
        escape = tmp / "escape"
        escape.mkdir()
        try:
            os.symlink(outside, escape / "libcublas.so.12")
            os.symlink(outside, escape / "libcublasLt.so.12")
        except (OSError, NotImplementedError):
            pass
        else:
            try:
                verify_cublas_lib_dir(escape)
                raise AssertionError("escaping symlink must fail")
            except RuntimeError as exc:
                assert "escapes" in str(exc)

    # Probe parser accepts the marker line and rejects malformed JSON silently? No: fail loudly.
    parsed = parse_probe_output(
        "noise\n" + PROBE_PREFIX + '{"ok": true, "loaded_libs": ["libcublas.so.12"]}\n'
    )
    assert parsed and parsed["ok"] is True
    assert parse_probe_output("no marker") is None
    try:
        parse_probe_output(PROBE_PREFIX + "{bad json")
        raise AssertionError("malformed probe JSON must fail")
    except RuntimeError:
        pass

    # Child probe launch failure fails closed (no silent "ok").
    missing_py = run_child_probe({}, python="definitely-not-a-real-python-binary-xyz")
    assert missing_py["ok"] is False
    assert "error" in missing_py

    print("asr_cublas_runtime self-test OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = _build_parser()
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if not getattr(args, "command", None):
        ap.print_help()
        return 0
    try:
        return int(args.func(args))
    except RuntimeError as exc:
        log(f"ERROR: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
