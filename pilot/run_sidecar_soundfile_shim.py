#!/usr/bin/env python3
"""Run VoxForge neural_sidecar.py with a soundfile-backed torchaudio.load shim.

Reason: this Windows machine has no shared FFmpeg libraries for torchcodec,
so torchaudio.load() raises at runtime. The shim only replaces torchaudio.load
with soundfile.read (RIFF/WAV/FLAC/OGG), keeping repo files untouched.
"""

from __future__ import annotations

import io
import runpy
import sys
from pathlib import Path

import torch
import torchaudio


def _soundfile_load(path_or_buf, *args, **kwargs):
    import soundfile as sf

    if isinstance(path_or_buf, (str, Path)):
        data, sr = sf.read(str(path_or_buf), dtype="float32", always_2d=True)
    elif isinstance(path_or_buf, (bytes, bytearray)):
        data, sr = sf.read(io.BytesIO(path_or_buf), dtype="float32", always_2d=True)
    else:
        data, sr = sf.read(path_or_buf, dtype="float32", always_2d=True)
    waveform = torch.from_numpy(data.T.copy())
    return waveform, int(sr)


torchaudio.load = _soundfile_load  # type: ignore[assignment]

SIDECAR = Path(r"C:\Windows\Temp\opencode\voxforge-repo\scripts\neural_sidecar.py")
sys.argv = [str(SIDECAR), *sys.argv[1:]]
runpy.run_path(str(SIDECAR), run_name="__main__")
