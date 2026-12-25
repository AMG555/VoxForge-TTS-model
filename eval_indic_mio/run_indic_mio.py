#!/usr/bin/env python3
"""Run pinned SPRINGLab/Indic-Mio + Aratako/MioCodec-25Hz-24kHz zero-shot synthesis.

Fixes two bugs present in the upstream Indic-Mio README snippet:
  1. Uses `codec.config.sample_rate` (24000 Hz for MioCodec-25Hz-24kHz), NOT hardcoded 44100 Hz.
  2. Passes 1D `content_token_indices` (seq_len,) and 1D `global_embedding` (dim,) to `codec.decode()`.

Writes:
  * `<out-dir>/outputs/indic_mio/<probe_id>.wav` + `.json`
  * `<out-dir>/run_meta.json` (model SHAs, VRAM, RTF summary, failures)
  * optional `<out-dir>/outputs/spot22/` (`--include-22lang`)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import statistics
import time

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

MIO_MODEL_ID = "SPRINGLab/Indic-Mio"
MIO_MODEL_REV = "25feace00ca76c71c40b1e8d921fd3c2943c545e"
CODEC_MODEL_ID = "Aratako/MioCodec-25Hz-24kHz"
CODEC_MODEL_REV = "3a737f0de2c6324cb2fe40c1fbd1056c7add423d"

SPEECH_OFFSET = 151669
NUM_SPEECH_CODES = 12800

EMOTION_TAG_MAP = {
    "HAPPY": "<happy>",
    "SAD": "<sad>",
    "ANGER": "<angry>",
    "DISGUST": "<disgust>",
    "FEAR": "<fear>",
    "SURPRISE": "<surprise>",
}

# 22 scheduled Indian languages + English spot-check sentences
SPOT_22_LANGS = [
    ("as", "Assamese", "নমস্কাৰ, আজি বতৰ বহুত ধুনীয়া।"),
    ("bn", "Bengali", "নমস্কার, আজকের আবহাওয়া খুব সুন্দর।"),
    ("brx", "Bodo", "खुलुमबाय, दिनैनि बोथोरआ जोबोद मोजां।"),
    ("doi", "Dogri", "नमस्ते, अज्ज मौसम बड़ा सुहावना ऐ।"),
    ("gu", "Gujarati", "નમસ્તે, આજે હવામાન ખૂબ સુંદર છે."),
    ("hi", "Hindi", "नमस्ते, आज का मौसम बहुत सुहावना है।"),
    ("kn", "Kannada", "ನಮಸ್ಕಾರ, ಇಂದಿನ ಹವಾಮಾನ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ."),
    ("ks", "Kashmiri", "आदाब, आज छु मौसम वार्याह जान।"),
    ("kok", "Konkani", "नमस्कार, आज हवामान खूब बरें आसा."),
    ("mai", "Maithili", "प्रणाम, आइ मौसम बहुत सुहावन अछि।"),
    ("ml", "Malayalam", "നമസ്കാരം, ഇന്നത്തെ കാലാവസ്ഥ വളരെ നല്ലതാണ്."),
    ("mni", "Manipuri", "খুরুমজরি, ঙসিগী নুংশা ফজৈ।"),
    ("mr", "Marathi", "नमस्कार, आज हवामान खूप छान आहे."),
    ("ne", "Nepali", "नमस्कार, आजको मौसम धेरै रमाइलो छ।"),
    ("or", "Odia", "ନମସ୍କାର, ଆଜିର ପାଣିପାଗ ବହୁତ ଭଲ ଅଛି।"),
    ("pa", "Punjabi", "ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਅੱਜ ਮੌਸਮ ਬਹੁਤ ਵਧੀਆ ਹੈ।"),
    ("sa", "Sanskrit", "नमस्ते, अद्य वातावरणं अतीव शोभनम् अस्ति।"),
    ("sat", "Santali", "ᱡᱚᱦᱟᱨ, ᱛᱮᱦᱮᱧ ᱦᱚᱭ-ᱦᱤᱥᱤᱫ ᱟᱹᱰᱤ ᱱᱟᱯᱟᱭ ᱜᱮᱭᱟ᱾"),
    ("sd", "Sindhi", "سلام، اڄ موسم تمام سٺي آهي."),
    ("ta", "Tamil", "வணக்கம், இன்றைய வானிலை மிகவும் நன்றாக உள்ளது."),
    ("te", "Telugu", "నమస్కారం, ఈరోజు వాతావరణం చాలా బాగుంది."),
    ("ur", "Urdu", "السلام علیکم، آج موسم بہت خوشگوار ہے۔"),
    ("en", "English", "Hello, the weather today is wonderfully pleasant."),
]


def load_mono_sr(path: str, target_sr: int) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if sr != target_sr:
        g = math.gcd(int(sr), int(target_sr))
        mono = resample_poly(mono, int(target_sr) // g, int(sr) // g).astype(np.float32)
    return mono.astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", required=True, help="Resolved probes_local.json path")
    ap.add_argument("--out-dir", default="/content/indic-mio-eval")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--greedy", action="store_true", help="Deterministic greedy decoding (do_sample=False)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--limit", type=int, default=0, help="Optional cap for quick smoke")
    ap.add_argument("--ekman-only", action="store_true", help="Run only the 6 Ekman-emotion style probes (48 clips)")
    ap.add_argument("--disable-emotion-tags", action="store_true")
    ap.add_argument("--include-22lang", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--adapter-dir", default=None, help="Optional PEFT LoRA adapter directory to load over the pinned base")
    args = ap.parse_args()

    import torch
    from miocodec import MioCodecModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("ERROR: CUDA GPU required for Indic-Mio shoot-out (use Colab Tesla T4).")

    device = "cuda"
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.reset_peak_memory_stats()

    out_dir = pathlib.Path(args.out_dir)
    wav_out = out_dir / "outputs" / "indic_mio"
    wav_out.mkdir(parents=True, exist_ok=True)

    t_load = time.time()
    print(f"Loading tokenizer & LM {MIO_MODEL_ID}@{MIO_MODEL_REV[:8]} (bf16)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MIO_MODEL_ID, revision=MIO_MODEL_REV)
    lm = AutoModelForCausalLM.from_pretrained(
        MIO_MODEL_ID,
        revision=MIO_MODEL_REV,
        dtype=torch.bfloat16,
        device_map="cuda",
    ).eval()
    if args.adapter_dir:
        adapter_path = pathlib.Path(args.adapter_dir)
        if not (adapter_path / "adapter_config.json").is_file():
            raise SystemExit(f"ERROR: --adapter-dir lacks adapter_config.json: {adapter_path}")
        from peft import PeftModel
        lm = PeftModel.from_pretrained(lm, str(adapter_path), is_trainable=False).eval()
        lm = lm.merge_and_unload().eval()
        print(f"Loaded and merged LoRA adapter from {adapter_path}", flush=True)

    print(f"Loading codec {CODEC_MODEL_ID}@{CODEC_MODEL_REV[:8]}...", flush=True)
    codec = MioCodecModel.from_pretrained(CODEC_MODEL_ID, revision=CODEC_MODEL_REV).eval().to(device)
    codec_sr = int(codec.config.sample_rate)
    load_s = round(time.time() - t_load, 2)
    print(f"Models loaded in {load_s}s | codec sample_rate={codec_sr} Hz | GPU={torch.cuda.get_device_name(0)}", flush=True)

    # Cache global speaker embeddings per unique reference clip
    emb_cache: dict[str, torch.Tensor] = {}

    def get_ref_emb(wav_path: str) -> torch.Tensor:
        if wav_path not in emb_cache:
            mono = load_mono_sr(wav_path, codec_sr)
            t = torch.from_numpy(mono).to(device=device, dtype=torch.float32)
            with torch.inference_mode():
                feat = codec.encode(t, return_content=False, return_global=True)
            emb_cache[wav_path] = feat.global_embedding.detach()
        return emb_cache[wav_path]

    def synth_one(text: str, ref_wav: str, tag: str | None = None, seed: int = 1234) -> dict:
        prompt_text = f"{text} {tag}" if tag else text
        messages = [{"role": "user", "content": prompt_text}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.inference_mode():
            gen_kwargs = {
                "max_new_tokens": args.max_new_tokens,
                "pad_token_id": tokenizer.eos_token_id,
                "repetition_penalty": args.repetition_penalty,
            }
            if args.greedy:
                gen_kwargs["do_sample"] = False
            else:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = args.temperature
                gen_kwargs["top_p"] = args.top_p
            out_ids = lm.generate(**inputs, **gen_kwargs)
            gen_ids = out_ids[0][inputs["input_ids"].shape[1]:].tolist()
            audio_codes = [
                tid - SPEECH_OFFSET
                for tid in gen_ids
                if SPEECH_OFFSET <= tid < SPEECH_OFFSET + NUM_SPEECH_CODES
            ]
            if not audio_codes:
                torch.cuda.synchronize()
                return {
                    "ok": False,
                    "error": f"zero speech codes generated (gen_tokens={len(gen_ids)})",
                    "prompt_text": prompt_text,
                    "elapsed_s": round(time.time() - t0, 3),
                    "num_codes": 0,
                    "wav": None,
                }
            codes_t = torch.tensor(audio_codes, dtype=torch.long, device=device)  # (seq_len,)
            global_emb = get_ref_emb(ref_wav)  # (dim,)
            wav_t = codec.decode(global_embedding=global_emb, content_token_indices=codes_t)
        torch.cuda.synchronize()
        elapsed_s = time.time() - t0
        wav = wav_t.detach().float().cpu().numpy().reshape(-1)
        wav = np.clip(wav, -1.0, 1.0)
        dur_s = len(wav) / float(codec_sr)
        rtf = elapsed_s / dur_s if dur_s > 0 else None
        return {
            "ok": True,
            "prompt_text": prompt_text,
            "elapsed_s": round(elapsed_s, 3),
            "duration_s": round(dur_s, 3),
            "rtf": round(rtf, 4) if rtf is not None else None,
            "num_codes": len(audio_codes),
            "gen_tokens": len(gen_ids),
            "sample_rate": codec_sr,
            "wav": wav,
        }

    probes = json.loads(pathlib.Path(args.probes).read_text(encoding="utf-8"))
    if args.ekman_only:
        probes = [p for p in probes if p["kind"] == "style" and p["style"].strip().upper() in EMOTION_TAG_MAP]
    if args.limit > 0:
        probes = probes[: args.limit]

    rtfs: list[float] = []
    times: list[float] = []
    ok_n = 0
    fail_n = 0

    for i, p in enumerate(probes, 1):
        pid = p["id"]
        wpath = wav_out / f"{pid}.wav"
        jpath = wav_out / f"{pid}.json"
        if args.skip_existing and wpath.exists() and jpath.exists():
            meta = json.loads(jpath.read_text(encoding="utf-8"))
            if meta.get("ok"):
                ok_n += 1
                if meta.get("rtf") is not None:
                    rtfs.append(float(meta["rtf"]))
                if meta.get("elapsed_s") is not None:
                    times.append(float(meta["elapsed_s"]))
                continue
        emo_tag = None
        if p["kind"] == "style" and not args.disable_emotion_tags:
            emo_tag = EMOTION_TAG_MAP.get(p["style"].strip().upper())
        try:
            res = synth_one(p["target_text"], p["ref_audio"], tag=emo_tag, seed=args.seed)
        except Exception as exc:
            res = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "prompt_text": p["target_text"], "wav": None}
        wav = res.pop("wav", None)
        if res["ok"] and wav is not None:
            sf.write(str(wpath), wav, codec_sr, subtype="PCM_16")
            res["output_bytes"] = wpath.stat().st_size
            ok_n += 1
            if res.get("rtf") is not None:
                rtfs.append(res["rtf"])
            times.append(res["elapsed_s"])
        else:
            fail_n += 1
        res.update({"probe_id": pid, "kind": p["kind"], "style": p["style"], "emotion_tag": emo_tag})
        jpath.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if i <= 3 or i % 10 == 0 or i == len(probes) or not res["ok"]:
            print(
                f"[{i}/{len(probes)}] {pid} ok={res['ok']} dur={res.get('duration_s')}s "
                f"t={res.get('elapsed_s')}s rtf={res.get('rtf')} codes={res.get('num_codes')} "
                f"tag={emo_tag or '-'}",
                flush=True,
            )

    spot_summary = None
    if args.include_22lang:
        spot_dir = out_dir / "outputs" / "spot22"
        spot_dir.mkdir(parents=True, exist_ok=True)
        # Use first Malayalam female probe reference for cross-lingual zero-shot spot-check
        ref_ml = probes[0]["ref_audio"]
        spot_rows = []
        print(f"Running 22-language + English spot-check (ref={pathlib.Path(ref_ml).name})...", flush=True)
        for code, name, text in SPOT_22_LANGS:
            try:
                res = synth_one(text, ref_ml, tag=None, seed=args.seed)
            except Exception as exc:
                res = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "wav": None}
            wav = res.pop("wav", None)
            if res["ok"] and wav is not None:
                out_w = spot_dir / f"{code}.wav"
                sf.write(str(out_w), wav, codec_sr, subtype="PCM_16")
                peak = float(np.max(np.abs(wav)))
                clipped = int(np.sum(np.abs(wav) >= 0.999))
                res["peak"] = round(peak, 4)
                res["clipped_samples"] = clipped
                res["output_bytes"] = out_w.stat().st_size
            res.update({"code": code, "language": name, "text": text})
            spot_rows.append(res)
            print(f"  [{code}] {name:10s} ok={res['ok']} dur={res.get('duration_s')}s rtf={res.get('rtf')} codes={res.get('num_codes')}", flush=True)
        spot_summary = {
            "total": len(spot_rows),
            "ok": sum(1 for r in spot_rows if r["ok"]),
            "failed": sum(1 for r in spot_rows if not r["ok"]),
            "ref_audio": pathlib.Path(ref_ml).name,
            "rows": spot_rows,
        }
        (out_dir / "spot22_summary.json").write_text(json.dumps(spot_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    peak_alloc_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    peak_res_gb = round(torch.cuda.max_memory_reserved() / (1024**3), 3)
    adapter_meta = None
    if args.adapter_dir:
        adapter_path = pathlib.Path(args.adapter_dir)
        adapter_meta = {"dir": str(adapter_path)}
        for fname in ("adapter_config.json", "adapter_model.safetensors", "best_metrics.json"):
            fpath = adapter_path / fname
            if fpath.is_file():
                adapter_meta[f"{fname}_sha256"] = hashlib.sha256(fpath.read_bytes()).hexdigest()
    meta = {
        "model_id": MIO_MODEL_ID,
        "model_rev": MIO_MODEL_REV,
        "adapter": adapter_meta,
        "codec_id": CODEC_MODEL_ID,
        "codec_rev": CODEC_MODEL_REV,
        "codec_sample_rate": codec_sr,
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "load_elapsed_s": load_s,
        "emotion_tags_enabled": not args.disable_emotion_tags,
        "ekman_only": args.ekman_only,
        "greedy": args.greedy,
        "temperature": 0.0 if args.greedy else args.temperature,
        "top_p": None if args.greedy else args.top_p,
        "repetition_penalty": args.repetition_penalty,
        "seed": args.seed,
        "probes_total": len(probes),
        "probes_ok": ok_n,
        "probes_failed": fail_n,
        "rtf_mean": round(statistics.mean(rtfs), 4) if rtfs else None,
        "rtf_median": round(statistics.median(rtfs), 4) if rtfs else None,
        "elapsed_s_mean": round(statistics.mean(times), 3) if times else None,
        "elapsed_s_total": round(sum(times), 2) if times else 0.0,
        "peak_vram_alloc_gb": peak_alloc_gb,
        "peak_vram_reserved_gb": peak_res_gb,
        "spot22_ok": spot_summary["ok"] if spot_summary else None,
        "spot22_total": spot_summary["total"] if spot_summary else None,
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("RUN META:", json.dumps(meta, indent=2), flush=True)
    return 0 if fail_n == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
