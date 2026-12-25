#!/usr/bin/env python3
import json, math, os, pathlib, sys, time, unicodedata, difflib
import numpy as np, soundfile as sf
from scipy.signal import resample_poly

BASE = pathlib.Path('/content/voxforge-ml/eval')
PROBES = json.loads((BASE/'probes.json').read_text(encoding='utf-8'))
TAGS = ['base', 'finetuned']

def load_mono(path, target_sr=None):
    data, sr = sf.read(str(path), dtype='float32', always_2d=False)
    if data.ndim > 1: data = data.mean(axis=1)
    if target_sr and sr != target_sr:
        g = math.gcd(int(sr), int(target_sr))
        data = resample_poly(data, target_sr//g, sr//g).astype('float32')
        sr = target_sr
    return data.astype('float32'), int(sr)

def norm_text(text):
    text = unicodedata.normalize('NFC', text or '')
    drop = set(" \t\r\n.,!?;:|।॥،؟\"'“”‘’()-–—[]{}")
    return ''.join(ch for ch in text if ch not in drop and ch not in '\u200c\u200d\ufeff')

def levenshtein(a, b):
    if len(a) < len(b): a, b = b, a
    prev = list(range(len(b)+1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j]+1, cur[j-1]+1, prev[j-1]+(ca != cb)))
        prev = cur
    return prev[-1]

def script_of(text):
    for ch in text or '':
        cp = ord(ch)
        if 0x0D00 <= cp <= 0x0D7F: return 'MALAYALAM'
        if 0x0900 <= cp <= 0x097F: return 'DEVANAGARI'
        if 0x0B80 <= cp <= 0x0BFF: return 'TAMIL'
        if 0x0041 <= cp <= 0x024F: return 'LATIN'
    return None

def acoustic_features(wav_path):
    y, sr = load_mono(wav_path, 16000)
    dur = len(y)/float(sr) if sr else 0.0
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    rms = float(np.sqrt(np.mean(y.astype(np.float64)**2))) if y.size else 0.0
    frame = max(1, int(sr*0.02))
    usable = (len(y)//frame)*frame
    if usable:
        frames = y[:usable].reshape(-1, frame)
        frms = np.sqrt(np.mean(frames.astype(np.float64)**2, axis=1))
        active = frms > max(1e-4, rms*0.1)
        speech_ratio = float(np.mean(active))
        rms_db = 20*np.log10(np.maximum(frms[active], 1e-6)) if np.any(active) else np.array([-120.0])
        energy_std_db = float(np.std(rms_db))
        energy_range_db = float(np.percentile(rms_db, 90) - np.percentile(rms_db, 10)) if len(rms_db) > 1 else 0.0
    else:
        speech_ratio = 0.0; energy_std_db = 0.0; energy_range_db = 0.0
    clipped = int(np.sum(np.abs(y) >= 0.999))
    # fast YIN F0 proxy (librosa.yin) on 16 kHz; mask by frame energy
    import librosa
    hop = 256; frame_length = 2048
    f0 = librosa.yin(y, fmin=65, fmax=400, sr=sr, frame_length=frame_length, hop_length=hop)
    f0 = np.asarray(f0, dtype=np.float64)
    n_frames = len(f0)
    if usable:
        frms = np.sqrt(np.mean(y[:usable].reshape(-1, frame).astype(np.float64)**2, axis=1))
        # map frame RMS at 20ms to YIN frames at 16ms
        idx = np.minimum((np.arange(n_frames)*hop)//frame, len(frms)-1)
        active_yin = frms[idx] > max(1e-3, 0.15*np.percentile(frms, 95))
    else:
        active_yin = np.zeros(n_frames, dtype=bool)
    valid = active_yin & np.isfinite(f0) & (f0 >= 65) & (f0 <= 400)
    if np.any(valid):
        fv = f0[valid]
        st = 12*np.log2(fv/100.0)
        f0_mean_hz = float(np.mean(fv))
        f0_std_st = float(np.std(st))
        f0_range_st = float(np.percentile(st, 90) - np.percentile(st, 10))
        f0_mean_st = float(np.mean(st))
    else:
        f0_mean_hz = None; f0_std_st = None; f0_range_st = None; f0_mean_st = None
    return {
        'duration_s': round(dur, 3), 'peak': round(peak, 5),
        'rms_dbfs': round(20*math.log10(max(rms, 1e-9)), 2),
        'clipped_samples': clipped,
        'speech_frame_ratio': round(speech_ratio, 3),
        'energy_std_db': round(energy_std_db, 2), 'energy_range_db': round(energy_range_db, 2),
        'f0_mean_hz': round(f0_mean_hz, 2) if f0_mean_hz is not None else None,
        'f0_mean_st': round(f0_mean_st, 2) if f0_mean_st is not None else None,
        'f0_std_st': round(f0_std_st, 2) if f0_std_st is not None else None,
        'f0_range_st': round(f0_range_st, 2) if f0_range_st is not None else None,
        'voiced_frame_ratio': round(float(np.mean(valid)/max(1, np.sum(active_yin))), 3),
    }

def main():
    outdir = BASE/'outputs'
    # load models
    try:
        from faster_whisper import WhisperModel
        t0=time.time()
        # Vegam Malayalam ASR (same model as VoxForge's Malayalam path / pilot).
        # ctranslate2 needs libcublas.so.12; caller prepends LD_LIBRARY_PATH from nvidia-cublas-cu12.
        asr = WhisperModel('/content/voxforge-ml/models/vegam-whisper-medium-ml-int8', device='cuda', compute_type='int8')
        asr_device='cuda/vegam-whisper-medium-ml-int8'
        print('ASR loaded', asr_device, round(time.time()-t0,1), 's', flush=True)
    except Exception as exc:
        raise SystemExit(f'ASR init failed: {exc}')
    try:
        from resemblyzer import VoiceEncoder, preprocess_wav
        spk_device='cuda'
        try:
            encoder = VoiceEncoder(spk_device)
        except Exception as exc:
            print('Speaker CUDA unavailable, falling back CPU:', type(exc).__name__, str(exc)[:200], flush=True)
            encoder = VoiceEncoder('cpu'); spk_device='cpu'
        print('Speaker encoder loaded', spk_device, flush=True)
    except Exception as exc:
        raise SystemExit(f'Speaker init failed: {exc}')

    asr_cache = {}; emb_cache = {}; feat_cache = {}
    def asr_text(path):
        key=str(path)
        if key in asr_cache: return asr_cache[key]
        y,_ = load_mono(path, 16000)
        segs, info = asr.transcribe(y, language='ml', beam_size=5, vad_filter=False)
        txt = ''.join(seg.text for seg in segs).strip()
        asr_cache[key] = txt
        return txt
    def embed(path):
        key=str(path)
        if key in emb_cache: return emb_cache[key]
        wav = preprocess_wav(key)
        emb_cache[key] = encoder.embed_utterance(wav).astype(np.float32)
        return emb_cache[key]
    def cos(a,b):
        d=float(np.linalg.norm(a)*np.linalg.norm(b))
        return float(np.dot(a,b)/d) if d else 0.0
    def feats(path):
        key=str(path)
        if key not in feat_cache: feat_cache[key]=acoustic_features(path)
        return feat_cache[key]

    results = []
    for pi, probe in enumerate(PROBES):
        ref_feat = feats(probe['ref_audio'])
        tgt_feat = feats(probe['target_wav'])
        ref_emb = embed(probe['ref_audio'])
        tgt_emb = embed(probe['target_wav'])
        base_emb_sim = cos(ref_emb, tgt_emb)
        exp_norm = norm_text(probe['target_text'])
        for tag in TAGS:
            wav_path = outdir/tag/(probe['id']+'.wav')
            meta_path = outdir/tag/(probe['id']+'.json')
            if not wav_path.exists() or not meta_path.exists():
                print('MISSING', tag, probe['id'], flush=True); continue
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            gf = feats(wav_path)
            g_emb = embed(wav_path)
            transcript = asr_text(wav_path)
            got_norm = norm_text(transcript)
            dist = levenshtein(exp_norm, got_norm)
            cer = dist/max(1, len(exp_norm))
            char_sim = difflib.SequenceMatcher(None, exp_norm, got_norm).ratio() if exp_norm and got_norm else 0.0
            row = {
                'probe_id': probe['id'], 'kind': probe['kind'], 'model': tag,
                'style': probe.get('style'), 'speaker_id': probe.get('speaker_id'), 'gender': probe.get('gender'),
                'synth_elapsed_s': meta.get('elapsed_s'),
                'output_bytes': meta.get('bytes'),
                'output_duration_s': gf['duration_s'],
                'asr_transcript': transcript,
                'asr_expected_script': script_of(probe['target_text']), 'asr_got_script': script_of(transcript),
                'asr_cer': round(cer, 4), 'asr_char_sim': round(char_sim, 4),
                'speaker_cos_gen_ref': round(cos(g_emb, ref_emb), 4),
                'speaker_cos_gen_target_real': round(cos(g_emb, tgt_emb), 4),
                'speaker_cos_ref_target_real': round(base_emb_sim, 4),
                'feat': gf,
                'style_vs_ref': {
                    'abs_f0_std_st': round(abs((gf['f0_std_st'] or 0.0)-(ref_feat['f0_std_st'] or 0.0)), 3) if gf['f0_std_st'] is not None and ref_feat['f0_std_st'] is not None else None,
                    'abs_f0_mean_st': round(abs((gf['f0_mean_st'] or 0.0)-(ref_feat['f0_mean_st'] or 0.0)), 3) if gf['f0_mean_st'] is not None and ref_feat['f0_mean_st'] is not None else None,
                    'abs_energy_std_db': round(abs(gf['energy_std_db']-ref_feat['energy_std_db']), 3),
                    'rate_rel_err': round(abs((len(exp_norm)/max(gf['duration_s'],0.1))-(len(exp_norm)/max(ref_feat['duration_s'],0.1)))/max(len(exp_norm)/max(ref_feat['duration_s'],0.1),0.1), 3),
                },
                'style_vs_target_real': {
                    'abs_f0_std_st': round(abs((gf['f0_std_st'] or 0.0)-(tgt_feat['f0_std_st'] or 0.0)), 3) if gf['f0_std_st'] is not None and tgt_feat['f0_std_st'] is not None else None,
                    'abs_f0_mean_st': round(abs((gf['f0_mean_st'] or 0.0)-(tgt_feat['f0_mean_st'] or 0.0)), 3) if gf['f0_mean_st'] is not None and tgt_feat['f0_mean_st'] is not None else None,
                    'abs_energy_std_db': round(abs(gf['energy_std_db']-tgt_feat['energy_std_db']), 3),
                    'duration_ratio_gen_target': round(gf['duration_s']/max(tgt_feat['duration_s'],0.1), 3),
                },
                'ref_feat': ref_feat, 'target_real_feat': tgt_feat,
            }
            results.append(row)
        print(f'done probe {pi+1}/{len(PROBES)} {probe["id"]}', flush=True)
    (BASE/'grade_results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

    def mean(vals):
        vals=[v for v in vals if v is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    summary = {'asr_device': asr_device, 'speaker_device': spk_device, 'n_probes': len(PROBES), 'by_model': {}, 'paired': {}}
    for tag in TAGS:
        rows = [r for r in results if r['model']==tag]
        for kind in ['all','clone','style']:
            sub = rows if kind=='all' else [r for r in rows if r['kind']==kind]
            if not sub: continue
            summary['by_model'].setdefault(tag,{})[kind] = {
                'n': len(sub),
                'asr_cer_mean': mean([r['asr_cer'] for r in sub]),
                'asr_char_sim_mean': mean([r['asr_char_sim'] for r in sub]),
                'speaker_cos_gen_ref_mean': mean([r['speaker_cos_gen_ref'] for r in sub]),
                'speaker_cos_gen_target_real_mean': mean([r['speaker_cos_gen_target_real'] for r in sub]),
                'duration_s_mean': mean([r['output_duration_s'] for r in sub]),
                'f0_std_st_mean': mean([r['feat']['f0_std_st'] for r in sub]),
                'energy_std_db_mean': mean([r['feat']['energy_std_db'] for r in sub]),
                'style_vs_ref_abs_f0_std_st': mean([r['style_vs_ref']['abs_f0_std_st'] for r in sub]),
                'style_vs_ref_abs_f0_mean_st': mean([r['style_vs_ref']['abs_f0_mean_st'] for r in sub]),
                'style_vs_ref_abs_energy_std_db': mean([r['style_vs_ref']['abs_energy_std_db'] for r in sub]),
                'style_vs_ref_rate_rel_err': mean([r['style_vs_ref']['rate_rel_err'] for r in sub]),
                'style_vs_target_abs_f0_std_st': mean([r['style_vs_target_real']['abs_f0_std_st'] for r in sub]),
                'style_vs_target_duration_ratio': mean([r['style_vs_target_real']['duration_ratio_gen_target'] for r in sub]),
                'clipped_clips': sum(1 for r in sub if (r['feat']['clipped_samples'] or 0) > 0),
                'non_malayalam_script_clips': sum(1 for r in sub if r['asr_got_script'] not in (None,'MALAYALAM')),
            }
    paired = {}
    for kind in ['all','clone','style']:
        ids = [p['id'] for p in PROBES if kind=='all' or p['kind']==kind]
        rows = []
        for pid in ids:
            b = next((r for r in results if r['model']=='base' and r['probe_id']==pid), None)
            f = next((r for r in results if r['model']=='finetuned' and r['probe_id']==pid), None)
            if not b or not f: continue
            rows.append((b,f))
        if not rows: continue
        def delta(getter): return mean([getter(f)-getter(b) for b,f in rows])
        paired[kind] = {
            'n_pairs': len(rows),
            'delta_asr_cer': delta(lambda r: r['asr_cer']),
            'delta_asr_char_sim': delta(lambda r: r['asr_char_sim']),
            'delta_speaker_cos_gen_ref': delta(lambda r: r['speaker_cos_gen_ref']),
            'delta_speaker_cos_gen_target_real': delta(lambda r: r['speaker_cos_gen_target_real']),
            'improved_asr_cer_pairs': sum(1 for b,f in rows if f['asr_cer'] < b['asr_cer']),
            'improved_speaker_cos_pairs': sum(1 for b,f in rows if f['speaker_cos_gen_ref'] > b['speaker_cos_gen_ref']),
            'delta_style_abs_f0_std_st': delta(lambda r: r['style_vs_ref']['abs_f0_std_st'] or 0.0),
            'delta_style_abs_f0_mean_st': delta(lambda r: r['style_vs_ref']['abs_f0_mean_st'] or 0.0),
            'delta_style_abs_energy_std_db': delta(lambda r: r['style_vs_ref']['abs_energy_std_db']),
            'delta_style_vs_target_abs_f0_std_st': delta(lambda r: r['style_vs_target_real']['abs_f0_std_st'] or 0.0),
        }
    summary['paired'] = paired
    # per-style table
    style_table = {}
    for p in PROBES:
        if p['kind']!='style': continue
        style = p['style']; style_table.setdefault(style, {'base':{}, 'finetuned':{}})
    for style in style_table:
        for tag in TAGS:
            sub = [r for r in results if r['model']==tag and r['kind']=='style' and r['style']==style]
            if not sub: continue
            style_table[style][tag] = {
                'n': len(sub),
                'asr_cer': mean([r['asr_cer'] for r in sub]),
                'asr_char_sim': mean([r['asr_char_sim'] for r in sub]),
                'speaker_cos_gen_ref': mean([r['speaker_cos_gen_ref'] for r in sub]),
                'abs_f0_std_st': mean([r['style_vs_ref']['abs_f0_std_st'] for r in sub]),
                'abs_f0_mean_st': mean([r['style_vs_ref']['abs_f0_mean_st'] for r in sub]),
                'abs_energy_std_db': mean([r['style_vs_ref']['abs_energy_std_db'] for r in sub]),
                'rate_rel_err': mean([r['style_vs_ref']['rate_rel_err'] for r in sub]),
                'f0_std_st_gen': mean([r['feat']['f0_std_st'] for r in sub]),
            }
    summary['by_style'] = style_table
    (BASE/'grade_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=1)[:5000])

if __name__ == '__main__':
    main()
