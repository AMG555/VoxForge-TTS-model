#!/usr/bin/env python3
import argparse, base64, json, pathlib, sys, time, urllib.request, urllib.error

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--probes', default='/content/voxforge-ml/eval/probes.json')
    ap.add_argument('--out', default='/content/voxforge-ml/eval/outputs')
    ap.add_argument('--steps', type=int, default=32)
    ap.add_argument('--seed', type=int, default=1234)
    args = ap.parse_args()
    probes = json.loads(pathlib.Path(args.probes).read_text(encoding='utf-8'))
    outdir = pathlib.Path(args.out)/args.tag
    outdir.mkdir(parents=True, exist_ok=True)
    url = f'http://127.0.0.1:{args.port}/synthesize'
    logp = outdir/'run.log'
    done = 0
    failed = 0
    with logp.open('w', encoding='utf-8') as log:
        for i, probe in enumerate(probes):
            wav_path = outdir/(probe['id'] + '.wav')
            meta_path = outdir/(probe['id'] + '.json')
            if wav_path.exists() and meta_path.exists() and wav_path.stat().st_size > 1000:
                log.write(f'SKIP {probe["id"]}\n'); log.flush(); continue
            ref_bytes = pathlib.Path(probe['ref_audio']).read_bytes()
            payload = {
                'text': probe['target_text'],
                'language': 'ml',
                'reference_audio': base64.b64encode(ref_bytes).decode('ascii'),
                'reference_transcript': probe['ref_text'],
                'num_step': args.steps,
                'seed': args.seed,
            }
            req = urllib.request.Request(url, data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
                                         headers={'Content-Type':'application/json'}, method='POST')
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=300) as resp:
                    body = resp.read()
                    status = resp.status
                    headers = {k.lower(): v for k, v in resp.headers.items() if k.lower().startswith('x-') or k.lower()=='content-type'}
                elapsed = time.perf_counter() - t0
                if 'audio' not in headers.get('content-type', ''):
                    raise RuntimeError('unexpected content-type ' + str(headers.get('content-type')))
                wav_path.write_bytes(body)
                meta = {'id': probe['id'], 'kind': probe['kind'], 'status': status, 'elapsed_s': round(elapsed,2),
                        'bytes': len(body), 'headers': headers, 'probe': probe}
                meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
                done += 1
                log.write(f'OK {probe["id"]} {elapsed:.1f}s {len(body)}b\n'); log.flush()
            except Exception as exc:
                failed += 1
                detail = ''
                if isinstance(exc, urllib.error.HTTPError):
                    detail = exc.read().decode('utf-8', errors='replace')[:500]
                log.write(f'FAIL {probe["id"]} {type(exc).__name__}: {exc} {detail}\n'); log.flush()
        log.write(f'SUMMARY tag={args.tag} done={done} failed={failed} total={len(probes)}\n')
    print(f'SUMMARY tag={args.tag} done={done} failed={failed} total={len(probes)}')
    return 1 if failed else 0

if __name__ == '__main__':
    raise SystemExit(main())
