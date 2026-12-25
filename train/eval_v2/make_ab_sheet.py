#!/usr/bin/env python3
"""Build a blind base-vs-finetuned A/B listening kit for native listeners.

Outputs under <eval>/ab/:
  wav/<probe_id>__A.wav, <probe_id>__B.wav   (model labels hidden)
  refs/<probe_id>__ref.wav, <probe_id>__target_real.wav
  ab_manifest.json   (public: probe id, kind, style/scenario, gender, target text,
                      A/B wav paths, ref path, target real path)
  ab_answer_key.json (PRIVATE: item_id -> {A: tag, B: tag, probed_label})
  ab_rating_sheet.csv (empty rating columns for listener: naturalness A/B,
                       speaker similarity A/B, emotion/style match A/B, preference)
  ab_listen.html (simple local player page; does not reveal labels)
"""
import argparse
import base64
import csv
import hashlib
import json
import pathlib
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default="/content/voxforge-ml/eval")
    ap.add_argument("--salt", default="voxforge-ml-v2-ab")
    args = ap.parse_args()
    base = pathlib.Path(args.eval_dir)
    probes = json.loads((base / "probes.json").read_text(encoding="utf-8"))
    ab = base / "ab"
    for sub in ["wav", "refs"]:
        (ab / sub).mkdir(parents=True, exist_ok=True)
    manifest = []
    key = {}
    rows = []
    for p in probes:
        bw = base / "outputs" / "base" / (p["id"] + ".wav")
        fw = base / "outputs" / "finetuned" / (p["id"] + ".wav")
        if not bw.exists() or not fw.exists():
            print("SKIP missing outputs", p["id"])
            continue
        digest = hashlib.sha256((args.salt + p["id"]).encode()).digest()
        swap = bool(digest[0] & 1)
        a_tag, b_tag = ("finetuned", "base") if swap else ("base", "finetuned")
        src = {"base": bw, "finetuned": fw}
        wa = ab / "wav" / (p["id"] + "__A.wav")
        wb = ab / "wav" / (p["id"] + "__B.wav")
        if not wa.exists():
            shutil.copyfile(src[a_tag], wa)
        if not wb.exists():
            shutil.copyfile(src[b_tag], wb)
        ref_dst = ab / "refs" / (p["id"] + "__ref.wav")
        tgt_dst = ab / "refs" / (p["id"] + "__target_real.wav")
        if not ref_dst.exists():
            shutil.copyfile(p["ref_audio"], ref_dst)
        if not tgt_dst.exists():
            shutil.copyfile(p["target_wav"], tgt_dst)
        item = {
            "item_id": p["id"],
            "kind": p["kind"],
            "style_or_scenario": p["style"],
            "gender": p["gender"],
            "target_text": p["target_text"],
            "ref_transcript": p["ref_text"],
            "wav_A": str(wa.relative_to(ab)).replace("\\", "/"),
            "wav_B": str(wb.relative_to(ab)).replace("\\", "/"),
            "ref_wav": str(ref_dst.relative_to(ab)).replace("\\", "/"),
            "target_real_wav": str(tgt_dst.relative_to(ab)).replace("\\", "/"),
        }
        manifest.append(item)
        key[p["id"]] = {"A": a_tag, "B": b_tag, "salt": args.salt}
        rows.append({
            "item_id": p["id"], "kind": p["kind"], "style_or_scenario": p["style"],
            "gender": p["gender"], "target_text": p["target_text"],
            "preferred (A/B/tie)": "", "naturalness_1to5_A": "", "naturalness_1to5_B": "",
            "speaker_similarity_1to5_A": "", "speaker_similarity_1to5_B": "",
            "emotion_style_match_1to5_A": "", "emotion_style_match_1to5_B": "",
            "intelligibility_1to5_A": "", "intelligibility_1to5_B": "", "notes": "",
        })
    (ab / "ab_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (ab / "ab_answer_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (ab / "ab_rating_sheet.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            w.writeheader()
            w.writerows(rows)
    # Minimal local player page; A/B order random per item, answer key not embedded.
    html = ["""<!doctype html><html><head><meta charset="utf-8"><title>VoxForge Malayalam A/B listening</title>
<style>body{font-family:system-ui,sans-serif;max-width:900px;margin:24px auto;padding:0 16px} .card{border:1px solid #ddd;border-radius:8px;padding:12px;margin:12px 0} audio{width:100%;margin:4px 0} .meta{font-size:13px;color:#444} .text{font-size:16px;margin:6px 0}</style></head><body>
<h1>VoxForge Malayalam A/B listening sheet</h1>
<p>Listen to reference, A, and B; rate each on the 1–5 scales in <code>ab_rating_sheet.csv</code> (or a copy). A/B order is randomized per item; answer key is withheld until ratings are complete.</p>"""]
    for it in manifest:
        html.append("<div class='card'>")
        html.append(f"<div class='meta'>{it['item_id']} · {it['kind']} · {it['style_or_scenario']} · {it['gender']}</div>")
        html.append(f"<div class='text'>{it['target_text']}</div>")
        html.append(f"<div class='meta'>Reference (ref transcript): {it['ref_transcript']}</div>")
        html.append(f"<audio controls preload='none' src='{it['ref_wav']}'></audio>")
        html.append(f"<audio controls preload='none' src='{it['wav_A']}'></audio>")
        html.append(f"<audio controls preload='none' src='{it['wav_B']}'></audio>")
        html.append("</div>")
    html.append("</body></html>")
    (ab / "ab_listen.html").write_text("\n".join(html), encoding="utf-8")
    print(json.dumps({"items": len(manifest), "clone_items": sum(1 for x in manifest if x["kind"] == "clone"), "style_items": sum(1 for x in manifest if x["kind"] == "style"), "ab_dir": str(ab)}, indent=2))


if __name__ == "__main__":
    main()
