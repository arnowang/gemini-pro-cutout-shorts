#!/usr/bin/env python3
"""
verify_final.py — Final 4K vertical Short verification:
  resolution (2160x3840), 60 fps, audio/video duration match, no clipping, end-of-video motion.
"""
import json
import re
import subprocess
import sys
import cv2
import numpy as np


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def main():
    path = sys.argv[1]
    rc, out, err = run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", path])
    if rc != 0:
        raise RuntimeError(f"ffprobe failed: {err}")
    info = json.loads(out)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)

    w, h = int(v["width"]), int(v["height"])
    num, den = map(int, v["r_frame_rate"].split("/"))
    fps = num / den
    v_dur = float(v.get("duration", info["format"]["duration"]))
    nb_frames = int(v.get("nb_frames", round(v_dur * fps)))
    a_dur = float(a["duration"]) if a and "duration" in a else 0.0

    _, _, vdet = run(["ffmpeg", "-i", path, "-af", "volumedetect", "-f", "null", "-"])
    m_max = re.search(r"max_volume:\s*([-\d\.]+)\s*dB", vdet)
    m_mean = re.search(r"mean_volume:\s*([-\d\.]+)\s*dB", vdet)
    max_db = float(m_max.group(1)) if m_max else None
    mean_db = float(m_mean.group(1)) if m_mean else None

    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total - 30))
    _, f1 = cap.read()
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total - 2))
    _, f2 = cap.read()
    cap.release()
    end_motion = float(np.mean(np.abs(f2.astype(np.float32) - f1.astype(np.float32)))) if (f1 is not None and f2 is not None) else 0.0

    print("=== FINAL 4K VIDEO VERIFICATION ===")
    print(f"File:        {path}")
    print(f"Resolution:  {w}x{h} {'PASS' if (w, h) == (2160, 3840) else 'FAIL'}")
    print(f"FPS:         {fps:.2f} {'PASS' if abs(fps - 60.0) < 0.05 else 'FAIL'}")
    print(f"Frames:      {nb_frames} (expected ~{round(v_dur * 60)})")
    print(f"Video dur:   {v_dur:.3f}s")
    print(f"Audio dur:   {a_dur:.3f}s {'PASS' if a and abs(a_dur - v_dur) < 0.25 else 'WARN'}")
    print(f"Audio peak:  {max_db} dB (mean: {mean_db} dB) {'PASS (no clip)' if (max_db is not None and max_db < -0.2) else 'CHECK'}")
    print(f"End motion:  mean pixel diff={end_motion:.3f} {'PASS (still moving)' if end_motion > 0.05 else 'WARN (static)'}")


if __name__ == "__main__":
    main()
