#!/usr/bin/env python3
"""
pop_scan.py — Frame-to-frame pop detector on a 0.5x preview MP4 (270x480 blurred).
Flags frames whose mean difference exceeds 2.2x the local rolling median.
"""
import sys
import cv2
import numpy as np


def scan(video_path: str, fps: float = 60.0):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    diffs, prev = [], None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        blur = cv2.GaussianBlur(cv2.resize(frame, (270, 480), interpolation=cv2.INTER_AREA), (5, 5), 0).astype(np.float32)
        if prev is not None:
            diffs.append(float(np.mean(np.abs(blur - prev))))
        prev = blur
    cap.release()

    arr = np.array(diffs, dtype=np.float32)
    print(f"Scanned {len(arr) + 1} frames ({(len(arr) + 1) / fps:.2f}s @ {fps}fps)")
    win = 15
    flags = []
    for i, d in enumerate(arr):
        med = float(np.median(arr[max(0, i - win) : min(len(arr), i + win + 1)]))
        if d > max(1.2, med * 2.2):
            flags.append((i + 1, (i + 1) / fps, d, med))
    print(f"Flagged {len(flags)} transitions:")
    for fnum, t, d, med in flags:
        print(f"  frame {fnum:4d} (t={t:6.3f}s): diff={d:6.2f} (local_med={med:5.2f}, ratio={d / max(med, 0.01):.1f}x)")


if __name__ == "__main__":
    scan(sys.argv[1])
