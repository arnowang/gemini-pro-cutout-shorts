#!/usr/bin/env python3
"""
calibrate_vo.py — Measure 20ms RMS silences (<-42 dB for >= 0.18s) on voiceover WAV
and print calibrated timeline landmarks alongside Whisper word timestamps.

Usage:
  python3 calibrate_vo.py --vo public/<slug>/vo/take1.wav --words images/<slug>/words.json [--offset 0.10]
"""
import argparse
import json
import math
import wave
from pathlib import Path
import numpy as np


def load_wav_mono(path: Path):
    with wave.open(str(path), "rb") as wf:
        sr, ch, sw = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width {sw}")
    return sr, (data.reshape(-1, ch).mean(axis=1) if ch > 1 else data)


def detect_silences(sr: int, x: np.ndarray, win_s: float = 0.020, thresh_db: float = -42.0, min_dur: float = 0.18):
    step = int(sr * win_s)
    n_win = len(x) // step
    silences, start = [], None
    for i in range(n_win):
        seg = x[i * step : (i + 1) * step]
        db = 20.0 * math.log10(float(np.sqrt(np.mean(seg * seg)) + 1e-12))
        if db < thresh_db and start is None:
            start = i
        elif db >= thresh_db and start is not None:
            dur = (i - start) * win_s
            if dur >= min_dur:
                silences.append({"start": round(start * win_s, 3), "end": round(i * win_s, 3), "dur": round(dur, 3)})
            start = None
    if start is not None and (n_win - start) * win_s >= min_dur:
        silences.append({"start": round(start * win_s, 3), "end": round(n_win * win_s, 3), "dur": round((n_win - start) * win_s, 3)})
    return silences


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vo", required=True)
    p.add_argument("--words", required=True)
    p.add_argument("--offset", type=float, default=0.10)
    args = p.parse_args()

    sr, x = load_wav_mono(Path(args.vo))
    dur = round(len(x) / sr, 3)
    sils = detect_silences(sr, x)
    meta = json.loads(Path(args.words).read_text(encoding="utf-8"))

    print(f"VO duration: {dur:.3f}s (comp duration target: {args.offset + dur + 0.65:.3f}s)")
    print("\n=== Measured RMS Silences (>=0.18s below -42 dB, shifted by +offset) ===")
    for s in sils:
        print(f"  [{s['start'] + args.offset:6.3f}s -> {s['end'] + args.offset:6.3f}s] dur={s['dur']:.3f}s")

    print("\n=== Sentences (shifted by +offset) ===")
    for s in meta.get("sentences", []):
        print(f"  S{s['idx']}: [{s['start'] + args.offset:6.3f}s -> {s['end'] + args.offset:6.3f}s] {s['text']}")

    print("\n=== Words (shifted by +offset) ===")
    for w in meta.get("words", []):
        print(f"  {w['start'] + args.offset:6.3f}-{w['end'] + args.offset:6.3f}  {w['word']}")


if __name__ == "__main__":
    main()
