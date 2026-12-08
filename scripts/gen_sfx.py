#!/usr/bin/env python3
"""
gen_sfx.py — Pure-NumPy procedural cartoon & sci-fi SFX synthesizer (zero external deps beyond numpy).
Peak-normalises every WAV to -1 dBFS and measures onset/peak timestamps into JSON.

Usage:
  python3 gen_sfx.py --out-dir public/<slug>/sfx --meta-out images/<slug>/sfx_meta.json
"""
import argparse
import json
import math
import wave
from pathlib import Path
import numpy as np

SR = 48000
RNG = np.random.default_rng(42)


def _fft_filter(x, mask_fn):
    n = len(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    return np.fft.irfft(np.fft.rfft(x) * mask_fn(freqs), n=n)


def bandpass(x, lo, hi, order=4):
    lo, hi = max(20.0, float(lo)), min(SR * 0.48, float(hi))
    def m(f):
        fs = np.maximum(f, 1e-6)
        return np.where(f > 0, (1.0 / np.sqrt(1.0 + (lo / fs) ** (2 * order))) * (1.0 / np.sqrt(1.0 + (fs / hi) ** (2 * order))), 0.0)
    return _fft_filter(x, m)


def lowpass(x, fc, order=4):
    fc = min(SR * 0.48, float(fc))
    return _fft_filter(x, lambda f: 1.0 / np.sqrt(1.0 + (f / fc) ** (2 * order)))


def highpass(x, fc, order=4):
    fc = max(20.0, float(fc))
    return _fft_filter(x, lambda f: np.where(f > 0, 1.0 / np.sqrt(1.0 + (fc / np.maximum(f, 1e-6)) ** (2 * order)), 0.0))


def pink_noise(n):
    white = RNG.standard_normal(n)
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    return np.fft.irfft(np.fft.rfft(white) * np.where(freqs > 0, 1.0 / np.sqrt(np.maximum(freqs, 1.0)), 0.0), n=n)


def write_wav_int16(path: Path, samples: np.ndarray, sr: int = SR):
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def save_norm(out_dir: Path, name: str, x: np.ndarray, target_dbfs: float = -1.0):
    x = np.asarray(x, dtype=np.float64)
    fade = min(int(SR * 0.004), len(x) // 8)
    if fade > 1:
        x[:fade] *= np.linspace(0, 1, fade)
        x[-fade:] *= np.linspace(1, 0, fade)
    y = np.clip(x * ((10.0 ** (target_dbfs / 20.0)) / (float(np.max(np.abs(x))) + 1e-12)), -1.0, 1.0)
    write_wav_int16(out_dir / f"{name}.wav", y, SR)
    env = np.abs(y)
    pk = int(np.argmax(env))
    above = np.where(env >= float(env[pk]) * (10.0 ** (-24.0 / 20.0)))[0]
    onset_s = float(above[0] / SR) if len(above) else 0.0
    return {"file": f"{name}.wav", "dur": round(len(y) / SR, 4), "onset": round(onset_s, 4), "peak": round(pk / SR, 4)}


def make_pop(f0=240.0, f1=980.0, dur=0.095):
    t = np.arange(int(SR * dur)) / SR
    k = math.log(f1 / f0) / dur
    phase = 2 * np.pi * f0 * (np.exp(k * t) - 1.0) / k
    env = np.sin(np.pi * np.clip(t / 0.012, 0, 0.5)) * np.exp(-t / 0.022)
    return (np.sin(phase) + 0.22 * np.sin(2.0 * phase)) * env + bandpass(RNG.standard_normal(len(t)), 1800, 5000) * np.exp(-t / 0.005) * 0.25


def make_click():
    t = np.arange(int(SR * 0.06)) / SR
    imp = 0.65 * np.sin(2 * np.pi * 1650 * t) * np.exp(-t / 0.004) + 0.45 * np.sin(2 * np.pi * 3400 * t) * np.exp(-t / 0.0025) + 0.4 * bandpass(RNG.standard_normal(len(t)), 1200, 6000) * np.exp(-t / 0.003)
    s = int(0.014 * SR)
    y = imp.copy()
    y[s:] += 0.45 * imp[:-s]
    return y


def make_whoosh():
    dur = 0.30
    t = np.arange(int(SR * dur)) / SR
    wn = pink_noise(len(t))
    return bandpass(wn, 260, 1550, 3) * np.exp(-0.5 * ((t - dur * 0.45) / (dur * 0.20)) ** 2) + bandpass(wn, 800, 2800, 2) * np.exp(-0.5 * ((t - dur * 0.50) / (dur * 0.14)) ** 2) * 0.45


def make_boing():
    t = np.arange(int(SR * 0.42)) / SR
    f = 210.0 + 75.0 * np.sin(2 * np.pi * 15.0 * t) * np.exp(-t * 2.8) + 90.0 * (1 - np.exp(-t * 8.0))
    phase = 2 * np.pi * np.cumsum(f) / SR
    return (np.sin(phase) + 0.28 * np.sin(2 * phase)) * (1 - np.exp(-t / 0.008)) * np.exp(-t / 0.17) + np.sin(2 * np.pi * 420 * t) * np.exp(-t / 0.015) * 0.4


def make_stamp():
    t = np.arange(int(SR * 0.20)) / SR
    return np.sin(2 * np.pi * (150 * np.exp(-t * 32) + 52) * t) * np.exp(-t / 0.055) * 0.9 + bandpass(RNG.standard_normal(len(t)), 500, 3600) * np.exp(-t / 0.014) * 0.65


def make_catch():
    t = np.arange(int(SR * 0.14)) / SR
    return np.sin(2 * np.pi * (190 * np.exp(-t * 28) + 65) * t) * np.exp(-t / 0.028) * 0.85 + np.sin(2 * np.pi * 2150 * t) * np.exp(-t / 0.022) * 0.22 + bandpass(RNG.standard_normal(len(t)), 400, 1800) * np.exp(-t / 0.012) * 0.35


def make_inhale():
    dur = 0.44
    t = np.arange(int(SR * dur)) / SR
    wn, y = pink_noise(len(t)), np.zeros_like(t)
    steps, chunk = 16, len(t) // 16
    for i in range(steps):
        a, b = i * chunk, (len(t) if i == steps - 1 else (i + 1) * chunk)
        y[a:b] = bandpass(wn[a:b], 280 + i * 75, 930 + i * 75, 2)
    env = (t / dur) ** 1.4 * np.exp(-np.maximum(0, t - dur * 0.85) / 0.03)
    return y * env * 1.4 + np.sin(2 * np.pi * (420 + 480 * (t / dur) ** 2) * t) * 0.14 * env


def make_splat():
    t = np.arange(int(SR * 0.28)) / SR
    y = np.sin(2 * np.pi * (160 * np.exp(-t * 25) + 55) * t) * np.exp(-t / 0.045) * 0.7 + bandpass(RNG.standard_normal(len(t)), 350, 2200) * np.exp(-t / 0.05) * 0.56
    for ts, f0_b in [(0.02, 310), (0.06, 460), (0.11, 580)]:
        b = make_pop(f0_b, f0_b * 2.5, 0.065) * 0.5
        idx = int(ts * SR)
        y[idx : min(len(y), idx + len(b))] += b[: max(0, len(y) - idx)]
    return y


def make_boom():
    t = np.arange(int(SR * 0.65)) / SR
    sub = np.sin(2 * np.pi * np.cumsum(140.0 * np.exp(-t * 11.0) + 42.0) / SR) * np.exp(-t / 0.18)
    rumble = lowpass(pink_noise(len(t)), 320, 3) * np.exp(-t / 0.22) * 0.9
    crack = bandpass(RNG.standard_normal(len(t)), 600, 3200) * np.exp(-t / 0.03) * 0.5
    return sub * 0.9 + rumble + crack


def make_room_bed(dur=30.0):
    n = int(SR * dur)
    t = np.arange(n) / SR
    noise = highpass(lowpass(pink_noise(n), 150, 3), 32, 2)
    return (noise * 0.9 + 0.12 * (0.25 * np.sin(2 * np.pi * 62 * t) + 0.12 * np.sin(2 * np.pi * 124 * t))) * (0.85 + 0.15 * np.sin(2 * np.pi * 0.18 * t))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--meta-out", required=True)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_out = Path(args.meta_out)
    meta_out.parent.mkdir(parents=True, exist_ok=True)

    gens = {
        "room_bed": make_room_bed,
        "pop": make_pop,
        "click": make_click,
        "whoosh": make_whoosh,
        "boing": make_boing,
        "stamp": make_stamp,
        "catch": make_catch,
        "inhale": make_inhale,
        "splat": make_splat,
        "boom": make_boom,
    }
    meta = {k: save_norm(out_dir, k, fn()) for k, fn in gens.items()}
    meta_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Generated {len(meta)} base SFX in {out_dir}")


if __name__ == "__main__":
    main()
