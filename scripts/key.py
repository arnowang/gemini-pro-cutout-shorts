#!/usr/bin/env python3
"""
key.py — Flat-colour flood-fill keyer with 3px black-ink edge un-blending for 2D cutout cartoons.

Usage:
  python3 key.py input.jpg output.png [--tol 58] [--interior-green]
"""
import argparse
import numpy as np
import cv2
from PIL import Image


def key_image(in_path: str, out_path: str, tol: float = 58.0, interior_green: bool = False):
    im = np.array(Image.open(in_path).convert("RGB"), dtype=np.float32)
    h, w, _ = im.shape

    if interior_green:
        r, g, b = im[:, :, 0], im[:, :, 1], im[:, :, 2]
        greenness = g - np.maximum(r, b)
        is_green = (greenness > 55) & (g > 110)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(is_green.astype(np.uint8), connectivity=8)
        bg = np.zeros((h, w), dtype=bool)
        if num_labels > 1:
            largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            bg = labels == largest
        bgc = np.median(im[bg], axis=0) if bg.any() else np.array([0.0, 255.0, 0.0], dtype=np.float32)
        dist = np.sqrt(((im - bgc) ** 2).sum(axis=2))
    else:
        borders = np.concatenate([im[0, :], im[-1, :], im[:, 0], im[:, -1]], axis=0)
        bgc = np.median(borders, axis=0)
        dist = np.sqrt(((im - bgc) ** 2).sum(axis=2))
        near = (dist < tol).astype(np.uint8)

        padded = np.ones((h + 2, w + 2), dtype=np.uint8)
        padded[1:-1, 1:-1] = near
        ff_mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
        cv2.floodFill(padded, ff_mask, (0, 0), 2)
        bg = padded[1:-1, 1:-1] == 2

        tight_bg = (dist < min(tol * 0.65, 36.0)) & (~bg)
        num_l, lbl, stats, _ = cv2.connectedComponentsWithStats(tight_bg.astype(np.uint8), connectivity=4)
        for idx in range(1, num_l):
            if stats[idx, cv2.CC_STAT_AREA] >= 80:
                bg |= (lbl == idx)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    dilated = cv2.dilate(bg.astype(np.uint8), kernel, iterations=1).astype(bool)
    edge = dilated & (~bg)

    alpha = np.ones((h, w), dtype=np.float32)
    alpha[bg] = 0.0

    ink = np.array([15.0, 15.0, 15.0], dtype=np.float32)
    denom = float(np.sqrt(((ink - bgc) ** 2).sum())) + 1e-6

    out_rgb = im.copy()
    if edge.any():
        a_edge = np.clip(dist[edge] / (denom * 0.85), 0.0, 1.0)
        vec = im[edge] - bgc
        ink_vec = ink - bgc
        proj = (vec * ink_vec).sum(axis=1) / (denom * denom)
        is_fringe = (proj > -0.1) & (dist[edge] < denom * 0.92)

        final_a = np.where(is_fringe, a_edge, 1.0)
        alpha[edge] = final_a

        partial = is_fringe & (final_a > 0.02) & (final_a < 0.99)
        if partial.any():
            edge_idx = np.where(edge)
            py, px = edge_idx[0][partial], edge_idx[1][partial]
            pa = final_a[partial][:, None]
            out_rgb[py, px] = np.clip((im[py, px] - (1.0 - pa) * bgc) / pa, 0.0, 255.0)

    out_rgb[alpha <= 0.01] = 0.0
    rgba = np.dstack([out_rgb, alpha * 255.0]).clip(0, 255).astype(np.uint8)
    Image.fromarray(rgba, mode="RGBA").save(out_path)
    opaque_pct = float((alpha > 0.5).mean() * 100.0)
    print(f"Keyed {in_path} -> {out_path} (bg={bgc.round(1).tolist()}, opaque={opaque_pct:.1f}%)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--tol", type=float, default=58.0)
    p.add_argument("--interior-green", action="store_true")
    args = p.parse_args()
    key_image(args.input, args.output, tol=args.tol, interior_green=args.interior_green)


if __name__ == "__main__":
    main()
