#!/usr/bin/env python3
"""
prep.py — Generic sprite trimmer, head-circle normalizer, anchor measurer, ECC aligner,
QA sheet generator, and TypeScript metadata emitter.

Expects images/<slug>/manifest.json:
{
  "chars": ["pose_curious", "pose_happy", ...],
  "closeups": ["pose_hold", "pose_react"],
  "props": ["prop_item"],
  "sets": ["set_bg"],
  "ecc_pairs": [["pose_hold", "pose_react"]]
}

Usage:
  python3 prep.py --slug <slug> --root .
"""
import argparse
import json
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw


def trim_rgba(img: Image.Image, pad: int = 12):
    arr = np.array(img.convert("RGBA"))
    ys, xs = np.where(arr[:, :, 3] > 16)
    if len(xs) == 0:
        raise ValueError("Empty alpha channel")
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(arr.shape[1], int(xs.max()) + 1 + pad)
    y1 = min(arr.shape[0], int(ys.max()) + 1 + pad)
    return Image.fromarray(arr[y0:y1, x0:x1], mode="RGBA"), (x0, y0, x1 - x0, y1 - y0)


def measure_head_and_feet(arr: np.ndarray, is_closeup: bool = False):
    h, w, _ = arr.shape
    alpha = arr[:, :, 3]
    a8 = (alpha > 128).astype(np.uint8)
    ff = np.pad(a8, 1, mode="constant", constant_values=0)
    cv2.floodFill(ff, np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8), (0, 0), 2)
    solid = np.where(ff[1:-1, 1:-1] == 2, 0, 1).astype(np.uint8)

    dt = cv2.distanceTransform(solid, cv2.DIST_L2, 5)
    search_h = int(h * (0.82 if is_closeup else 0.58))
    hy, hx = np.unravel_index(int(dt[:search_h, :].argmax()), dt[:search_h, :].shape)
    hr = float(dt[hy, hx])

    ys, xs = np.where(alpha > 128)
    y_bot, y_top = int(ys.max()), int(ys.min())
    band_top = y_bot - max(4, int((y_bot - y_top) * 0.035))
    foot_xs = xs[ys >= band_top]
    fx = float(np.median(foot_xs)) if len(foot_xs) else float(w / 2.0)

    return {
        "head": {"x": round(float(hx), 2), "y": round(float(hy), 2), "r": round(hr, 2)},
        "feet": {"x": round(fx, 2), "y": round(float(y_bot), 2)},
    }


def measure_interior_hole(arr: np.ndarray):
    hole = (arr[:, :, 3] < 64).astype(np.uint8)
    h, w = hole.shape
    ff = np.pad(hole, 1, mode="constant", constant_values=0)
    cv2.floodFill(ff, np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8), (0, 0), 2)
    ys, xs = np.where(ff[1:-1, 1:-1] == 1)
    if len(xs) == 0:
        return None
    return {
        "cx": round(float((xs.min() + xs.max()) / 2.0), 2),
        "cy": round(float((ys.min() + ys.max()) / 2.0), 2),
        "rx": round(float((xs.max() - xs.min()) / 2.0), 2),
        "ry": round(float((ys.max() - ys.min()) / 2.0), 2),
    }


def compute_ecc_affine(base_raw: np.ndarray, edit_raw: np.ndarray, head_center, head_r):
    bh, bw = base_raw.shape[:2]
    if edit_raw.shape[:2] != (bh, bw):
        edit_raw = cv2.resize(edit_raw, (bw, bh), interpolation=cv2.INTER_AREA)
    g_base = cv2.cvtColor(base_raw[:, :, :3], cv2.COLOR_RGB2GRAY)
    g_edit = cv2.cvtColor(edit_raw[:, :, :3], cv2.COLOR_RGB2GRAY)
    mask = np.zeros((bh, bw), dtype=np.uint8)
    cv2.circle(mask, (int(head_center[0]), int(head_center[1])), int(head_r * 1.15), 255, -1)
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 400, 1e-6)
    try:
        cc, warp = cv2.findTransformECC(g_base, g_edit, warp, cv2.MOTION_AFFINE, criteria, mask, 5)
        inv = np.linalg.inv(np.vstack([warp, [0, 0, 1]]))
        return {
            "cc": round(float(cc), 4),
            "matrix": [round(float(v), 6) for v in [inv[0, 0], inv[1, 0], inv[0, 1], inv[1, 1], inv[0, 2], inv[1, 2]]],
        }
    except Exception:
        return {"cc": 0.0, "matrix": [1, 0, 0, 1, 0, 0]}


def build_qa_sheet(entries, out_path: Path):
    cols = 4
    rows = max(1, (len(entries) + cols - 1) // cols)
    cw, ch = 420, 520
    sheet = Image.new("RGB", (cols * cw, rows * ch), (48, 34, 62))
    draw = ImageDraw.Draw(sheet)
    for idx, (name, img, meta) in enumerate(entries):
        r, c = divmod(idx, cols)
        ox, oy = c * cw, r * ch
        bg_col = (180, 60, 120) if (r + c) % 2 == 0 else (60, 140, 100)
        draw.rectangle([ox + 6, oy + 6, ox + cw - 6, oy + ch - 6], fill=bg_col)
        iw, ih = img.size
        scale = min((cw - 40) / iw, (ch - 80) / ih)
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
        px = ox + (cw - nw) // 2
        py = oy + 44 + (ch - 60 - nh) // 2
        resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
        sheet.paste(resized, (px, py), resized)
        if "head" in meta:
            hx, hy, hr = px + meta["head"]["x"] * scale, py + meta["head"]["y"] * scale, meta["head"]["r"] * scale
            draw.ellipse([hx - hr, hy - hr, hx + hr, hy + hr], outline=(255, 255, 0), width=2)
        if "feet" in meta:
            fx, fy = px + meta["feet"]["x"] * scale, py + meta["feet"]["y"] * scale
            draw.ellipse([fx - 5, fy - 5, fx + 5, fy + 5], fill=(0, 255, 255))
        if "hole" in meta and meta["hole"]:
            hl = meta["hole"]
            draw.ellipse([px + (hl["cx"] - hl["rx"]) * scale, py + (hl["cy"] - hl["ry"]) * scale,
                          px + (hl["cx"] + hl["rx"]) * scale, py + (hl["cy"] + hl["ry"]) * scale], outline=(0, 255, 255), width=2)
        draw.rectangle([ox + 6, oy + 6, ox + cw - 6, oy + 38], fill=(20, 20, 28))
        draw.text((ox + 16, oy + 14), f"{name} ({iw}x{ih})", fill=(255, 255, 255))
    sheet.save(out_path)
    print(f"Saved QA sheet: {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--slug", required=True)
    p.add_argument("--root", default=".")
    args = p.parse_args()

    root = Path(args.root).resolve()
    img_dir = root / "images" / args.slug
    keyed_dir = img_dir / "keyed"
    qa_dir = img_dir / "qa"
    pub_dir = root / "public" / args.slug / "sprites"
    src_out = root / "src" / args.slug / "sprites.ts"

    manifest = json.loads((img_dir / "manifest.json").read_text(encoding="utf-8"))
    chars = manifest.get("chars", [])
    closeups = set(manifest.get("closeups", []))
    props = manifest.get("props", [])
    sets = manifest.get("sets", [])
    ecc_pairs = manifest.get("ecc_pairs", [])

    pub_dir.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)
    src_out.parent.mkdir(parents=True, exist_ok=True)

    sprites_meta, qa_entries, raw_cache = {}, [], {}
    for name in chars + props + sets:
        src = keyed_dir / f"{name}.png"
        if not src.exists():
            print(f"WARN: missing {src}")
            continue
        raw_img = Image.open(src).convert("RGBA")
        raw_cache[name] = np.array(raw_img)
        if name in sets:
            trimmed, trim_box = raw_img, (0, 0, raw_img.width, raw_img.height)
        else:
            trimmed, trim_box = trim_rgba(raw_img, pad=12)
        out_png = pub_dir / f"{name}.png"
        trimmed.save(out_png)
        t_arr = np.array(trimmed)
        meta = {
            "src": f"{args.slug}/sprites/{name}.png",
            "w": trimmed.width,
            "h": trimmed.height,
            "trim": {"x": trim_box[0], "y": trim_box[1], "rawW": raw_img.width, "rawH": raw_img.height},
        }
        if name in chars:
            meta.update(measure_head_and_feet(t_arr, is_closeup=(name in closeups)))
        elif name in props:
            ys, xs = np.where(t_arr[:, :, 3] > 128)
            meta["bbox"] = {"w": int(xs.max() - xs.min()), "h": int(ys.max() - ys.min())}
        elif name in sets:
            hole = measure_interior_hole(t_arr)
            if hole:
                meta["hole"] = hole
        sprites_meta[name] = meta
        qa_entries.append((name, trimmed, meta))
        print(f"Prepped {name}: {trimmed.width}x{trimmed.height}")

    for base_name, edit_name in ecc_pairs:
        if base_name in raw_cache and edit_name in raw_cache:
            hb = sprites_meta[base_name]
            hc = (hb["head"]["x"] + hb["trim"]["x"], hb["head"]["y"] + hb["trim"]["y"])
            sprites_meta[edit_name]["eccToBase"] = compute_ecc_affine(raw_cache[base_name], raw_cache[edit_name], hc, hb["head"]["r"])

    build_qa_sheet(qa_entries, qa_dir / "sheet.png")
    src_out.write_text(
        "// Auto-generated by prep.py — do not edit by hand\n"
        f"export const SPRITES = {json.dumps(sprites_meta, indent=2, ensure_ascii=False)} as const;\n\n"
        "export type SpriteId = keyof typeof SPRITES;\n",
        encoding="utf-8",
    )
    print(f"Wrote {src_out}")


if __name__ == "__main__":
    main()
