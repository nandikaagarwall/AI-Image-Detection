"""Robustness test for the AI watermark (watermark.py).

Stamps every image in evaluation/images/{pollinations,real}, applies common edits and checks whether the
invisible pixel watermark and the PNG metadata survive. Also checks for false positives on UNSTAMPED images.
Writes evaluation/watermark_report.md.

Run:  python test_watermark.py
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image

import watermark

ROOT = Path(__file__).parent
IMG_DIRS = [ROOT / "evaluation" / "images" / "pollinations", ROOT / "evaluation" / "images" / "real"]


def jpeg(q):
    def f(im):
        b = io.BytesIO()
        im.convert("RGB").save(b, "JPEG", quality=q)
        b.seek(0)
        return Image.open(b)
    return f


def png_roundtrip(im):                       # what the Download button produces
    return Image.open(io.BytesIO(watermark.to_png_bytes(im)))


def reencode_png(im):                        # a screenshot / re-save: pixels kept, metadata gone
    b = io.BytesIO()
    im.convert("RGB").save(b, "PNG")
    b.seek(0)
    return Image.open(b)


def noise(sigma):
    def f(im):
        a = np.asarray(im.convert("RGB"), float) + np.random.default_rng(0).normal(0, sigma, (im.height, im.width, 3))
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return f


EDITS = {
    "none (PNG download)": png_roundtrip,
    "re-saved PNG (metadata stripped)": reencode_png,
    "JPEG q95": jpeg(95), "JPEG q75": jpeg(75), "JPEG q60": jpeg(60),
    "Gaussian noise sigma=4": noise(4),
    "crop right/bottom 30% (grid kept)": lambda im: im.convert("RGB").crop((0, 0, int(im.width * .7) // 8 * 8, int(im.height * .7) // 8 * 8)),
    "crop 5 px off the left/top": lambda im: im.convert("RGB").crop((5, 5, im.width, im.height)),
    "resize to 50%": lambda im: im.convert("RGB").resize((im.width // 2, im.height // 2)),
}


def main():
    files = [p for d in IMG_DIRS if d.exists() for p in sorted(d.iterdir()) if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    assert files, "no test images found in evaluation/images"
    originals = [Image.open(p).convert("RGB") for p in files]

    fp = sum(watermark.inspect(Image.open(p)).found for p in files)
    psnrs = []
    stamped = []
    for im in originals:
        s = watermark.stamp(im, "test", "test prompt")
        stamped.append(s)
        inv = watermark.stamp(im, "test", "test prompt", visible=False)
        mse = ((np.asarray(im, float) - np.asarray(inv, float)) ** 2).mean()
        psnrs.append(10 * np.log10(255 ** 2 / mse))

    rows = []
    for name, fn in EDITS.items():
        px = meta = 0
        for s in stamped:
            r = watermark.inspect(fn(s))
            px += r.pixel_found
            meta += r.metadata_found
        rows.append((name, px, meta))

    n = len(files)
    lines = [
        "# Watermark robustness report", "",
        f"{n} images stamped (visible label + PNG metadata + invisible pixel watermark).", "",
        f"* False positives on {n} UNSTAMPED images: **{fp}/{n}**",
        f"* Invisible layer alone, PSNR vs original: **{np.mean(psnrs):.1f} dB** (>35 dB is not noticeable to the eye)", "",
        "| Edit applied after stamping | Pixel watermark found | Metadata tag found |", "|---|---|---|",
    ]
    lines += [f"| {name} | {px}/{n} | {meta}/{n} |" for name, px, meta in rows]
    lines += ["", "Metadata is kept here only when the edit is done in memory; any real re-encode (JPEG, screenshot) removes it."]
    out = ROOT / "evaluation" / "watermark_report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
