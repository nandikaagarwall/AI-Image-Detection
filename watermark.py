"""AI-image watermarking: stamp generated images and detect the stamp later.

Three layers, applied by `stamp()` the moment an image is generated:

  1. VISIBLE   - a small "AI Generated" label in the bottom-right corner.
  2. METADATA  - PNG text chunks (ai_generated, ai_generator, ai_prompt, ...), written by
                 `to_png_bytes()`. Lost when the image is re-encoded (screenshot, JPEG, ...).
  3. INVISIBLE - a 64-bit payload hidden in the pixels (QIM on mid-frequency 8x8 DCT
                 coefficients of the luma channel, repeated over the whole image and
                 majority-voted on extraction). Survives metadata stripping and moderate
                 JPEG compression.

`inspect()` looks for layers 2 and 3 and returns a `WatermarkResult`.

Known limits (be honest about these in the report):
  * The invisible layer is block-aligned. Resizing, rotating or cropping at a non-multiple
    of 8 px destroys it. Metadata is lost on any re-encode. The visible label can be cropped.
  * The key is a constant in this file, so this is a provenance marker, not a security
    feature: anyone who reads the code can forge or remove it.
  * No watermark found does NOT mean the image is real. Fall back to the ML detectors.
"""
from __future__ import annotations

import hashlib
import io
import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin
from scipy.fft import dctn, idctn

WM_TAG = "AIGEN-WM-v1"
LABEL_TEXT = "AI Generated"

BLOCK = 8
PAYLOAD_BITS = 64          # 32-bit magic + 32-bit image id
MAGIC_BITS = 32
DELTA = 20.0               # QIM step. Larger = more robust to JPEG, more visible noise.
COEFS = ((2, 3), (3, 2), (1, 4), (4, 1))   # mid-frequency coefficients inside each 8x8 block
MAX_MAGIC_ERRORS = 4       # of 32. Chance of a false hit on an unmarked image is ~1e-5.
MIN_BLOCKS_PER_BIT = 8     # refuse to decide on tiny images
MIN_SIDE = 64

META_KEYS = ("ai_generated", "ai_generator", "ai_prompt", "ai_timestamp", "ai_watermark", "ai_id")


def _bits(data: bytes, n: int) -> np.ndarray:
    arr = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
    return arr[:n].astype(np.int8)


MAGIC = _bits(hashlib.sha256(WM_TAG.encode()).digest(), MAGIC_BITS)


def _tile_map(nby: int, nbx: int) -> np.ndarray:
    """Which payload bit each block carries: a fixed pseudo-random 8x8 tile repeated over the grid."""
    rng = np.random.default_rng(0xA16E7)
    tile = rng.permutation(PAYLOAD_BITS).reshape(8, 8)
    return np.tile(tile, (nby // 8 + 1, nbx // 8 + 1))[:nby, :nbx]


def _blocks(y: np.ndarray) -> tuple[np.ndarray, int, int]:
    h, w = (y.shape[0] // BLOCK) * BLOCK, (y.shape[1] // BLOCK) * BLOCK
    nby, nbx = h // BLOCK, w // BLOCK
    b = y[:h, :w].reshape(nby, BLOCK, nbx, BLOCK).transpose(0, 2, 1, 3)
    return b, nby, nbx


# --------------------------------------------------------------------------- invisible layer
def _embed_pixels(img: Image.Image, payload: np.ndarray) -> Image.Image:
    ycc = np.asarray(img.convert("YCbCr"), dtype=np.float64)
    y = ycc[..., 0].copy()
    blocks, nby, nbx = _blocks(y)
    if nby < 1 or nbx < 1:
        return img
    d = dctn(blocks, axes=(2, 3), norm="ortho")
    bit = payload[_tile_map(nby, nbx)].astype(np.float64)          # (nby, nbx)
    for (u, v) in COEFS:
        c = d[:, :, u, v]
        k = np.round((c / DELTA - bit) / 2.0)
        d[:, :, u, v] = (2 * k + bit) * DELTA
    rec = idctn(d, axes=(2, 3), norm="ortho").transpose(0, 2, 1, 3).reshape(nby * BLOCK, nbx * BLOCK)
    y[: nby * BLOCK, : nbx * BLOCK] = rec
    ycc[..., 0] = np.clip(np.round(y), 0, 255)
    out = Image.fromarray(ycc.astype(np.uint8), mode="YCbCr").convert("RGB")
    return out


def _extract_pixels(img: Image.Image) -> tuple[np.ndarray, np.ndarray] | None:
    """Returns (bits[64], per-bit confidence in 0..1) or None if the image is too small."""
    if min(img.size) < MIN_SIDE:
        return None
    y = np.asarray(img.convert("YCbCr"), dtype=np.float64)[..., 0]
    blocks, nby, nbx = _blocks(y)
    if nby * nbx < PAYLOAD_BITS * MIN_BLOCKS_PER_BIT:
        return None
    d = dctn(blocks, axes=(2, 3), norm="ortho")
    soft = np.zeros((nby, nbx))
    for (u, v) in COEFS:
        soft += np.cos(np.pi * d[:, :, u, v] / DELTA)             # +1 -> bit 0, -1 -> bit 1
    idx = _tile_map(nby, nbx)
    tot = np.bincount(idx.ravel(), weights=soft.ravel(), minlength=PAYLOAD_BITS)
    cnt = np.bincount(idx.ravel(), minlength=PAYLOAD_BITS) * len(COEFS)
    mean = tot / np.maximum(cnt, 1)
    return (mean < 0).astype(np.int8), np.abs(mean)


# --------------------------------------------------------------------------- visible layer
def _font(size: int):
    for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                                                # Pillow < 10.1
        return ImageFont.load_default()


def _draw_label(img: Image.Image, text: str = LABEL_TEXT) -> Image.Image:
    base = img.convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    font = _font(max(12, int(min(base.size) * 0.035)))
    l, t, r, b = draw.textbbox((0, 0), text, font=font)
    tw, th = r - l, b - t
    pad = max(4, th // 2)
    margin = max(6, int(min(base.size) * 0.015))
    x1, y1 = base.width - margin, base.height - margin
    x0, y0 = x1 - tw - 2 * pad, y1 - th - 2 * pad
    draw.rounded_rectangle((x0, y0, x1, y1), radius=pad, fill=(0, 0, 0, 150))
    draw.text((x0 + pad - l, y0 + pad - t), text, font=font, fill=(255, 255, 255, 235))
    return Image.alpha_composite(base, layer).convert("RGB")


# --------------------------------------------------------------------------- public API
def stamp(img: Image.Image, generator_name: str = "unknown", prompt: str = "",
          visible: bool = True, invisible: bool = True) -> Image.Image:
    """Watermark a freshly generated image. Metadata lives in `img.info`; write it with to_png_bytes()."""
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    img_id = hashlib.sha256(f"{generator_name}|{prompt}|{ts}".encode()).digest()
    out = img.convert("RGB")
    if visible:
        out = _draw_label(out)                       # label first, so the pixel payload is applied on top
    if invisible:
        out = _embed_pixels(out, np.concatenate([MAGIC, _bits(img_id, 32)]))
    out.info = {
        "ai_generated": "true", "ai_generator": generator_name, "ai_prompt": prompt[:1000],
        "ai_timestamp": ts, "ai_watermark": WM_TAG, "ai_id": img_id[:4].hex(),
    }
    return out


def to_png_bytes(img: Image.Image) -> bytes:
    """Encode as PNG including the watermark metadata held in img.info."""
    meta = PngImagePlugin.PngInfo()
    for k in META_KEYS:
        if k in img.info:
            meta.add_text(k, str(img.info[k]))
    buf = io.BytesIO()
    img.save(buf, format="PNG", pnginfo=meta)
    return buf.getvalue()


@dataclass
class WatermarkResult:
    metadata_found: bool = False
    pixel_found: bool = False
    magic_errors: int | None = None          # bit errors against the 32-bit magic (None = not checked)
    pixel_id: str | None = None
    metadata: dict = field(default_factory=dict)
    note: str = ""

    @property
    def found(self) -> bool:
        return self.metadata_found or self.pixel_found

    @property
    def summary(self) -> str:
        parts = []
        if self.metadata_found:
            parts.append("metadata tag")
        if self.pixel_found:
            parts.append(f"invisible pixel watermark ({self.magic_errors}/{MAGIC_BITS} magic-bit errors)")
        return " + ".join(parts) if parts else "no watermark found"


def inspect(img: Image.Image) -> WatermarkResult:
    """Look for our watermark. Pass the image as opened (before .convert) so PNG metadata is still present."""
    res = WatermarkResult()
    info = getattr(img, "info", {}) or {}
    res.metadata = {k: info[k] for k in META_KEYS if k in info}
    res.metadata_found = info.get("ai_watermark") == WM_TAG and str(info.get("ai_generated")).lower() == "true"

    ext = _extract_pixels(img)
    if ext is None:
        res.note = "image too small for the pixel watermark check"
        return res
    bits, conf = ext
    res.magic_errors = int(np.sum(bits[:MAGIC_BITS] != MAGIC))
    res.pixel_found = res.magic_errors <= MAX_MAGIC_ERRORS
    if res.pixel_found:
        res.pixel_id = np.packbits(bits[MAGIC_BITS:]).tobytes().hex()
    return res
