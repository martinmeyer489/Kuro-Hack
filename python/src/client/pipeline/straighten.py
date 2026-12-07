"""Straighten tilted pages before anything reads them. No model call: deterministic and free.

Two cases:
  - page rotated in the PDF (/Rotate 90/180/270): the rotation is removed (vectors and text stay intact), so every
    later step works in one coordinate system;
  - scanned page that is slightly skewed (0.3 .. 20 degrees): drawings are full of long horizontal/vertical lines
    (walls, frames, title block), so the skew is the length-weighted median angle of those lines (Hough transform).
    The picture is rotated back and written into a new one-page PDF, which then goes through the pipeline as usual.

Why not ask a model? Vision models can tell "sideways" from "upright", but they cannot measure a 3.4 degree tilt; and
the straightening itself has to happen in code anyway. Only picture-only pages are deskewed: re-rendering a vector page
would throw away the metadata track and the rule-based count, and symbols may be rotated on a plan anyway.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
import pymupdf as fitz

from client.pipeline.preflight import DocProfile

MIN_SKEW, MAX_SKEW = 0.3, 20.0  # degrees: below = noise, above = probably not a tilted scan
DETECT_LONG_EDGE = 3000  # px used to measure the angle (0.02 degree per px over the long edge)
MIN_LINES = 8


@dataclass
class Straightened:
    pdf: bytes
    changed: bool
    rotation_removed: int = 0
    skew_deg: float | None = None  # measured skew (positive = drawing turned clockwise)
    note: str = ""


def _gray(page: fitz.Page, long_edge: int) -> tuple[np.ndarray, float]:
    zoom = long_edge / max(page.rect.width, page.rect.height)
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csGRAY, alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy(), zoom


def measure_skew(gray: np.ndarray) -> tuple[float | None, int]:
    """Skew in degrees (positive = content turned clockwise on screen) and the number of lines that agree."""
    ink = (gray < 160).astype(np.uint8) * 255
    h, w = ink.shape
    min_len = int(0.08 * min(h, w))
    lines = cv2.HoughLinesP(ink, 1, np.pi / 1800, threshold=max(50, min_len // 2), minLineLength=min_len, maxLineGap=4)
    if lines is None:
        return None, 0
    angles, weights = [], []
    for x0, y0, x1, y1 in np.asarray(lines).reshape(-1, 4):
        a = math.degrees(math.atan2(y1 - y0, x1 - x0))
        a = (a + 45) % 90 - 45  # fold horizontal and vertical lines onto one axis
        if abs(a) <= MAX_SKEW + 5:
            angles.append(a)
            weights.append(math.hypot(x1 - x0, y1 - y0))
    if not angles:
        return None, 0
    a, wts = np.array(angles), np.array(weights)
    order = np.argsort(a)
    cum = np.cumsum(wts[order])
    median = float(a[order][np.searchsorted(cum, cum[-1] / 2)])
    agree = int(np.sum(np.abs(a - median) < 0.5))
    return median, agree


def _deskew_pdf(page: fitz.Page, dpi: float, skew: float) -> bytes:
    zoom = dpi / 72
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
    h, w = img.shape[:2]
    # rotate back by the skew, growing the canvas so no corner is cut off
    m = cv2.getRotationMatrix2D((w / 2, h / 2), skew, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    out = cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=(255,) * pix.n)
    ok, png = cv2.imencode(".png", out if pix.n == 1 else cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("PNG encode failed")
    doc = fitz.open()
    new = doc.new_page(width=nw / zoom, height=nh / zoom)
    new.insert_image(new.rect, stream=png.tobytes())
    return doc.tobytes(garbage=3, deflate=True)


def straighten(pdf: bytes, profile: DocProfile) -> Straightened:
    """Blocking (run in a thread). Returns the original bytes unchanged unless a fix was clearly needed."""
    doc = fitz.open(stream=pdf, filetype="pdf")
    try:
        page = doc[profile.page_no]
        res = Straightened(pdf, False)
        if page.rotation:
            res.rotation_removed = page.rotation
            page.remove_rotation()
            res.changed = True
            res.note = f"removed /Rotate {res.rotation_removed}"
        if profile.raster_only:
            gray, _ = _gray(page, DETECT_LONG_EDGE)
            skew, agree = measure_skew(gray)
            res.skew_deg = None if skew is None else round(skew, 2)
            if skew is not None and MIN_SKEW <= abs(skew) <= MAX_SKEW and agree >= MIN_LINES:
                dpi = min(max(profile.raster_dpi or 200, 150), 300)
                res.pdf = _deskew_pdf(page, dpi, skew)
                res.changed = True
                res.note = (res.note + "; " if res.note else "") + f"deskewed {skew:+.2f} deg ({agree} lines agree)"
                return res
        if res.changed:
            res.pdf = doc.tobytes(garbage=3, deflate=True)
        return res
    finally:
        doc.close()
