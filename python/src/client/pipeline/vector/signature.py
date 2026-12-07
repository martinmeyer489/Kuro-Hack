"""Shape signatures: render a symbol to a small normalized image and compare up to rotation and mirroring."""

from __future__ import annotations

import cv2
import numpy as np

from client.pipeline.vector.geometry import Box, Shape, union

SIZE = 40
PAD = 4


def render_shapes(shapes: list[Shape], box: Box | None = None) -> np.ndarray:
    """Draws shapes into a SIZE x SIZE float image, scaled to fit and centred on their box."""
    box = box or union([s.box for s in shapes])
    x0, y0, x1, y1 = box
    span = max(x1 - x0, y1 - y0, 1e-3)
    scale = (SIZE - 2 * PAD) / span
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    img = np.zeros((SIZE, SIZE), np.uint8)
    for s in shapes:
        for line in s.polylines:
            pts = ((line - (cx, cy)) * scale + SIZE / 2).round().astype(np.int32)
            if s.filled and len(pts) > 2:
                cv2.fillPoly(img, [pts], 255)
            cv2.polylines(img, [pts], False, 255, 2)
    return _normalize(img)


def from_mask(mask: np.ndarray) -> np.ndarray:
    """Signature of a binary raster crop (ink = nonzero), scaled to fit like render_shapes."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((SIZE, SIZE), np.float32)
    crop = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].astype(np.uint8) * 255
    h, w = crop.shape
    scale = (SIZE - 2 * PAD) / max(h, w)
    crop = cv2.resize(crop, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    img = np.zeros((SIZE, SIZE), np.uint8)
    h, w = crop.shape
    oy, ox = (SIZE - h) // 2, (SIZE - w) // 2
    img[oy : oy + h, ox : ox + w] = crop
    img = cv2.dilate(img, np.ones((2, 2), np.uint8))
    return _normalize(img)


def _normalize(img: np.ndarray) -> np.ndarray:
    f = cv2.GaussianBlur(img.astype(np.float32) / 255.0, (0, 0), 1.6)
    f -= f.mean()
    norm = np.linalg.norm(f)
    return f / norm if norm > 0 else f


def variants(sig: np.ndarray) -> list[np.ndarray]:
    """The 8 rotations/mirrors of a signature, plus 45-degree turns for symbols drawn at an angle."""
    out = []
    for flipped in (sig, sig[:, ::-1]):
        for k in range(4):
            out.append(np.rot90(flipped, k))
    centre = (SIZE / 2 - 0.5, SIZE / 2 - 0.5)
    for angle in (45, 135):
        m = cv2.getRotationMatrix2D(centre, angle, 1.0)
        for flipped in (sig, sig[:, ::-1]):
            out.append(cv2.warpAffine(np.ascontiguousarray(flipped), m, (SIZE, SIZE)))
    return [np.ascontiguousarray(v) for v in out]


def similarity(sig: np.ndarray, template_variants: list[np.ndarray]) -> float:
    """Best cosine similarity of `sig` against any orientation of a template, allowing a 1px shift."""
    best = -1.0
    for t in template_variants:
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                shifted = np.roll(np.roll(t, dy, 0), dx, 1)
                best = max(best, float((sig * shifted).sum()))
    return best
