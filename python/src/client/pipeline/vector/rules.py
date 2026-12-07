"""Counting rules: multipliers, letter tags, scope boundaries, demolished items and non-symbol layers."""

from __future__ import annotations

import re

import cv2
import numpy as np

from client.pipeline.vector.geometry import Box, Cluster, Shape, box_gap
from client.pipeline.vector.legend import Word

MULTIPLIER = re.compile(r"^(?:(\d{1,3})\s*[xX×]|[xX×]\s*(\d{1,3}))$")
# Layers that hold drawing furniture rather than countable symbols (AIA/NCS-style names).
NON_SYMBOL_LAYER = re.compile(
    r"FURN|ANNO|DIMS|GRID|SITE|SHEET|WALL|FLOR|COLS|DEMO|SECT|PATT|TTLB|TITLE|NOTE|TEXT|HATCH|EQPM"
)
DEMO_LAYER = re.compile(r"DEMO", re.IGNORECASE)
ARCHITECTURAL = re.compile(r"door|window|bed|glaz", re.IGNORECASE)


def multiplier(text: str) -> int | None:
    m = MULTIPLIER.match(text.strip())
    if not m:
        return None
    n = int(m.group(1) or m.group(2))
    return n if 1 <= n <= 200 else None


def is_symbol_layer(layer: str | None) -> bool:
    if layer is None:
        return True
    if DEMO_LAYER.search(layer):
        return False
    return not NON_SYMBOL_LAYER.search(layer.upper()) and not layer.upper().startswith(("G-", "L-"))


def assign_tags(
    clusters: list[Cluster], words: list[Word], tags: set[str], reach: float, by_colour: bool = False
) -> dict[int, list[str]]:
    """Gives each tag word (a multiplier like '3x' or legend letters like 'WP') to its nearest counted symbol.

    On colour-coded drawings a coloured tag belongs to a symbol of its own colour when one is in reach."""
    out: dict[int, list[str]] = {}
    if not clusters:
        return out
    for w in words:
        text = w.text.strip()
        if multiplier(text) is None and text not in tags:
            continue
        options = range(len(clusters))
        if by_colour and w.colour and _chromatic(w.colour):
            same = [i for i in options if clusters[i].colour == w.colour and box_gap(clusters[i].box, w.box) <= reach]
            options = same or options
        best = min(options, key=lambda i: _tag_cost(clusters[i].box, w.box))
        if box_gap(clusters[best].box, w.box) <= reach:
            out.setdefault(best, []).append(text)
    return out


def _chromatic(colour: tuple[float, ...]) -> bool:
    return max(colour) - min(colour) > 0.2


def _tag_cost(symbol: Box, tag: Box) -> float:
    """Tags sit beside their symbol, centred on it: distance plus misalignment of the centres."""
    dx = abs((symbol[0] + symbol[2]) / 2 - (tag[0] + tag[2]) / 2)
    dy = abs((symbol[1] + symbol[3]) / 2 - (tag[1] + tag[3]) / 2)
    return box_gap(symbol, tag) + 2 * min(dx, dy)


def scope_polygon(words: list[Word], shapes: list[Shape]) -> np.ndarray | None:
    """The heavy dashed outline labelled SCOPE, if the drawing has one."""
    labels = [w for w in words if w.text.strip(":").upper() == "SCOPE" and w.text.strip(":").isupper()]
    labels = [w for w in labels if not _preceded_by_not(w, words)]
    if not labels:
        return None
    outlines = [s for s in shapes if s.dashed and s.width >= 1.0 and _span(s.box) >= 100]
    if not outlines:
        return None
    label = labels[0]
    best = min(outlines, key=lambda s: box_gap(s.box, label.box))
    if box_gap(best.box, label.box) > 60:
        return None
    pts = np.concatenate(best.polylines) if best.polylines else None
    if pts is None or len(pts) < 3:
        x0, y0, x1, y1 = best.box
        pts = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], np.float32)
    return cv2.convexHull(pts.astype(np.float32)) if len(best.polylines) > 1 else pts.astype(np.float32)


def _preceded_by_not(word: Word, words: list[Word]) -> bool:
    for w in words:
        if (
            w.text.upper() in ("NOT", "IN", "OUT")
            and abs(w.box[1] - word.box[1]) < 3
            and 0 <= word.box[0] - w.box[2] < 40
        ):
            return True
    return False


def _span(box: Box) -> float:
    return max(box[2] - box[0], box[3] - box[1])


def inside(polygon: np.ndarray | None, x: float, y: float) -> bool:
    if polygon is None:
        return True
    return cv2.pointPolygonTest(polygon.reshape(-1, 1, 2), (float(x), float(y)), False) >= 0
