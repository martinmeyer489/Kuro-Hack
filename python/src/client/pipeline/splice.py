"""Splice the page into tiles a given model can actually read.

When does chunking make sense? When the smallest symbol, after the provider's own downscaling, would be
smaller than `min_symbol_px` (default 28 px). So the number of tiles follows from three numbers:
  plan size (pt) x zoom needed so a symbol is >= min_symbol_px  vs.  what the model keeps of an image.
Tiles cost time and tokens and add boundary errors (symbols cut in half, counted twice), so we use the fewest
tiles that keep symbols readable, with an overlap of ~1.5 symbols and an "own area" box so each symbol is
counted in exactly one tile.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pymupdf as fitz

from client.pipeline.models import ModelSpec, effective_size

DEFAULT_MIN_SYMBOL_PX = 28
DEFAULT_SYMBOL_PT = 12.0  # used when the legend gives no symbol size


@dataclass
class Tile:
    core: fitz.Rect  # the tile's own area: count symbols whose centre is in here
    outer: fitz.Rect  # what is rendered (core + overlap)


@dataclass
class TilePlan:
    cols: int
    rows: int
    zoom: float  # render scale (px per pt)
    tiles: list[Tile]
    symbol_px: float  # expected symbol size the model sees
    readable: bool  # False: even the max grid leaves symbols below min_symbol_px
    reason: str


def plan_tiles(
    region: fitz.Rect,
    model: ModelSpec,
    symbol_pt: float | None,
    *,
    min_symbol_px: int = DEFAULT_MIN_SYMBOL_PX,
    max_tiles: int = 16,
    forced: tuple[int, int] | None = None,
) -> TilePlan:
    sym = symbol_pt or DEFAULT_SYMBOL_PT
    long_edge = model.max_long_edge
    short_edge = model.max_short_edge
    overlap = 1.5 * sym  # pt

    def layout(c: int, r: int):
        tw, th = region.width / c + 2 * overlap, region.height / r + 2 * overlap
        z = long_edge / max(tw, th)
        if short_edge:
            z = min(z, short_edge / min(tw, th))
        w, h = int(tw * z), int(th * z)
        ew, _ = effective_size(model, w, h)  # what survives the provider's own downscaling
        return z, sym * z * ew / max(w, 1)

    if forced:
        c, r = forced
        z, spx = layout(c, r)
        reason = f"forced {c}x{r}"
    else:
        best = None
        for n in range(1, max_tiles + 1):
            for c in range(1, n + 1):
                if n % c:
                    continue
                r = n // c
                z, spx = layout(c, r)
                if spx >= min_symbol_px:
                    cand = (n, abs(math.log((region.width / c) / (region.height / r))), c, r, z, spx)
                    best = min(best, cand) if best else cand
            if best:
                break
        if best:
            _, _, c, r, z, spx = best
            reason = f"{c}x{r}: symbols ~{spx:.0f}px (need {min_symbol_px})"
        else:  # cannot reach readability within max_tiles: take the densest grid allowed
            c = r = int(math.sqrt(max_tiles))
            z, spx = layout(c, r)
            reason = f"max grid {c}x{r} only gives ~{spx:.0f}px symbols (< {min_symbol_px}): needs a model with larger images"
    tiles = []
    w, h = region.width / c, region.height / r
    for j in range(r):
        for i in range(c):
            core = fitz.Rect(region.x0 + i * w, region.y0 + j * h, region.x0 + (i + 1) * w, region.y0 + (j + 1) * h)
            outer = fitz.Rect(core.x0 - overlap, core.y0 - overlap, core.x1 + overlap, core.y1 + overlap) & region
            tiles.append(Tile(core, outer))
    return TilePlan(c, r, z, tiles, spx, spx >= min_symbol_px, reason)


def render(
    pdf: bytes,
    page_no: int,
    clip: fitz.Rect | None,
    zoom: float,
    *,
    whiteouts=(),
    red_box: fitz.Rect | None = None,
) -> bytes:
    """Render (blocking: run in a thread). Hidden layers stay hidden; legend etc. blanked; own-area box in red."""
    doc = fitz.open(stream=pdf, filetype="pdf")
    try:
        page = doc[page_no]
        for rect in whiteouts:
            page.draw_rect(rect, color=None, fill=(1, 1, 1), overlay=True)
        if red_box is not None:
            page.draw_rect(red_box, color=(1, 0, 0), width=max(0.8, 2.0 / zoom), overlay=True)
        return page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip or page.rect, alpha=False).tobytes("png")
    finally:
        doc.close()


def render_fit(pdf: bytes, page_no: int, clip: fitz.Rect, max_px: int, **kw) -> bytes:
    return render(pdf, page_no, clip, max_px / max(clip.width, clip.height), **kw)
