"""Count legend symbols tile by tile with a vision model, then sum.

Each tile shows the plan around its own area (red box) plus overlap; a symbol counts in the tile that holds its
centre. A tile that fails is retried once on the fallback model; a tile that still fails is reported (the
total is then a lower bound and the trace says so).
"""

from __future__ import annotations

import asyncio

import pymupdf as fitz

from client.pipeline import models
from client.pipeline.layout import Layout
from client.pipeline.legend import Legend, norm
from client.pipeline.splice import TilePlan, render, render_fit

RULES = """Counting rules:
- Count only symbols listed in the legend, under the legend's name. Symbols drawn inside a legend never count.
- Symbols may be rotated, mirrored, scaled, or drawn in another colour or line weight than in the legend.
- A symbol inside another symbol is part of it: a combined symbol counts once as itself, not also as its parts.
- Letters beside a symbol can make it another symbol (e.g. a socket with "WP" is "socket-wp" if the legend lists it).
- A multiplier like "3x" beside a symbol means that many of them.
- door = one door leaf with its swing arc (an opening without a leaf is not a door). window = one glazed gap in an outside wall.
  bed = any bed. These only count if the legend lists them.
- If a boundary is marked as the scope, count only what lies inside it (doors and windows too).
- Demolished items (dashed and struck through, explained by a note) do not count. Hidden or future items do not count.
- Furniture, trees, room stamps, dimensions, notes, level marks, section arrows, grid bubbles are NOT symbols."""


SCOPE_BAND = 0.008  # of the scope's long edge kept visible outside the boundary (~5-7 pt)


def _blank(png: bytes, ink: int = 200) -> bool:
    """True if the tile has no dark pixel at all (only white after blanking legend/title block): nothing to count.
    The red own-area box is not ink (its red channel stays at 255)."""
    pix = fitz.Pixmap(png)
    if pix.n < 3:
        return min(pix.samples) > ink
    return min(pix.samples[0 :: pix.n]) > ink  # red channel: black ink is dark in it, the red frame is not


def _clean(names: list[str], raw) -> dict[str, int]:
    raw = raw.get("counts", raw) if isinstance(raw, dict) else {}
    lower = {norm(str(k)): v for k, v in (raw or {}).items()}
    out = {}
    for n in names:
        try:
            out[n] = max(0, round(float(lower.get(norm(n), 0) or 0)))
        except (TypeError, ValueError):
            out[n] = 0
    return out


def _prompt(legend: Legend, layout: Layout, single: bool, with_legend_img: bool) -> str:
    sym_lines = "\n".join(
        f'- "{s.name}"'
        + (f": {s.looks_like}" if s.looks_like else "")
        + (f" [marked {', '.join(s.marks)}]" if s.marks else "")
        for s in legend.symbols
    )
    where = (
        "The second image is the plan."
        if with_legend_img and single
        else "This image is the plan."
        if single
        else f"The {'second ' if with_legend_img else ''}image is ONE TILE of a larger plan. Count ONLY symbols whose centre lies "
        "INSIDE the thin red rectangle; ignore symbols outside it (neighbouring tiles count those)."
    )
    ref = "The first image shows the legend (reference only, never count it). " if with_legend_img else ""
    scope = (
        " A heavy dashed SCOPE boundary limits what counts; the sheet outside it is blanked. Count a symbol ONLY if"
        " its centre lies INSIDE the dashed boundary. Symbols beyond the dashed line (e.g. doors of rooms behind a"
        " wall the boundary runs along) do not count, even if part of them is visible."
        if layout.scope
        else ""
    )
    notes = " ".join(x for x in (legend.notes, layout.notes) if x)[:1500]
    keys = ", ".join(f'"{s.name}": <int>' for s in legend.symbols)
    return f"""{ref}{where} Legends and the title block are blanked out.{scope}
Legend symbols:
{sym_lines}
Notes on this drawing: {notes or "none"}

{RULES}

Scan systematically (left to right, top to bottom). Tell similar symbols apart by their distinguishing details.
Return ONLY JSON: {{"counts": {{{keys}}}}}"""


async def count(
    pdf: bytes,
    page_no: int,
    legend: Legend,
    layout: Layout,
    plan: TilePlan,
    model: str,
    fallback: str | None,
    legend_src: tuple[int, list] | None = None,
) -> tuple[dict[str, int], list[dict]]:
    names = legend.names
    # the legend image comes from the page that holds the legend (multi-page drawings: often page 1 only)
    legend_page, legend_boxes = legend_src or (page_no, legend.boxes)
    legend_png = None
    if legend_boxes:
        box = fitz.Rect(legend_boxes[0])
        for b in legend_boxes[1:]:
            box |= b
        legend_png = await asyncio.to_thread(render_fit, pdf, legend_page, box + (-4, -4, 4, 4), 1000)
    single = len(plan.tiles) == 1
    whiteouts = list(layout.excludes)
    if layout.scope and layout.scope_rect is not None:
        # blank the sheet outside the scope, keeping a thin band so the dashed line itself stays visible
        # (the band is small on purpose: in plan-2 the old 1.5 % margin showed doors behind the boundary wall)
        page = layout.region | layout.scope_rect
        page = fitz.Rect(page.x0 - 1e4, page.y0 - 1e4, page.x1 + 1e4, page.y1 + 1e4)
        sr = layout.scope_rect
        m = SCOPE_BAND * max(sr.width, sr.height)
        x0, y0, x1, y1 = sr.x0 - m, sr.y0 - m, sr.x1 + m, sr.y1 + m
        whiteouts += [
            fitz.Rect(page.x0, page.y0, page.x1, y0),
            fitz.Rect(page.x0, y1, page.x1, page.y1),
            fitz.Rect(page.x0, y0, x0, y1),
            fitz.Rect(x1, y0, page.x1, y1),
        ]
    prompt = _prompt(legend, layout, single, legend_png is not None)

    async def one(i: int, tile) -> dict:
        png = await asyncio.to_thread(
            render,
            pdf,
            page_no,
            tile.outer,
            plan.zoom,
            whiteouts=whiteouts,
            red_box=None if single else tile.core,
        )
        if await asyncio.to_thread(_blank, png):  # saves a model call (cost + time) on empty sheet areas
            return {"tile": i, "model": None, "counts": dict.fromkeys(names, 0), "skipped": "blank tile"}
        images = ([legend_png] if legend_png else []) + [png]
        for attempt, mdl in enumerate([model, fallback] if fallback and fallback != model else [model]):
            try:
                data = await models.ask_json(mdl, images, prompt, stage=f"count[{i}]")
                return {"tile": i, "model": mdl, "counts": _clean(names, data), "retry": attempt > 0}
            except Exception as e:  # noqa: BLE001
                err = repr(e)[:300]
                print(f"   ⚠️ tile {i} on {mdl}: {err}")
        return {"tile": i, "model": None, "counts": None, "error": err}

    results = await asyncio.gather(*(one(i, t) for i, t in enumerate(plan.tiles)))
    total = dict.fromkeys(names, 0)
    for r in results:
        for n, v in (r["counts"] or {}).items():
            total[n] += v
    return total, list(results)
