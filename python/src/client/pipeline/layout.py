"""Page layout: where is the plan, is there a scope boundary, what must not be counted (title block, notes,
legend, detail views). One cheap model call on the whole page; every box is sanity-checked, and a failed or
implausible layout simply means "count the whole page minus the legend"."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import pymupdf as fitz

from client.pipeline import models
from client.pipeline.legend import Legend, _frac_rect
from client.pipeline.preflight import DocProfile
from client.pipeline.splice import render_fit


@dataclass
class Layout:
    region: fitz.Rect  # area to count in (plan, or scope boundary)
    excludes: list[fitz.Rect] = field(default_factory=list)  # blanked before counting (legend, title block, ...)
    scope: bool = False
    scope_rect: fitz.Rect | None = None  # the scope boundary itself (region = this + margin)
    notes: str = ""
    issues: list[str] = field(default_factory=list)


def _union(rects):
    out = None
    for r in rects:
        out = r if out is None else out | r
    return out


async def read_layout(pdf: bytes, profile: DocProfile, legend: Legend, model: str | None) -> Layout:
    page = fitz.Rect(profile.page_rect)
    fallback = Layout(page, list(legend.boxes))
    if not model:
        return fallback
    m = models.get(model)
    try:
        img = await asyncio.to_thread(render_fit, pdf, profile.page_no, page, min(m.max_long_edge, 1568))
        prompt = f"""This is a construction drawing sheet. Legend symbols: {legend.names}.
Give the page layout as boxes in fractions 0..1 of image width/height (origin top-left): [x0, y0, x1, y1].
Return ONLY JSON:
{{"plan_boxes": [<each drawn plan/floor view where symbols are placed>],
 "scope_box": <box of a boundary explicitly marked as the scope/area to count (e.g. labelled "SCOPE"), or null>,
 "exclude_boxes": [<title block, notes, legends, detail/key views: anything that is not the plan itself>],
 "notes": "<short: what notes on the sheet say about which items count (scope, demolition, multipliers, hidden/future)>"}}
Only give a scope_box if the drawing explicitly limits the counted area. Boxes should be generous (include the plan's edges)."""
        data = await models.ask_json(m, [img], prompt, stage="layout")
    except Exception as e:  # noqa: BLE001
        fallback.issues.append(f"layout failed: {e!r}")
        return fallback

    plans = [r for b in data.get("plan_boxes") or [] if (r := _frac_rect(page, b, max_area=1.0)) is not None]
    scope = _frac_rect(page, data.get("scope_box"), max_area=1.0) if data.get("scope_box") else None
    excl = [r for b in data.get("exclude_boxes") or [] if (r := _frac_rect(page, b, max_area=0.5)) is not None]
    lay = Layout(page, list(legend.boxes), notes=str(data.get("notes", "")))

    region = _union(plans)
    if region is not None and region.get_area() < 0.1 * page.get_area():
        lay.issues.append("plan box implausibly small: ignored")
        region = None
    if scope is not None:
        if scope.get_area() < 0.03 * page.get_area():
            lay.issues.append("scope box implausibly small: ignored")
        else:
            region, lay.scope, lay.scope_rect = scope, True, scope
    margin = 0.015 * max(page.width, page.height)  # symbols sitting on the boundary
    lay.region = ((region + (-margin, -margin, margin, margin)) & page) if region is not None else page
    # never blank out something that covers most of the counting region
    lay.excludes += [r for r in excl if (r & lay.region).get_area() < 0.5 * lay.region.get_area()]
    return lay
