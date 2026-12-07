"""The pipeline: preflight -> legend (+ rule-based vector count) -> route -> layout -> splice -> count.
One trace per drawing.

Rule step (Martin's vector path, `pipeline/vector`): runs in parallel with the legend stage on PDFs with real vectors
and text. Its counts are used only if its own trust check passes AND its legend names equal the legend stage's names;
then only the symbols it could not resolve (doors, windows, ...) go to the vision model, and if none are left no
model counts at all. SOLVE_RULE_BASED=0 switches it off.

Safety:
  - preflight stops broken/blank/locked files before any spend;
  - no legend -> no counting (we would only be guessing names): answer {} early;
  - every model input is checked against the model's limits before sending (models.ask_json);
  - an overall deadline far below the hub's 5 minutes; on timeout or error the best partial answer
    (legend names with what was counted so far, else zeros) is returned instead of an error, since an error
    scores 0 for every symbol.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace

import pymupdf as fitz

# vector + metadata_legend are imported here, not lazily: two threads importing them at once deadlock.
from client import metadata_legend  # noqa: F401
from client.pipeline import models, router, vector
from client.pipeline.count import count
from client.pipeline.layout import read_layout
from client.pipeline.legend import Legend, norm, read_legend
from client.pipeline.preflight import preflight
from client.pipeline.splice import plan_tiles
from client.pipeline.straighten import straighten

DEADLINE = float(os.environ.get("SOLVE_TIMEOUT", "230"))
RULE_BASED = os.environ.get("SOLVE_RULE_BASED", "1") != "0"


@dataclass
class Trace:
    stages: dict = field(default_factory=dict)  # stage -> seconds
    profile: dict = field(default_factory=dict)
    straighten: dict = field(default_factory=dict)
    legend: dict = field(default_factory=dict)
    rule: dict = field(default_factory=dict)  # rule-based vector path
    features: dict = field(default_factory=dict)
    route: dict = field(default_factory=dict)
    layout: dict = field(default_factory=dict)
    tiles: dict = field(default_factory=dict)
    tile_results: list = field(default_factory=list)
    pages: list = field(default_factory=list)  # further plan pages (multi-page drawings): layout/tiles per page
    calls: list = field(default_factory=list)
    issues: list = field(default_factory=list)
    result: dict = field(default_factory=dict)
    error: str | None = None

    @property
    def cost(self) -> float | None:
        costs = [c["cost"] for c in self.calls]
        return None if any(c is None for c in costs) else round(sum(costs), 5)


current_trace: ContextVar[Trace | None] = ContextVar("current_trace", default=None)


def _rect(r) -> list[float]:
    return [round(v, 1) for v in fitz.Rect(r)]


def _plan_pages(pdf: bytes, main: int, max_pages: int = 6) -> list[int]:
    """Other pages that hold a drawing (vectors or a picture). Their symbols count too: e.g. ground floor + first
    floor in one PDF with the legend only on page 1 (dataset plan-11: the truth is the total of both pages)."""
    doc = fitz.open(stream=pdf, filetype="pdf")
    try:
        return [
            i
            for i in range(min(doc.page_count, max_pages))
            if i != main and (len(doc[i].get_drawings()) >= 50 or doc[i].get_images())
        ]
    finally:
        doc.close()


def _vector(pdf: bytes, page_no: int):
    """Blocking: rule-based vector analysis. None when it crashes (it never decides alone)."""
    try:
        return vector.analyse_pdf(pdf, page_no)
    except Exception as e:  # noqa: BLE001
        print(f"   ⚠️ vector path failed: {e!r}")
        return None


def _rule_counts(vec, legend: Legend, tr: Trace) -> tuple[dict[str, int], list[str]] | None:
    """Counts from the vector path under the legend's names, plus the legend names it left unresolved.
    None unless it is trusted and agrees with the legend stage on the names."""
    if vec is None:
        return None
    ok = vector.trusted(vec)
    vnames = {norm(n): n for n in vec.names}
    agree = set(vnames) == {norm(n) for n in legend.names}
    unresolved = {norm(n) for n in vec.unresolved}
    tr.rule = {
        "trusted": ok,
        "names_agree": agree,
        "names": vec.names,
        "counts": vec.counts,
        "unresolved": vec.unresolved,
        "notes": vec.notes,
        "used": ok and agree,
    }
    if not (ok and agree):
        return None
    counts = {n: int(vec.counts.get(vnames[norm(n)], 0)) for n in legend.names if norm(n) not in unresolved}
    return counts, [n for n in legend.names if norm(n) in unresolved]


def _page_rect(pdf: bytes, page_no: int) -> fitz.Rect:
    doc = fitz.open(stream=pdf, filetype="pdf")
    try:
        return fitz.Rect(doc[page_no].rect)
    finally:
        doc.close()


async def _count_page(pdf: bytes, prof, legend: Legend, route, legend_src) -> tuple[dict, list, dict, dict, list]:
    """layout -> splice -> count for one page. Returns (counts, tile results, layout trace, tiles trace, issues)."""
    issues: list[str] = []
    layout = await read_layout(pdf, prof, legend, route.layout_model)
    lay = {
        "page": prof.page_no,
        "region": _rect(layout.region),
        "scope": layout.scope,
        "excludes": [_rect(r) for r in layout.excludes],
        "notes": layout.notes,
        "issues": layout.issues,
    }
    issues += layout.issues
    forced = tuple(int(x) for x in route.tiles.lower().split("x")) if route.tiles else None
    plan = plan_tiles(
        layout.region,
        models.get(route.count_model),
        legend.plan_symbol_pt(fitz.Rect(prof.page_rect)),
        min_symbol_px=route.min_symbol_px,
        max_tiles=route.max_tiles,
        forced=forced,
    )
    tiles = {
        "grid": f"{plan.cols}x{plan.rows}",
        "zoom": round(plan.zoom, 3),
        "symbol_px": round(plan.symbol_px, 1),
        "readable": plan.readable,
        "reason": plan.reason,
    }
    print(f"   page {prof.page_no} tiles: {plan.reason}")
    if not plan.readable:
        issues.append(f"symbols below readable size for {route.count_model}: {plan.reason}")
    total, results = await count(
        pdf, prof.page_no, legend, layout, plan, route.count_model, route.fallback_model, legend_src
    )
    return total, list(results), lay, tiles, issues


async def _run(pdf: bytes, tr: Trace, partial: dict, overrides: dict | None) -> dict[str, int]:
    t = time.perf_counter()

    def lap(stage: str):
        nonlocal t
        now = time.perf_counter()
        tr.stages[stage] = round(now - t, 2)
        t = now

    prof = await asyncio.to_thread(preflight, pdf)
    tr.profile = prof.as_dict()
    lap("preflight")
    print(f"   preflight: ok={prof.ok} {prof.fatal or ''} {prof.warnings or ''}")
    if not prof.ok:
        tr.issues += prof.fatal
        return {}

    original = pdf
    try:  # tilted scan / rotated page -> straight page; never fatal
        st = await asyncio.to_thread(straighten, pdf, prof)
        tr.straighten = {
            "changed": st.changed,
            "skew_deg": st.skew_deg,
            "rotation_removed": st.rotation_removed,
            "note": st.note,
        }
        if st.changed:
            print(f"   straighten: {st.note}")
            pdf = st.pdf
            prof = await asyncio.to_thread(preflight, pdf)
            tr.profile = prof.as_dict()
            if not prof.ok:  # should not happen; fall back to the original file
                raise RuntimeError(f"straightened PDF failed preflight: {prof.fatal}")
    except Exception as e:  # noqa: BLE001
        tr.issues.append(f"straighten failed, using original page: {e!r}"[:300])
        pdf = original
        prof = await asyncio.to_thread(preflight, pdf)
        tr.profile = prof.as_dict()
    lap("straighten")

    vec_task = (
        asyncio.create_task(asyncio.to_thread(_vector, pdf, prof.page_no)) if RULE_BASED and prof.has_metadata else None
    )
    legend = await read_legend(pdf, prof, router.legend_model(overrides))
    vec = await vec_task if vec_task else None
    lap("legend")
    tr.legend = {
        "names": legend.names,
        "source": legend.source,
        "confidence": legend.confidence,
        "issues": legend.issues,
        "candidates": legend.candidates,
        "boxes": [_rect(b) for b in legend.boxes],
        "symbol_pt": legend.symbol_pt,
    }
    print(f"   legend: {legend.source} ({legend.confidence}) {legend.names} {legend.issues or ''}")
    if not legend.names:
        tr.issues.append("no legend: nothing to count")
        return {}
    partial["names"] = legend.names

    others = await asyncio.to_thread(_plan_pages, pdf, prof.page_no)
    if others:
        print(f"   more plan pages: {others} (counted with the same legend, summed)")
    # the rule step reads one page only, so it is not used for multi-page drawings
    rule = None if others else _rule_counts(vec, legend, tr)
    if rule is not None:
        rule_counts, unresolved = rule
        partial["counts"] = rule_counts
        print(f"   rule-based: {rule_counts}; unresolved -> vision: {unresolved or 'none'}")
        if not unresolved:
            return {n: rule_counts.get(n, 0) for n in legend.names}
        full_legend = legend
        legend = replace(legend, symbols=[s for s in legend.symbols if s.name in unresolved])

    feats = router.features(prof, legend)
    route = router.choose(feats, overrides)
    tr.features, tr.route = feats, asdict(route)
    print(f"   route: {route.bucket} via {route.source}: count={route.count_model} layout={route.layout_model}")

    main = _count_page(pdf, prof, legend, route, None)
    extra = [
        _count_page(
            pdf,
            replace(prof, page_no=i, page_rect=tuple(_page_rect(pdf, i))),
            replace(legend, boxes=[]),  # nothing to blank there; the legend image comes from the legend page
            route,
            (prof.page_no, legend.boxes),
        )
        for i in others
    ]
    pages = await asyncio.gather(main, *extra)
    (total, results, lay, tiles, issues), rest = pages[0], pages[1:]
    tr.layout, tr.tiles = lay, tiles
    tr.issues += issues
    for i, (t2, r2, lay2, tiles2, issues2) in zip(others, rest, strict=True):
        tr.pages.append({"page": i, "layout": lay2, "tiles": tiles2, "counts": t2})
        tr.issues += [f"page {i}: {x}" for x in issues2]
        results = results + [{**r, "page": i} for r in r2]
        total = {n: total.get(n, 0) + t2.get(n, 0) for n in legend.names}
    lap("count")
    if rule is not None:
        total = {n: rule_counts[n] if n in rule_counts else total.get(n, 0) for n in full_legend.names}
    tr.tile_results = results
    failed = [r["tile"] for r in results if r["counts"] is None]
    if failed:
        tr.issues.append(f"tiles failed (counts are a lower bound): {failed}")
    return total


async def run(pdf: bytes, overrides: dict | None = None) -> tuple[dict[str, int], Trace]:
    tr = Trace()
    current_trace.set(tr)
    calls = models.usage_log.get()
    if calls is None:  # a caller (eval.py) may already collect usage
        calls = []
        models.usage_log.set(calls)
    partial: dict = {}
    t0 = time.perf_counter()
    try:
        result = await asyncio.wait_for(_run(pdf, tr, partial, overrides), timeout=DEADLINE)
    except Exception as e:  # noqa: BLE001  (timeout included): never send an error, it scores 0 everywhere
        tr.error = repr(e)[:500]
        print(f"   ⚠️ pipeline fallback: {tr.error}")
        result = {**dict.fromkeys(partial.get("names", []), 0), **partial.get("counts", {})}
    tr.stages["total"] = round(time.perf_counter() - t0, 2)
    tr.calls = calls
    tr.result = result
    print(f"   done in {tr.stages['total']}s, {len(calls)} model calls, cost {tr.cost if tr.cost is not None else '?'}")
    return result, tr


def trace_json(tr: Trace) -> str:
    return json.dumps(asdict(tr), default=str)
