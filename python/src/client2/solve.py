"""Counts every legend symbol on a drawing: vector shapes when the PDF has them, a vision fallback otherwise."""

from __future__ import annotations

import asyncio
import os
import statistics
import time

import pymupdf

from client2 import raster_path, vector_path, vision

FRAGMENTED = 12  # median shapes per legend icon; clean plans use ~3
DEADLINE = float(os.environ.get("SOLVE_DEADLINE", "240"))  # the server gives up after 300 s
LLM_ENABLED = os.environ.get("VISION_DISABLED", "") == ""


# Drawings can arrive at the same time, so all slow blocking work runs in threads (asyncio.to_thread).
async def solve(pdf: bytes) -> dict[str, int]:
    vision.start_budget(enabled=LLM_ENABLED)
    partial: dict[str, int] = {}
    started = time.perf_counter()
    try:
        counts = await asyncio.wait_for(_solve(pdf, partial), DEADLINE)
    except TimeoutError:
        print(f"⏱️  deadline hit after {time.perf_counter() - started:.0f}s, returning partial counts")
        counts = partial
    except Exception as error:  # noqa: BLE001
        print(f"⚠️  solve failed ({type(error).__name__}: {error}), returning partial counts")
        counts = partial
    return {name: max(0, int(n)) for name, n in counts.items()}


async def _solve(pdf: bytes, partial: dict[str, int]) -> dict[str, int]:
    doc = await asyncio.to_thread(pymupdf.open, stream=pdf, filetype="pdf")
    if doc.page_count == 0:
        return {}
    vec = await asyncio.to_thread(vector_path.analyse, doc)
    if _trusted(vec):
        partial.update(vec.counts)
        print(f"🧭 vector path: {'; '.join(vec.notes)}; unresolved: {vec.unresolved or 'none'}")
        return await _finish_vector(doc, vec, partial)
    print("🧭 raster path (no trustworthy vector legend)")
    result = await raster_path.solve_raster(doc, partial)
    print(f"🧭 raster: {'; '.join(result.notes)}")
    return result.counts


def _trusted(vec: vector_path.VectorResult) -> bool:
    """A text legend whose icons all became clean shape signatures, and at least one symbol actually matched.

    Sketchy drawings draw each icon from dozens of dash fragments; their signatures don't survive the random
    rotations and breaks on the plan, so those go to the raster path.
    """
    if not vec.has_text or not vec.names:
        return False
    entries = [e for lg in vec.legends for e in lg.entries]
    if not all(e.icon for e in entries) or statistics.median(len(e.icon) for e in entries) > FRAGMENTED:
        return False
    return sum(vec.counts.values()) > 0


async def _finish_vector(
    doc: pymupdf.Document, vec: vector_path.VectorResult, partial: dict[str, int]
) -> dict[str, int]:
    """Counts what the vector path left unresolved (doors, windows, ...) with one vision call, which also cross-checks."""
    counts = dict(vec.counts)
    if not vision.available():
        return counts
    dpi = 150
    img = await asyncio.to_thread(raster_path.render, doc, dpi)
    region = None
    if vec.scope is not None:
        k = dpi / 72
        xs, ys = vec.scope[..., 0].ravel() * k, vec.scope[..., 1].ravel() * k
        region = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
    resolved = [n for n in vec.names if n not in vec.unresolved]
    # Asking only for what's missing keeps the model focused; with nothing missing the call is a pure cross-check.
    seen = await raster_path.count_by_vision(
        img, vec.unresolved, region, extra_names=() if vec.unresolved else resolved
    )
    if seen is None:
        return counts
    for name in vec.unresolved:
        counts[name] = partial[name] = seen.get(name, 0)
    disagreements = [f"{n}: {counts[n]} vs {seen[n]}" for n in resolved if n in seen and seen[n] != counts[n]]
    if disagreements:
        print(f"🔎 cross-check (vector vs vision): {'; '.join(disagreements)}")
    return counts
