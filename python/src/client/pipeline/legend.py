"""The legend: which symbols exist on this drawing and what they are called. Everything else depends on it.

Sources, cheapest first, and how they check each other:
  1. metadata (track 1): text layer / layers / vectors of the PDF. Plugged in via `client.metadata_legend`
     (see `_metadata` for the expected function). Only tried when preflight saw usable metadata.
  2. OCR + PyMuPDF check (track 2, `legend_ocr`): works on any rendered page, also picture-only or outlined text.
  3. vision model: only when 1 and 2 are missing, fail their checks, or disagree. Gets the OCR candidates as hints.

Agreement between independent sources is what makes a legend trustworthy (`confidence`):
  metadata == OCR -> high | one source passing its own checks -> medium | vision only -> low.
"""

from __future__ import annotations

import asyncio
import re
import statistics
from dataclasses import dataclass, field

import pymupdf as fitz

from client.pipeline import models
from client.pipeline.legend_ocr import read_legend_ocr
from client.pipeline.preflight import DocProfile
from client.pipeline.splice import render_fit


@dataclass
class Symbol:
    name: str
    looks_like: str = ""
    rect: fitz.Rect | None = None  # the legend's drawing of the symbol (PDF points)
    marks: list[str] = field(default_factory=list)  # letters that belong to the symbol, e.g. WP


@dataclass
class Legend:
    symbols: list[Symbol]
    boxes: list[fitz.Rect]  # legend areas: blanked out before counting
    notes: str
    source: str
    confidence: str  # high | medium | low | none
    issues: list[str] = field(default_factory=list)
    candidates: dict[str, list[str]] = field(default_factory=dict)  # names per source, for the trace

    @property
    def names(self) -> list[str]:
        return [s.name for s in self.symbols]

    @property
    def symbol_pt(self) -> float | None:
        """Typical symbol size in the legend (pt): the splicer's estimate for symbols on the plan."""
        sizes = [max(s.rect.width, s.rect.height) for s in self.symbols if s.rect is not None]
        return statistics.median(sizes) if sizes else None

    def plan_symbol_pt(self, page: fitz.Rect) -> float:
        """Conservative size of symbols ON THE PLAN: legends often draw them larger than the plan does, so cap
        the legend size at 1.2% of the sheet's long edge (~14 pt on A3). Too small an estimate only costs tiles;
        too large an estimate makes symbols unreadable."""
        cap = 0.012 * max(page.width, page.height)
        return min(self.symbol_pt or cap, cap)


def norm(name: str) -> str:
    return re.sub(r"[\s_–—-]+", "-", name.strip().lower())


def _dedupe(symbols: list[Symbol]) -> list[Symbol]:
    seen, out = set(), []
    for s in symbols:
        if s.name.strip() and norm(s.name) not in seen:
            seen.add(norm(s.name))
            out.append(s)
    return out


# ---------- sources ----------


async def _metadata(pdf: bytes, profile: DocProfile) -> Legend | None:
    """Track 1 hook. Expected: client.metadata_legend.read_legend_metadata(pdf: bytes, page_no: int) -> dict | None
    {"symbols": [{"name": str, "rect": [x0, y0, x1, y1] (pt, optional), "looks_like": str (optional)}],
     "boxes": [[x0, y0, x1, y1], ...] (pt), "notes": str}
    Sync or async; returning None means "no legend found in metadata"."""
    if not profile.has_metadata:
        return None
    try:
        from client.metadata_legend import read_legend_metadata  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        fn = read_legend_metadata
        if asyncio.iscoroutinefunction(fn):
            res = await fn(pdf, profile.page_no)
        else:
            res = await asyncio.to_thread(fn, pdf, profile.page_no)
    except Exception as e:  # noqa: BLE001
        print(f"   ⚠️ metadata legend failed: {e!r}")
        return None
    if not res or not res.get("symbols"):
        return None
    syms = [
        Symbol(str(s["name"]).strip(), s.get("looks_like", ""), fitz.Rect(s["rect"]) if s.get("rect") else None)
        for s in res["symbols"]
        if s.get("name")
    ]
    return Legend(
        _dedupe(syms), [fitz.Rect(b) for b in res.get("boxes", [])], res.get("notes", ""), "metadata", "medium"
    )


async def _ocr(pdf: bytes, profile: DocProfile):
    try:
        return await asyncio.to_thread(read_legend_ocr, pdf, profile.page_no)
    except Exception as e:  # noqa: BLE001
        print(f"   ⚠️ OCR legend failed: {e!r}")
        return None


def _from_ocr(lg) -> Legend:
    syms = [Symbol(e.name, e.looks_like, e.symbol_rect, e.marks) for e in lg.entries]
    issues = lg.issues + [f"{e.name}: {i}" for e in lg.entries for i in e.issues]
    return Legend(_dedupe(syms), lg.boxes, lg.notes, "ocr", "medium" if lg.ok else "low", issues)


def _frac_rect(page: fitz.Rect, box, max_area: float = 0.5) -> fitz.Rect | None:
    try:
        x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in box)
    except Exception:  # noqa: BLE001
        return None
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    if (x1 - x0) * (y1 - y0) > max_area or x1 - x0 < 0.01 or y1 - y0 < 0.01:
        return None
    return fitz.Rect(
        page.x0 + x0 * page.width, page.y0 + y0 * page.height, page.x0 + x1 * page.width, page.y0 + y1 * page.height
    )


async def _vision(pdf: bytes, profile: DocProfile, model: str, hints: list[Legend]) -> Legend:
    page = fitz.Rect(profile.page_rect)
    m = models.get(model)
    images = [await asyncio.to_thread(render_fit, pdf, profile.page_no, page, m.max_long_edge)]
    hint_boxes = [b for h in hints for b in h.boxes]
    if hint_boxes:  # a sharp crop of where the other sources think the legend is
        box = hint_boxes[0]
        for b in hint_boxes[1:]:
            box |= b
        images.append(await asyncio.to_thread(render_fit, pdf, profile.page_no, box + (-6, -6, 6, 6), 1200))
    hint_txt = "".join(
        f"\nCandidate names from {h.source} (may be incomplete, misspelled or wrong): {h.names}"
        for h in hints
        if h.names
    )
    prompt = f"""This is a construction drawing (Bauplan). Find its legend(s): the list(s) that explain the symbols, each a drawn symbol with a name. There may be no title and more than one legend.{" The second image is a close-up of the legend area." if hint_boxes else ""}{hint_txt}

Return ONLY JSON:
{{"symbols": [{{"name": "<name exactly as written>", "looks_like": "<precise visual description, incl. letters/fill/details that distinguish it from similar symbols>"}}],
 "legend_boxes": [[x0, y0, x1, y1]],
 "notes": "<anything that changes counting: scope boundary and which area, demolished items, multipliers like 3x, hidden/future items>"}}
legend_boxes: bounding box of each legend in the FIRST image, as fractions 0..1 of width/height, origin top-left.
Every symbol listed in a legend must appear, spelled exactly as in the legend (keep hyphens). No symbols that are not in a legend."""
    data = await models.ask_json(m, images, prompt, stage="legend")
    syms = [
        Symbol(str(s.get("name", "")).strip(), str(s.get("looks_like", "")))
        for s in data.get("symbols", [])
        if isinstance(s, dict)
    ]
    boxes = [r for b in data.get("legend_boxes", []) or [] if (r := _frac_rect(page, b)) is not None]
    issues = [] if boxes else ["vision gave no usable legend box: legend symbols may be counted"]
    return Legend(_dedupe(syms), boxes, str(data.get("notes", "")), "vision", "low", issues)


# ---------- combine ----------


def _repair(ocr_raw, vis: Legend) -> list[str] | None:
    """OCR names with vision's names put in for the OCR entries that failed their checks, if that is the only
    difference (same number of entries, every unflagged OCR name confirmed by vision). Else None."""
    entries = ocr_raw.entries
    vnames = [s.name for s in vis.symbols]
    if len(vnames) != len(entries) or ocr_raw.issues:
        return None
    good = {norm(e.name) for e in entries if not e.issues}
    if not good <= {norm(n) for n in vnames}:
        return None
    extra = iter(n for n in vnames if norm(n) not in good)
    out = [e.name if not e.issues and norm(e.name) in good else next(extra, None) for e in entries]
    if None in out or next(extra, None) is not None:
        return None
    # entries are in legend order; vision lists in legend order too: flagged slots must line up
    return out if all(norm(a) == norm(b) for a, b in zip(out, vnames, strict=True)) else None


def _edit(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _spelling_fix(ocr: Legend, vis: Legend) -> list[str] | None:
    """Vision's spelling for each OCR entry, if the two lists are the same legend up to OCR misreads
    (plan-13: OCR read 'cal-point' / 'calf-point' for 'call-point'). Exact matches first, then every remaining
    OCR name must have exactly one remaining vision name within edit distance 2. Else None."""
    vnames = [s.name for s in vis.symbols]
    if len(vnames) != len(ocr.symbols):
        return None
    left = {norm(n): n for n in vnames}
    out: list[str | None] = []
    for s in ocr.symbols:
        out.append(left.pop(norm(s.name), None))
    for i, s in enumerate(ocr.symbols):
        if out[i] is None:
            near = [k for k in left if _edit(norm(s.name), k) <= 2]
            if len(near) != 1:
                return None
            out[i] = left.pop(near[0])
    return out if not left else None  # type: ignore[return-value]


def _agree(a: Legend, b: Legend) -> bool:
    return bool(a.names) and {norm(n) for n in a.names} == {norm(n) for n in b.names}


async def read_legend(pdf: bytes, profile: DocProfile, vision_model: str) -> Legend:
    meta, ocr_raw = await asyncio.gather(_metadata(pdf, profile), _ocr(pdf, profile))
    ocr = _from_ocr(ocr_raw) if ocr_raw is not None and ocr_raw.entries else None
    cands = {lg.source: lg.names for lg in (meta, ocr) if lg}
    ocr_ok = bool(ocr_raw is not None and ocr_raw.ok)

    if meta and ocr and _agree(meta, ocr):  # two independent sources agree: best case
        for s in ocr.symbols:  # OCR has the symbol rects/marks; keep metadata spelling
            m = next((x for x in meta.symbols if norm(x.name) == norm(s.name)), None)
            if m:
                s.name = m.name
                s.rect = m.rect or s.rect
        notes = " ".join(x for x in (meta.notes, ocr.notes) if x)
        return Legend(ocr.symbols, meta.boxes or ocr.boxes, notes, "metadata+ocr", "high", [], cands)
    if meta and not ocr:
        meta.candidates = cands
        return meta  # nothing to cross-check against
    if ocr_ok and not meta:
        # OCR is the only source (scans): a cheap vision read checks its spelling. Agreement or only misread letters
        # -> OCR geometry with vision's spelling, confidence high. Anything bigger -> the general path below.
        try:
            vis = await _vision(pdf, profile, vision_model, [ocr])
        except Exception as e:  # noqa: BLE001
            print(f"   ⚠️ vision legend check failed: {e!r}")
            ocr.candidates = cands
            return ocr
        cands["vision"] = vis.names
        if (fixed := _spelling_fix(ocr, vis)) is not None:
            changed = [f"{s.name} -> {n}" for s, n in zip(ocr.symbols, fixed, strict=True) if s.name != n]
            for s, n in zip(ocr.symbols, fixed, strict=True):
                v = next((x for x in vis.symbols if x.name == n), None)
                s.name = n
                if v and v.looks_like and not s.looks_like:
                    s.looks_like = v.looks_like
            issues = ocr.issues + ([f"OCR misread fixed by vision: {changed}"] if changed else [])
            notes = " ".join(x for x in (ocr.notes, vis.notes) if x)
            return Legend(ocr.symbols, ocr.boxes or vis.boxes, notes, "ocr+vision", "high", issues, cands)
        vis.issues.insert(0, "OCR and vision disagree beyond spelling: vision names, OCR boxes")
        if not vis.boxes:
            vis.boxes = ocr.boxes
        vis.candidates, vis.confidence = cands, "medium"
        return vis

    # missing, failed checks, or disagreement -> vision model decides, with the candidates as hints
    reason = (
        "sources disagree" if meta and ocr else "OCR legend failed its checks" if ocr else "no legend from metadata/OCR"
    )
    hints = [lg for lg in (meta, ocr) if lg]
    try:
        vis = await _vision(pdf, profile, vision_model, hints)
    except Exception as e:  # noqa: BLE001
        print(f"   ⚠️ vision legend failed: {e!r}")
        best = meta or ocr
        if best:
            best.issues.append(f"{reason}; vision check failed: {e!r}")
            best.confidence, best.candidates = "low", cands
            return best
        return Legend([], [], "", "none", "none", [reason, f"vision failed: {e!r}"], cands)
    cands["vision"] = vis.names
    vis.issues.insert(0, reason)
    if ocr is not None and ocr_raw is not None and (fixed := _repair(ocr_raw, vis)):
        # vision only corrected the entries OCR itself flagged: keep OCR geometry, take vision's spelling
        for s, name in zip(ocr.symbols, fixed, strict=True):
            s.name = name
        return Legend(ocr.symbols, ocr.boxes, ocr.notes + " " + vis.notes, "ocr+vision", "high", vis.issues, cands)
    agreeing = [h for h in hints if _agree(h, vis)]
    if agreeing:  # vision confirms one source: take that source's geometry, vision's descriptions
        base = agreeing[0]
        for s in base.symbols:
            v = next((x for x in vis.symbols if norm(x.name) == norm(s.name)), None)
            if v and v.looks_like:
                s.looks_like = v.looks_like + (f" (marked {', '.join(s.marks)})" if s.marks else "")
        return Legend(
            base.symbols,
            base.boxes or vis.boxes,
            base.notes + " " + vis.notes,
            f"{base.source}+vision",
            "high",
            vis.issues,
            cands,
        )
    if not vis.boxes and hints:  # vision names, but legend location from the other source
        vis.boxes = [b for h in hints for b in h.boxes]
    vis.candidates = cands
    vis.confidence = "medium" if vis.names else "none"
    return vis
