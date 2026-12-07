"""Track 2: read the legend without PDF metadata.

1. Render the page (hidden layers stay hidden) and OCR it (RapidOCR, runs locally, no model cost).
2. Find the legend: a column of name-like words, left-aligned, evenly spaced, each with a drawn symbol in the
   cell to its left. Works with or without a "LEGEND"/"SYMBOLS" title, and for several legends.
3. Verify with PyMuPDF what OCR found:
   - every name has ink (a symbol) in its cell, and no symbol row is left without a name;
   - if the PDF has a text layer, the OCR name must agree with the PDF text there (the PDF text wins);
   - vector drawings in the symbol cell (reported, helps to tell vector from picture-only drawings);
   - letters inside the symbol cell (e.g. "WP") are kept as part of the symbol's description.
   Anything doubtful sets `ok = False`, so the caller can fall back to a vision model.

Blocking (CPU) code: call `read_legend_ocr` with `asyncio.to_thread`.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field

import numpy as np
import pymupdf as fitz

ZOOM = 2.5  # render scale: 1 pt -> 2.5 px
MIN_CONF = 0.80
NAME_RE = re.compile(r"^[A-Za-z][A-Za-z\-]*(?: [A-Za-z][A-Za-z\-]*){0,2}$")
TITLE_RE = re.compile(r"^(legend|symbols?|key|symbol legend|legend of symbols)$", re.IGNORECASE)
MARK_RE = re.compile(r"^[A-Z0-9+\-/]{1,4}$")  # letters that are part of a symbol, e.g. WP, EX, 2
NOTE_RE = re.compile(
    r"scope|demoli|struck|dashed|beside|boundary|stands for|not part|hidden|existing|new", re.IGNORECASE
)

_ocr = None
_ocr_lock = threading.Lock()


def _engine():
    global _ocr
    with _ocr_lock:
        if _ocr is None:
            from rapidocr_onnxruntime import RapidOCR

            _ocr = RapidOCR()
        return _ocr


@dataclass
class Word:
    text: str
    conf: float
    x0: float  # pixels
    y0: float
    x1: float
    y1: float

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def h(self) -> float:
        return self.y1 - self.y0


@dataclass
class Entry:
    name: str
    conf: float
    text_rect: fitz.Rect  # PDF points
    cell_rect: fitz.Rect  # the symbol cell
    symbol_rect: fitz.Rect | None  # ink bounding box inside the cell
    marks: list[str] = field(default_factory=list)  # letters drawn in the symbol cell, e.g. ["WP"]
    vector_paths: int = 0
    issues: list[str] = field(default_factory=list)

    @property
    def looks_like(self) -> str:
        return f"the legend symbol for '{self.name}'" + (
            f", marked with the letters {', '.join(self.marks)}" if self.marks else ""
        )


@dataclass
class OcrLegend:
    entries: list[Entry]
    boxes: list[fitz.Rect]  # legend areas (white these out before counting)
    notes: str
    page: fitz.Rect
    issues: list[str]
    has_text_layer: bool
    has_vectors: bool

    @property
    def ok(self) -> bool:
        return bool(self.entries) and not self.issues and not any(e.issues for e in self.entries)

    def summary(self) -> str:
        bad = [f"{e.name}: {'; '.join(e.issues)}" for e in self.entries if e.issues]
        return f"{len(self.entries)} entries, ok={self.ok}" + (f" | issues: {self.issues + bad}" if not self.ok else "")


# ---------- helpers ----------


def _render(page: fitz.Page) -> np.ndarray:
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3].copy()


def _ink_mask(img: np.ndarray) -> np.ndarray:
    """Anything clearly darker or more saturated than paper counts as ink (coloured symbols too)."""
    f = img.astype(np.int16)
    gray = f.mean(axis=2)
    sat = f.max(axis=2) - f.min(axis=2)
    return (gray < 200) | (sat > 45)


def _to_pt(x0, y0, x1, y1) -> fitz.Rect:
    return fitz.Rect(x0 / ZOOM, y0 / ZOOM, x1 / ZOOM, y1 / ZOOM)


def _ocr_words(img: np.ndarray) -> list[Word]:
    result, _ = _engine()(img)
    words = []
    for box, text, conf in result or []:
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        words.append(Word(str(text).strip(), float(conf), min(xs), min(ys), max(xs), max(ys)))
    return words


def _runs(cands: list[Word], width: int) -> list[list[Word]]:
    """Group name-like words into left-aligned, evenly spaced columns."""
    tol = 0.006 * width
    groups: list[list[Word]] = []
    for w in sorted(cands, key=lambda w: w.x0):
        for g in groups:
            if abs(np.median([v.x0 for v in g]) - w.x0) <= tol:
                g.append(w)
                break
        else:
            groups.append([w])
    runs = []
    for g in groups:
        g.sort(key=lambda w: w.cy)
        h = float(np.median([w.h for w in g]))
        cur = [g[0]]
        for w in g[1:]:
            if w.cy - cur[-1].cy <= 5.0 * h:
                cur.append(w)
            else:
                runs.append(cur)
                cur = [w]
        runs.append(cur)
    return [r for r in runs if len(r) >= 2]


def _separators(ink: np.ndarray, y0: int, y1: int, x_lo: int, x_hi: int) -> list[int]:
    """x positions of vertical table lines in a band (columns that are ink over most of the band)."""
    x_lo, x_hi = max(0, x_lo), min(ink.shape[1], x_hi)
    if x_hi <= x_lo or y1 <= y0:
        return []
    band = ink[y0:y1, x_lo:x_hi]
    wobble = band.copy()  # broken / slightly crooked lines: allow +-2 px sideways
    for s in (1, 2):
        wobble[:, s:] |= band[:, :-s]
        wobble[:, :-s] |= band[:, s:]
    frac = wobble.mean(axis=0)
    xs = np.nonzero(frac > 0.6)[0] + x_lo
    out: list[int] = []
    for x in xs:  # merge neighbouring columns of one thick line
        if out and x - out[-1] <= 3:
            out[-1] = int(x)
        else:
            out.append(int(x))
    return out


def _ink_box(ink: np.ndarray, x0: int, y0: int, x1: int, y1: int, min_px: int):
    """Ink bounding box in a cell, ignoring table lines (rows/columns that are almost all ink)."""
    sub = ink[y0:y1, x0:x1].copy()
    if sub.size == 0:
        return None
    sub[sub.mean(axis=1) > 0.6, :] = False
    sub[:, sub.mean(axis=0) > 0.6] = False
    ys, xs = np.nonzero(sub)
    if len(xs) < min_px:
        return None
    return x0 + xs.min(), y0 + ys.min(), x0 + xs.max() + 1, y0 + ys.max() + 1


# ---------- main ----------


def _read_run(run, ink, words, page, text_layer) -> tuple[list[Entry], fitz.Rect, list[str]] | None:
    hs = [w.h for w in run]
    h = float(np.median(hs))
    gaps = np.diff([w.cy for w in run])
    row = float(np.median(gaps))
    if row < 1.4 * h or (gaps.max() > 1.6 * row) or (gaps.min() < 0.6 * row):  # not an evenly spaced list
        return None
    x_text = min(w.x0 for w in run)
    top, bottom = int(run[0].cy - row / 2), int(run[-1].cy + row / 2)
    seps = [x for x in _separators(ink, top, bottom, int(x_text - 5 * row), int(x_text - 2)) if x < x_text - 2]
    if seps and x_text - seps[-1] < 0.5 * row:  # a column line between symbol and name
        right = seps[-1] - 3
        far = [x for x in seps[:-1] if right - x > 0.6 * row]
        left = far[-1] + 3 if far else int(right - 2.4 * row)
    elif seps:  # no column line: the nearest line is the table's left border
        left, right = seps[-1] + 3, int(x_text - 0.15 * row)
    else:
        right, left = int(x_text - 0.15 * row), int(x_text - 2.4 * row)
    if right - left < 0.6 * h:
        return None

    entries, issues = [], []
    min_px = max(6, int(0.15 * h * h))
    for w in run:
        cy0, cy1 = int(w.cy - 0.45 * row), int(w.cy + 0.45 * row)
        box = _ink_box(ink, left, cy0, right, cy1, min_px)
        cell = _to_pt(left, cy0, right, cy1)
        e = Entry(
            name=w.text,
            conf=w.conf,
            text_rect=_to_pt(w.x0, w.y0, w.x1, w.y1),
            cell_rect=cell,
            symbol_rect=_to_pt(*box) if box else None,
        )
        if box is None:
            e.issues.append("no symbol drawn next to this name")
        if w.conf < MIN_CONF:
            e.issues.append(f"low OCR confidence {w.conf:.2f}")
        # letters inside the symbol cell belong to the symbol (e.g. "WP" above a socket)
        in_cell = [
            v.text
            for v in words
            if v is not w and v.conf >= 0.85 and left <= (v.x0 + v.x1) / 2 <= right and cy0 <= v.cy <= cy1
        ]
        if any(not MARK_RE.match(t) for t in in_cell):  # words instead of a symbol: a text table (title block)
            return None
        e.marks = in_cell
        # PyMuPDF: the text layer (if any) must say the same; it wins over OCR
        if text_layer:
            pdf_txt = " ".join(t[4] for t in page.get_text("words", clip=e.text_rect + (-2, -2, 2, 2))).strip()
            if pdf_txt and pdf_txt.lower() != w.text.lower():
                if NAME_RE.match(pdf_txt):
                    e.name = pdf_txt
                else:
                    e.issues.append(f"OCR '{w.text}' vs PDF text '{pdf_txt}'")
        entries.append(e)

    # A symbol row whose name OCR could not read as a name, just above/below the list = a missed entry.
    for cy in (run[0].cy - row, run[-1].cy + row):
        if not _ink_box(ink, left, int(cy - 0.35 * row), right, int(cy + 0.35 * row), min_px * 3):
            continue
        for v in words:
            if v not in run and abs(v.cy - cy) < 0.3 * row and abs(v.x0 - x_text) < row and not TITLE_RE.match(v.text):
                issues.append(f"symbol row with unreadable name '{v.text}' near y={cy / ZOOM:.0f}pt")

    x1 = max(w.x1 for w in run)
    box = _to_pt(left - 4, top, x1 + 4, bottom)
    for v in words:  # include the title ("LEGEND", "SYMBOLS") right above the list
        if (
            TITLE_RE.match(v.text)
            and box.x0 - 20 <= v.x0 / ZOOM <= box.x1
            and 0 <= box.y0 - v.y1 / ZOOM <= 2.5 * row / ZOOM
        ):
            box |= _to_pt(v.x0, v.y0, v.x1, v.y1)
    return entries, box, issues


def read_legend_ocr(pdf: bytes, page_no: int = 0) -> OcrLegend:
    doc = fitz.open(stream=pdf, filetype="pdf")
    page = doc[page_no]
    img = _render(page)
    ink = _ink_mask(img)
    words = _ocr_words(img)
    text_layer = bool(page.get_text("text").strip())
    drawings = page.get_drawings()

    cands = [w for w in words if NAME_RE.match(w.text) and 2 <= len(w.text) <= 32 and w.h < 0.03 * img.shape[0]]
    found = [r for r in (_read_run(run, ink, words, page, text_layer) for run in _runs(cands, img.shape[1])) if r]
    # A real legend: most names have a symbol next to them.
    found = [f for f in found if sum(e.symbol_rect is not None for e in f[0]) >= max(2, 0.7 * len(f[0]))]

    entries, boxes, issues = [], [], []
    seen = set()
    for ents, box, iss in found:
        boxes.append(box)
        issues += iss
        for e in ents:
            if e.name.lower() in seen:
                continue
            seen.add(e.name.lower())
            e.vector_paths = sum(1 for d in drawings if d["rect"].intersects(e.cell_rect))
            entries.append(e)
    if not entries:
        issues.append("no legend found")

    in_legend = lambda w: any(b.contains(_to_pt(w.x0, w.y0, w.x1, w.y1).tl) for b in boxes)
    notes = " ".join(
        w.text
        for w in sorted(words, key=lambda w: (w.y0, w.x0))
        if not in_legend(w) and (NOTE_RE.search(w.text) or len(w.text) >= 25)
    )
    result = OcrLegend(entries, boxes, notes[:1500], page.rect, issues, text_layer, bool(drawings))
    doc.close()
    return result


if __name__ == "__main__":  # uv run python -m client.pipeline.legend_ocr ../dataset/plan-2.pdf
    import sys
    import time

    for path in sys.argv[1:]:
        t = time.perf_counter()
        with open(path, "rb") as fh:
            lg = read_legend_ocr(fh.read())
        print(
            f"{path}: {lg.summary()} ({time.perf_counter() - t:.1f}s, text layer={lg.has_text_layer}, vectors={lg.has_vectors})"
        )
        for e in lg.entries:
            sr = e.symbol_rect
            print(
                f"   {e.name:<18} conf={e.conf:.2f} symbol={f'{sr.x0:.0f},{sr.y0:.0f} {sr.width:.0f}x{sr.height:.0f}' if sr else None}"
                f" paths={e.vector_paths} marks={e.marks} {e.issues or ''}"
            )
        print("   boxes:", [tuple(round(v) for v in b) for b in lg.boxes])
        print("   notes:", lg.notes[:300])
