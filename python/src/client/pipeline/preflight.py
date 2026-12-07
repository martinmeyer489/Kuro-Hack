"""Preflight: inspect the PDF before any model runs. Cheap (< 1 s), never calls a model.

`fatal` problems stop the pipeline (no spend on a file that cannot work). `warnings` and the profile fields
feed the router (e.g. picture-only drawing -> no metadata track, OCR + stronger model).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pymupdf as fitz

MAX_PDF_BYTES = 80 * 1024 * 1024
MAX_PAGES_SCANNED = 6  # only the first pages are inspected for a legend / plan
MIN_PAGE_PT, MAX_PAGE_PT = 72, 14_400  # 1 inch .. 200 inch (PDF user-space limit)


@dataclass
class DocProfile:
    ok: bool = True
    fatal: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    size_bytes: int = 0
    pages: int = 0
    page_no: int = 0  # page the pipeline works on
    page_rect: tuple[float, float, float, float] = (0, 0, 0, 0)  # points, after rotation
    rotation: int = 0
    encrypted: bool = False
    text_chars: int = 0
    vector_paths: int = 0
    images: int = 0
    raster_only: bool = False  # page is (mostly) one picture: no text, no vectors
    raster_dpi: float | None = None  # resolution of the biggest embedded picture
    outlined_text: bool = False  # many vectors but no text: labels drawn as outlines -> OCR needed
    hidden_layers: list[str] = field(default_factory=list)
    ink_fraction: float = 0.0
    has_metadata: bool = False  # usable text/vector content for the metadata track

    def fail(self, msg: str) -> None:
        self.ok = False
        self.fatal.append(msg)

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


def preflight(pdf: bytes) -> DocProfile:
    p = DocProfile(size_bytes=len(pdf))
    if not pdf:
        p.fail("empty file")
        return p
    if len(pdf) > MAX_PDF_BYTES:
        p.fail(f"file too large ({len(pdf) / 1e6:.0f} MB > {MAX_PDF_BYTES / 1e6:.0f} MB)")
        return p
    if b"%PDF" not in pdf[:1024]:
        p.fail("not a PDF (no %PDF header)")
        return p
    try:
        doc = fitz.open(stream=pdf, filetype="pdf")
    except Exception as e:  # noqa: BLE001
        p.fail(f"cannot open PDF: {e}")
        return p
    try:
        if doc.needs_pass:
            p.encrypted = True
            if not doc.authenticate(""):
                p.fail("password protected")
                return p
            p.warnings.append("encrypted (opened with empty password)")
        if doc.is_repaired:
            p.warnings.append("PDF was damaged and repaired on open: check results")
        p.pages = len(doc)
        if p.pages == 0:
            p.fail("no pages")
            return p
        if p.pages > 1:
            p.warnings.append(f"{p.pages} pages: working on the one with the legend / most content")

        # choose the page: most drawn content among the first pages
        best, best_score = 0, -1.0
        for i in range(min(p.pages, MAX_PAGES_SCANNED)):
            pg = doc[i]
            score = len(pg.get_text("text")) + 5 * len(pg.get_drawings()) + 2000 * len(pg.get_images())
            if score > best_score:
                best, best_score = i, score
        p.page_no = best
        page = doc[best]
        r = page.rect
        p.page_rect = (r.x0, r.y0, r.x1, r.y1)
        p.rotation = page.rotation
        if not (MIN_PAGE_PT <= r.width <= MAX_PAGE_PT and MIN_PAGE_PT <= r.height <= MAX_PAGE_PT):
            p.fail(f"implausible page size {r.width:.0f}x{r.height:.0f} pt")
            return p

        text = page.get_text("text")
        p.text_chars = len(text.strip())
        p.vector_paths = len(page.get_drawings())
        infos = page.get_image_info()
        p.images = len(infos)
        page_area = r.width * r.height
        big = [i for i in infos if fitz.Rect(i["bbox"]).get_area() > 0.5 * page_area]
        if big:
            im = max(big, key=lambda i: fitz.Rect(i["bbox"]).get_area())
            bw = fitz.Rect(im["bbox"]).width / 72  # inches on the page
            p.raster_dpi = round(im["width"] / bw, 0) if bw else None
        p.raster_only = bool(big) and p.text_chars < 20 and p.vector_paths < 50
        p.outlined_text = p.text_chars < 20 and p.vector_paths > 500
        p.has_metadata = p.text_chars >= 20 and p.vector_paths >= 50

        ocgs = doc.get_ocgs() or {}
        p.hidden_layers = sorted(v["name"] for v in ocgs.values() if not v.get("on", True))
        if p.hidden_layers:
            p.warnings.append(f"hidden layers (not counted): {p.hidden_layers}")
        if p.raster_only:
            p.warnings.append(f"picture-only page ({p.raster_dpi or '?'} dpi): no metadata, OCR + vision only")
            if p.raster_dpi and p.raster_dpi < 120:
                p.warnings.append(f"low resolution picture ({p.raster_dpi:.0f} dpi): small symbols may be unreadable")
        if p.outlined_text:
            p.warnings.append("no text layer but many vectors: text is drawn as outlines -> OCR")
        if p.vector_paths > 150_000:
            p.warnings.append(f"very many vector paths ({p.vector_paths}): rendering is slow")

        # blank / near-blank page (rendered, so hidden layers stay hidden)
        thumb = page.get_pixmap(matrix=fitz.Matrix(0.25, 0.25), alpha=False, colorspace=fitz.csGRAY)
        a = np.frombuffer(thumb.samples, np.uint8)
        p.ink_fraction = round(float((a < 200).mean()), 4)
        if p.ink_fraction < 0.002:
            p.fail("page is blank")
        return p
    finally:
        doc.close()
