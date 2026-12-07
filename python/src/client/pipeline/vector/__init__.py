"""Rule-based counting from the PDF's vector shapes (Martin's path), no model calls.

The legend is read from the text layer (a column of labels with a small icon to their left); every cluster of vector
shapes on the plan is compared with the legend icons by shape signature; layers, multipliers ("3x"), letter tags
(socket / socket-wp), dashed (demolished) items and a SCOPE boundary are handled by `rules`.

`analyse_pdf` is what the pipeline uses; `trusted` says when its counts can be used without a vision model.
Measured offline (dataset plan-1..13): trusted only on plan-1 and plan-3, and there every resolved symbol was exact;
on all other drawings the check rejected it (so they go to the vision path as before).
"""

from __future__ import annotations

import pymupdf

from client.pipeline.vector.vector_path import VectorResult, analyse


def analyse_pdf(pdf: bytes, page_no: int = 0) -> VectorResult:
    """Blocking: run in a thread."""
    doc = pymupdf.open(stream=pdf, filetype="pdf")
    try:
        return analyse(doc, page_no)
    finally:
        doc.close()


def trusted(vec: VectorResult) -> bool:
    """A text legend whose icons all became shape signatures, and at least one symbol actually matched."""
    if not vec.has_text or not vec.names:
        return False
    entries = [e for lg in vec.legends for e in lg.entries]
    return all(e.icon for e in entries) and sum(vec.counts.values()) > 0


__all__ = ["VectorResult", "analyse", "analyse_pdf", "trusted"]
