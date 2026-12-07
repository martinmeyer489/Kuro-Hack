"""Track 1 of the legend stage (see pipeline/legend.py `_metadata`): the legend from the PDF's text layer and vectors.

Uses the vector path's legend finder, so it costs no model call. The legend stage cross-checks it with OCR:
agreement -> confidence "high".
"""

from __future__ import annotations

import pymupdf

from client.pipeline.vector.geometry import extract_shapes, visible_layers
from client.pipeline.vector.legend import find_legends


def read_legend_metadata(pdf: bytes, page_no: int) -> dict | None:
    doc = pymupdf.open(stream=pdf, filetype="pdf")
    try:
        page = doc[page_no]
        legends = find_legends(page, extract_shapes(page, visible_layers(doc)))
    finally:
        doc.close()
    symbols, seen = [], set()
    for lg in legends:
        for e in lg.entries:
            if e.name.lower() in seen:
                continue
            seen.add(e.name.lower())
            symbols.append({"name": e.name, "rect": list(e.icon_box) if e.icon_box else None})
    if not symbols:
        return None
    return {"symbols": symbols, "boxes": [list(lg.box) for lg in legends], "notes": ""}
