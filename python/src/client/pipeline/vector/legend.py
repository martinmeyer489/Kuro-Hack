"""Finds the legend(s) on a vector page: a column of short labels, each with a small icon to its left."""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from statistics import median

import pymupdf

from client.pipeline.vector.geometry import Box, Shape, cluster_shapes, quantise, union

TITLES = {"legend", "symbols", "key", "symbol legend", "legend of symbols"}
LABEL = re.compile(r"^[A-Za-z][A-Za-z0-9 _/&().+-]{0,39}$")


@dataclass
class Word:
    box: Box
    text: str
    colour: tuple[float, ...] = ()


@dataclass
class LegendEntry:
    name: str
    label_box: Box
    icon: list[Shape] = field(default_factory=list)
    letters: list[str] = field(default_factory=list)  # text drawn as part of the icon, e.g. "WP"

    @property
    def icon_box(self) -> Box | None:
        return union([s.box for s in self.icon]) if self.icon else None


@dataclass
class Legend:
    entries: list[LegendEntry]
    box: Box


def page_words(page: pymupdf.Page) -> list[Word]:
    spans = [
        (span["bbox"], span["color"])
        for block in page.get_text("dict")["blocks"]
        for line in block.get("lines", [])
        for span in line["spans"]
    ]

    def colour(box: Box) -> tuple[float, ...]:
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        for (x0, y0, x1, y1), rgb in spans:
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                return quantise(((rgb >> 16) / 255, ((rgb >> 8) & 255) / 255, (rgb & 255) / 255))
        return ()

    return [Word(b, w[4], colour(b)) for w in page.get_text("words") if (b := (w[0], w[1], w[2], w[3]))]


def page_lines(page: pymupdf.Page) -> list[Word]:
    lines: dict[tuple[int, int], list] = {}
    for w in page.get_text("words"):
        lines.setdefault((w[5], w[6]), []).append(w)
    out = []
    for ws in lines.values():
        ws.sort(key=lambda w: w[0])
        out.append(Word(union([(w[0], w[1], w[2], w[3]) for w in ws]), " ".join(w[4] for w in ws)))
    return out


def find_legends(page: pymupdf.Page, shapes: list[Shape]) -> list[Legend]:
    lines = page_lines(page)
    words = page_words(page)
    candidates = [ln for ln in lines if LABEL.match(ln.text) and len(ln.text.split()) <= 3]
    columns: list[list[Word]] = []
    for ln in sorted(candidates, key=lambda w: w.box[0]):
        for col in columns:
            if abs(col[0].box[0] - ln.box[0]) <= 2.0:
                col.append(ln)
                break
        else:
            columns.append([ln])

    legends = []
    for col in columns:
        col.sort(key=lambda w: w.box[1])
        for run in _regular_runs(col):
            legend = _build_legend(run, shapes, words)
            if legend is not None:
                legends.append(legend)
    return legends


def _regular_runs(col: list[Word]) -> list[list[Word]]:
    """Splits a column of labels into runs with roughly even vertical spacing (a legend's rows)."""
    if len(col) < 2:
        return []
    runs, run = [], [col[0]]
    gaps = [b.box[1] - a.box[1] for a, b in itertools.pairwise(col)]
    step = median(gaps)
    for prev, ln in itertools.pairwise(col):
        gap = ln.box[1] - prev.box[1]
        if gap <= max(step * 1.6, 12) and gap > 4:
            run.append(ln)
        else:
            runs.append(run)
            run = [ln]
    runs.append(run)
    return [r for r in runs if len(r) >= 2]


def _build_legend(run: list[Word], shapes: list[Shape], words: list[Word]) -> Legend | None:
    step = median([b.box[1] - a.box[1] for a, b in itertools.pairwise(run)])
    x_label = min(w.box[0] for w in run)
    reach = max(3 * step, 40.0)
    region = (x_label - reach, run[0].box[1] - step, x_label - 1.0, run[-1].box[3] + step)
    # Cluster everything small that reaches into the band, then keep only clusters lying wholly inside it: drawing
    # content next to the legend extends past the band and drops out instead of being glued onto an icon.
    near = [s for s in shapes if _overlaps(s.box, region) and _small(s.box, step, reach)]
    near = [s for s in near if not _table_cell(s, near, step)]
    clusters = [c for c in cluster_shapes(near, tol=1.0, by_layer=False) if _inside(c.box, region)]
    centres = [(w.box[1] + w.box[3]) / 2 for w in run]

    def nearest(box: Box) -> int | None:
        cy = (box[1] + box[3]) / 2
        i = min(range(len(run)), key=lambda k: abs(centres[k] - cy))
        return i if abs(centres[i] - cy) <= step * 0.75 else None

    entries = [LegendEntry(w.text.strip(), w.box) for w in run]
    rows: dict[int, list] = {}
    for cluster in clusters:
        if (i := nearest(cluster.box)) is not None:
            rows.setdefault(i, []).append(cluster)
    # Icons stand in one column: the shape closest to each label marks it, anything off that column is not an icon.
    if rows:
        column = median((c.box[0] + c.box[2]) / 2 for cs in rows.values() for c in [max(cs, key=lambda c: c.box[2])])
        for i, cs in rows.items():
            for c in cs:
                if abs((c.box[0] + c.box[2]) / 2 - column) <= 0.9 * step:
                    entries[i].icon.extend(c.shapes)
    for w in words:
        if _inside(w.box, region) and (i := nearest(w.box)) is not None:
            entries[i].letters.append(w.text)
    need = len(entries) if len(entries) <= 3 else max(2, (2 * len(entries) + 2) // 3)
    if sum(_plausible(e, step) for e in entries) < need:
        return None
    boxes = [e.label_box for e in entries] + [b for e in entries if (b := e.icon_box) is not None]
    return Legend(entries, union(boxes))


def _plausible(entry: LegendEntry, step: float) -> bool:
    """A legend row: a compact icon (maybe tagged with a few capitals like WP) and nothing else."""
    box = entry.icon_box
    if box is None or not all(TAG.match(t) for t in entry.letters):
        return False
    w, h = box[2] - box[0], box[3] - box[1]
    if min(w, h) < 2:  # a bare rule line, e.g. title-block cell borders
        return False
    return w <= 1.5 * step + 10 and h <= 1.3 * step and len(entry.icon) <= 40


TAG = re.compile(r"^[A-Z0-9]{1,3}$")


def _overlaps(a: Box, b: Box) -> bool:
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def _inside(box: Box, band: Box) -> bool:
    _cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return band[0] <= box[0] and box[2] <= band[2] + 0.5 and band[1] <= cy <= band[3]


def _table_cell(shape: Shape, shapes: list[Shape], step: float) -> bool:
    """A row-high frame around other shapes: the cell of a legend table, not part of an icon."""
    x0, y0, x1, y1 = shape.box
    if y1 - y0 < 0.8 * step:
        return False
    return any(
        o is not shape and x0 + 1 < o.box[0] and o.box[2] < x1 - 1 and y0 + 1 < o.box[1] and o.box[3] < y1 - 1
        for o in shapes
    )


def _small(box: Box, step: float, reach: float) -> bool:
    return (box[2] - box[0]) <= reach and (box[3] - box[1]) <= step * 1.2
