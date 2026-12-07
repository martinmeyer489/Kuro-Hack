"""Vector shapes from a PDF page, reduced to polylines and grouped into symbol-sized clusters."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pymupdf

Box = tuple[float, float, float, float]


@dataclass
class Shape:
    box: Box
    polylines: list[np.ndarray]
    layer: str | None
    filled: bool
    dashed: bool
    width: float
    colour: tuple[float, ...] = ()  # stroke colour (fill if unstroked), coarsely quantised


@dataclass
class Cluster:
    shapes: list[Shape] = field(default_factory=list)

    @property
    def box(self) -> Box:
        return union([s.box for s in self.shapes])

    @property
    def layer(self) -> str | None:
        return self.shapes[0].layer if self.shapes else None

    @property
    def center(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.box
        return (x0 + x1) / 2, (y0 + y1) / 2

    @property
    def size(self) -> float:
        x0, y0, x1, y1 = self.box
        return max(x1 - x0, y1 - y0)

    @property
    def dashed(self) -> bool:
        return sum(s.dashed for s in self.shapes) * 2 > len(self.shapes)

    @property
    def colour(self) -> tuple[float, ...]:
        colours = [s.colour for s in self.shapes if s.colour]
        return max(set(colours), key=colours.count) if colours else ()


def union(boxes: list[Box]) -> Box:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def box_gap(a: Box, b: Box) -> float:
    dx = max(a[0] - b[2], b[0] - a[2], 0.0)
    dy = max(a[1] - b[3], b[1] - a[3], 0.0)
    return max(dx, dy)


def contains(outer: Box, x: float, y: float) -> bool:
    return outer[0] <= x <= outer[2] and outer[1] <= y <= outer[3]


def _bezier(p0, p1, p2, p3, n: int = 8) -> list[tuple[float, float]]:
    t = np.linspace(0, 1, n)[:, None]
    pts = (
        (1 - t) ** 3 * np.array(p0)
        + 3 * (1 - t) ** 2 * t * np.array(p1)
        + 3 * (1 - t) * t**2 * np.array(p2)
        + t**3 * np.array(p3)
    )
    return [tuple(p) for p in pts]


def _polylines(items: list) -> list[np.ndarray]:
    lines: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []

    def push(points: list[tuple[float, float]]) -> None:
        nonlocal current
        if current and abs(current[-1][0] - points[0][0]) + abs(current[-1][1] - points[0][1]) < 0.01:
            current.extend(points[1:])
        else:
            if len(current) > 1:
                lines.append(current)
            current = list(points)

    for item in items:
        kind = item[0]
        if kind == "l":
            push([(item[1].x, item[1].y), (item[2].x, item[2].y)])
        elif kind == "c":
            p0, p1, p2, p3 = ((p.x, p.y) for p in item[1:5])
            push(_bezier(p0, p1, p2, p3))
        elif kind == "re":
            r = item[1]
            push([(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1), (r.x0, r.y0)])
        elif kind == "qu":
            q = item[1]
            push([(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y), (q.ul.x, q.ul.y)])
    if len(current) > 1:
        lines.append(current)
    return [np.array(line, dtype=np.float32) for line in lines]


def visible_layers(doc: pymupdf.Document) -> dict[str, bool]:
    """Layer name -> shown when the file is opened (default configuration)."""
    return {ocg["name"]: bool(ocg["on"]) for ocg in doc.get_ocgs().values()}


def extract_shapes(page: pymupdf.Page, layers: dict[str, bool]) -> list[Shape]:
    shapes = []
    for d in page.get_drawings():
        layer = d.get("layer") or None
        if layer is not None and not layers.get(layer, True):
            continue
        r = d["rect"]
        if r.is_infinite:
            continue
        dashes = (d.get("dashes") or "").strip()
        shapes.append(
            Shape(
                box=(r.x0, r.y0, r.x1, r.y1),
                polylines=_polylines(d["items"]),
                layer=layer,
                filled=d.get("fill") is not None and d.get("fill") != (1.0, 1.0, 1.0),
                dashed=bool(dashes) and dashes not in ("[] 0", "[]0"),
                width=float(d.get("width") or 0.0),
                colour=quantise(d.get("color") or d.get("fill")),
            )
        )
    return shapes


def quantise(colour) -> tuple[float, ...]:
    return tuple(round(c * 4) / 4 for c in colour) if colour else ()


def cluster_shapes(
    shapes: list[Shape], tol: float = 1.0, by_layer: bool = True, by_colour: bool = False
) -> list[Cluster]:
    """Groups shapes whose boxes touch (within `tol`) into clusters, one layer (and colour) at a time if asked.

    Splitting by colour keeps a symbol drawn on top of furniture or a wall from being glued to it."""
    groups: dict[tuple, list[Shape]] = {}
    for s in shapes:
        groups.setdefault((s.layer if by_layer else None, s.colour if by_colour else ()), []).append(s)
    clusters: list[Cluster] = []
    for group in groups.values():
        clusters.extend(_cluster_group(group, tol))
    return clusters


def _cluster_group(shapes: list[Shape], tol: float) -> list[Cluster]:
    n = len(shapes)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    boxes = np.array([s.box for s in shapes], dtype=np.float64).reshape(-1, 4)
    for i in range(n):
        b = boxes[i]
        near = np.nonzero(
            (boxes[:, 0] <= b[2] + tol)
            & (boxes[:, 2] >= b[0] - tol)
            & (boxes[:, 1] <= b[3] + tol)
            & (boxes[:, 3] >= b[1] - tol)
        )[0]
        for j in near:
            if j > i:
                parent[find(i)] = find(int(j))
    groups: dict[int, Cluster] = {}
    for i in range(n):
        groups.setdefault(find(i), Cluster()).shapes.append(shapes[i])
    return list(groups.values())


def absorb_fragments(clusters: list[Cluster], typical: float, max_gap: float) -> list[Cluster]:
    """Merges clusters much smaller than a symbol into the nearest cluster of the same layer and colour (broken lines)."""
    small = [c for c in clusters if c.size < typical * 0.7]
    big = [c for c in clusters if c.size >= typical * 0.7]
    for frag in small:
        best, best_gap = None, max_gap
        for c in big:
            if c.layer != frag.layer or c.colour != frag.colour:
                continue
            gap = box_gap(frag.box, c.box)
            if gap <= best_gap:
                best, best_gap = c, gap
        if best is not None:
            best.shapes.extend(frag.shapes)
        else:
            big.append(frag)
    return big
