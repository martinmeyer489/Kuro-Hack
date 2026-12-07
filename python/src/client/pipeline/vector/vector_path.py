"""Counts legend symbols from the PDF's vector shapes and layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import median

import numpy as np
import pymupdf

from client.pipeline.vector import rules
from client.pipeline.vector.geometry import (
    Cluster,
    absorb_fragments,
    cluster_shapes,
    contains,
    extract_shapes,
    visible_layers,
)
from client.pipeline.vector.legend import Legend, LegendEntry, find_legends, page_words
from client.pipeline.vector.signature import render_shapes, similarity, variants

STRONG = 0.85  # a cluster this similar to a legend icon is that symbol
UNLAYERED = 0.92  # stricter without a layer to vouch for it: near-identical decoys score ~0.89
FAMILY = 0.9  # legend icons this similar to each other differ only by their letters (socket / socket-wp)
LAYER_PURITY = 0.6  # share of a layer's clusters that must match the legend for the layer to hold symbols


@dataclass
class VectorResult:
    names: list[str]
    counts: dict[str, int]
    unresolved: list[str]  # legend entries this path could not count; the fallback decides them
    has_text: bool
    legends: list[Legend] = field(default_factory=list)
    scope: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)


def analyse(doc: pymupdf.Document, page_no: int = 0) -> VectorResult:
    page = doc[page_no]
    layers = visible_layers(doc)
    shapes = [s for s in extract_shapes(page, layers) if not (s.layer and rules.DEMO_LAYER.search(s.layer))]
    words = page_words(page)
    legends = find_legends(page, shapes)
    entries = _dedupe([e for lg in legends for e in lg.entries])
    names = [e.name for e in entries]
    result = VectorResult(names, {n: 0 for n in names}, [], has_text=bool(words), legends=legends)
    if not entries:
        return result

    scope = rules.scope_polygon(words, shapes)
    result.scope = scope
    legend_boxes = [lg.box for lg in legends]
    # Shapes far bigger than any legend icon (frames, walls) can't be part of a symbol; leaving them out keeps them
    # from gluing a whole unlayered drawing into a single cluster.
    limit = 4 * _biggest_icon(entries)
    plan = [
        s
        for s in shapes
        if not any(_overlaps(s.box, b) for b in legend_boxes) and max(s.box[2] - s.box[0], s.box[3] - s.box[1]) <= limit
    ]
    clusters = _symbol_sized(cluster_shapes(plan, by_colour=True), entries)

    templates = {e.name: variants(render_shapes(e.icon)) for e in entries if e.icon}
    families = _families(entries, templates)
    scored = []
    for c in clusters:
        sig = render_shapes(c.shapes)
        ranked = sorted(((similarity(sig, t), n) for n, t in templates.items()), reverse=True)
        scored.append((c, ranked))

    symbol_layers = _symbol_layers(scored)
    # A colour-coded legend (several distinct icon colours) makes colour part of a symbol's identity.
    entry_colour = {e.name: Cluster(e.icon).colour for e in entries if e.icon}
    colour_coded = len({c for c in entry_colour.values() if c}) >= 3
    counted: list[tuple[Cluster, str, float]] = []
    for c, ranked in scored:
        if not ranked or c.dashed:
            continue
        if colour_coded:
            ranked = [(sc, n) for sc, n in ranked if entry_colour.get(n) == c.colour]
            if not ranked:
                continue
        score, name = ranked[0]
        if c.layer is not None and c.layer in symbol_layers:
            if score >= STRONG * 0.85:
                counted.append((c, name, score))
        elif c.layer is None and score >= UNLAYERED and not rules.ARCHITECTURAL.search(name):
            # Without a layer, door/window/bed outlines blend into the walls; vision counts those.
            counted.append((c, name, score))
    counted = _size_consistent(counted, entries)

    tags = {t for e in entries for t in e.letters}
    sizes = [c.size for c, _, _ in counted]
    reach = 1.5 * median(sizes) if sizes else 15.0
    tag_map = rules.assign_tags([c for c, _, _ in counted], words, tags, reach, by_colour=colour_coded)
    found: set[str] = set()
    for i, (c, name, _) in enumerate(counted):
        cx, cy = c.center
        if not rules.inside(scope, cx, cy):
            continue
        attached = tag_map.get(i, [])
        name = _pick_variant(name, {t for t in attached if t in tags}, families, entries)
        n = next((m for t in attached if (m := rules.multiplier(t))), 1)
        result.counts[name] += n
        found.add(name)

    for e in entries:
        if e.name in found:
            continue
        if not e.icon or rules.ARCHITECTURAL.search(e.name):
            result.unresolved.append(e.name)
    result.notes.append(f"symbol layers: {sorted(symbol_layers)}; clusters counted: {len(counted)}")
    return result


def _dedupe(entries: list[LegendEntry]) -> list[LegendEntry]:
    seen: dict[str, LegendEntry] = {}
    for e in entries:
        seen.setdefault(e.name.lower(), e)
    return list(seen.values())


def _overlaps(a, b) -> bool:
    return contains(b, (a[0] + a[2]) / 2, (a[1] + a[3]) / 2)


def _biggest_icon(entries: list[LegendEntry]) -> float:
    icon_sizes = [max(b[2] - b[0], b[3] - b[1]) for e in entries if (b := e.icon_box)]
    return max(icon_sizes) if icon_sizes else 30.0


def _symbol_sized(clusters: list[Cluster], entries: list[LegendEntry]) -> list[Cluster]:
    biggest = _biggest_icon(entries)
    by_layer: dict[str | None, list[Cluster]] = {}
    for c in clusters:
        by_layer.setdefault(c.layer, []).append(c)
    out = []
    for group in by_layer.values():
        sizes = [c.size for c in group if c.size > 1.0]
        typical = median(sizes) if sizes else 10.0
        merged = absorb_fragments(group, typical, max_gap=0.35 * typical)
        out.extend(c for c in merged if 2.0 <= c.size <= biggest * 4)
    return out


def _families(entries: list[LegendEntry], templates: dict[str, list]) -> dict[str, list[str]]:
    """Legend names whose icons are the same shape (they differ only by letters such as WP)."""
    out: dict[str, list[str]] = {}
    for a in entries:
        if a.name not in templates:
            continue
        out[a.name] = [
            b.name
            for b in entries
            if b.name in templates and similarity(templates[a.name][0], templates[b.name]) >= FAMILY
        ]
    return out


def _pick_variant(name: str, letters: set[str], families: dict[str, list[str]], entries: list[LegendEntry]) -> str:
    by_name = {e.name: e for e in entries}
    family = families.get(name, [name])
    for candidate in family:
        if set(by_name[candidate].letters) == letters:
            return candidate
    return name


def _symbol_layers(scored: list[tuple[Cluster, list[tuple[float, str]]]]) -> set[str]:
    stats: dict[str, list[bool]] = {}
    for c, ranked in scored:
        if c.layer is None or not rules.is_symbol_layer(c.layer):
            continue
        stats.setdefault(c.layer, []).append(bool(ranked) and ranked[0][0] >= STRONG)
    return {layer for layer, hits in stats.items() if sum(hits) >= LAYER_PURITY * len(hits)}


def _size_consistent(counted: list[tuple[Cluster, str, float]], entries: list[LegendEntry]) -> list:
    """Drops matches whose size, relative to their legend icon, is far off the drawing's usual plan/legend ratio."""
    icon_size = {e.name: max(b[2] - b[0], b[3] - b[1]) for e in entries if (b := e.icon_box)}
    ratios = [c.size / icon_size[n] for c, n, s in counted if s >= STRONG and icon_size.get(n)]
    if len(ratios) < 3:
        return counted
    typical = median(ratios)
    return [
        (c, n, s)
        for c, n, s in counted
        if rules.ARCHITECTURAL.search(n) or 0.5 * typical <= c.size / icon_size.get(n, c.size) <= 2.0 * typical
    ]
