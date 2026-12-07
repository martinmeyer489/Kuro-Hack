"""Fallback for drawings without usable vectors: render, read the legend with a vision model, propose candidates
with colour-aware template matching, and let the vision model classify the candidate crops."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np
import pymupdf

from client2 import rules, vision

DPI = 200
MATCH_SCALE = 0.6  # detection runs on a downscaled copy
SCALES = (0.5, 0.58, 0.66, 0.75, 0.85, 0.95, 1.1)  # plan symbol size relative to its legend icon
PEAK = 0.35
MAX_CANDIDATES = 180
CELL = 80


@dataclass
class Entry:
    name: str
    icon_box: tuple[float, float, float, float]  # full-resolution pixels
    letters: str = ""
    template: np.ndarray | None = None  # float mask of the icon's ink
    colour: np.ndarray | None = None  # mean Lab colour of the icon's ink


@dataclass
class Sheet:
    entries: list[Entry]
    legend_boxes: list[tuple[float, float, float, float]]
    scope_box: tuple[float, float, float, float] | None
    plan_box: tuple[float, float, float, float] | None


@dataclass
class Candidate:
    x: float
    y: float
    size: float
    score: float
    guess: str


@dataclass
class RasterResult:
    counts: dict[str, int]
    names: list[str]
    notes: list[str] = field(default_factory=list)


def render(doc: pymupdf.Document, dpi: int = DPI) -> np.ndarray:
    pix = doc[0].get_pixmap(dpi=dpi, alpha=False)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3]
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


SHEET_PROMPT = """This image is a construction drawing sheet, {w} x {h} pixels.
1. Find every LEGEND on the sheet: a list or table where each row shows a small symbol icon next to its name. It may be \
titled LEGEND, SYMBOLS or KEY, or be untitled. There may be more than one. Ignore NOTES and the title block.
2. For each legend row give "name" exactly as written, "icon_box" = [x0, y0, x1, y1] in pixels tight around the icon \
graphic only (include letters drawn as part of the icon, exclude the name text), and "letters" = any letters drawn with \
the icon (e.g. "WP"), else "".
3. "scope_box": if a heavy dashed boundary labelled SCOPE marks the area to count, its [x0, y0, x1, y1] in pixels, else null.
4. "plan_box": [x0, y0, x1, y1] of the plan drawing area (excluding legend, notes and title block).
Reply with JSON only: {{"legends": [{{"box": [x0, y0, x1, y1], "entries": [{{"name": "...", "icon_box": [...], \
"letters": ""}}]}}], "scope_box": null, "plan_box": [...]}}"""


async def read_sheet(img: np.ndarray) -> Sheet | None:
    data, scale = await asyncio.to_thread(vision.encode, img)
    h, w = img.shape[:2]
    reply = await vision.ask_json(SHEET_PROMPT.format(w=round(w * scale), h=round(h * scale)), [data])
    if not reply:
        return None
    return parse_sheet(reply, scale, img.shape[:2])


def parse_sheet(reply: dict, scale: float, shape: tuple[int, ...]) -> Sheet | None:
    h, w = shape[:2]

    def box(value) -> tuple[float, float, float, float] | None:
        try:
            x0, y0, x1, y1 = (float(v) / scale for v in value)
        except (TypeError, ValueError):
            return None
        x0, x1 = sorted((max(0.0, min(w, x0)), max(0.0, min(w, x1))))
        y0, y1 = sorted((max(0.0, min(h, y0)), max(0.0, min(h, y1))))
        return (x0, y0, x1, y1) if x1 - x0 > 2 and y1 - y0 > 2 else None

    entries: list[Entry] = []
    legend_boxes = []
    seen: set[str] = set()
    for legend in reply.get("legends") or []:
        if not isinstance(legend, dict):
            continue
        if b := box(legend.get("box")):
            legend_boxes.append(b)
        for e in legend.get("entries") or []:
            if not isinstance(e, dict):
                continue
            name = str(e.get("name") or "").strip()
            icon = box(e.get("icon_box"))
            if not name or name.lower() in seen:
                continue
            seen.add(name.lower())
            entries.append(Entry(name, icon or (0, 0, 0, 0), str(e.get("letters") or "").strip()))
    if not entries:
        return None
    for e in entries:  # make sure every icon is masked out of the plan even if the legend box was missed
        if e.icon_box[2] > 0:
            legend_boxes.append(e.icon_box)
    return Sheet(entries, legend_boxes, box(reply.get("scope_box")), box(reply.get("plan_box")))


def inkness(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How strongly each pixel stands out from its local background (0..1), and the Lab image."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    background = cv2.cvtColor(cv2.medianBlur(img, 21), cv2.COLOR_BGR2LAB).astype(np.float32)
    dist = np.linalg.norm(lab - background, axis=2)
    return np.clip((dist - 15) / 40, 0, 1), lab


def colour_distance(lab: np.ndarray, colour: np.ndarray) -> np.ndarray:
    """Lab distance that mostly ignores lightness: thin anti-aliased lines look grey next to a bold legend icon."""
    d = lab - colour
    return np.sqrt((0.25 * d[..., 0]) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)


def extract_templates(img: np.ndarray, sheet: Sheet, ink: np.ndarray, lab: np.ndarray) -> None:
    for e in sheet.entries:
        x0, y0, x1, y1 = e.icon_box
        if x1 <= x0:
            continue
        m = 0.3 * max(x1 - x0, y1 - y0)
        X0, Y0 = max(0, int(x0 - m)), max(0, int(y0 - m))
        X1, Y1 = min(img.shape[1], int(x1 + m)), min(img.shape[0], int(y1 + m))
        mask = (ink[Y0:Y1, X0:X1] > 0.3).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        keep = np.zeros_like(mask)
        for k in range(1, n):
            x, y, w, h, area = stats[k]
            touches = x == 0 or y == 0 or x + w >= mask.shape[1] or y + h >= mask.shape[0]
            if area >= 4 and not touches:
                keep[labels == k] = 1
        ys, xs = np.nonzero(keep)
        if len(xs) < 6:
            continue
        e.template = keep[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].astype(np.float32)
        e.colour = lab[Y0:Y1, X0:X1][keep > 0].mean(axis=0)


LOOKALIKE = 0.6  # normalised shape correlation of two legend icons; unrelated icons stay below ~0.35
TRUST_GUESS = 0.9  # template score at which the template, not the vision model, picks between lookalikes


def _normalised(t: np.ndarray) -> np.ndarray:
    side = max(t.shape)
    pad = np.zeros((side, side), np.float32)
    oy, ox = (side - t.shape[0]) // 2, (side - t.shape[1]) // 2
    pad[oy : oy + t.shape[0], ox : ox + t.shape[1]] = t
    return cv2.GaussianBlur(cv2.resize(pad, (40, 40), interpolation=cv2.INTER_AREA), (0, 0), 1.5)


def lookalikes(sheet: Sheet) -> set[frozenset[str]]:
    """Pairs of legend icons with near-identical shape and colour (socket vs double-socket)."""
    entries = [e for e in sheet.entries if e.template is not None and e.colour is not None]
    out = set()
    for i, a in enumerate(entries):
        for b in entries[i + 1 :]:
            assert a.template is not None and b.template is not None and a.colour is not None and b.colour is not None
            shape = float(
                cv2.matchTemplate(_normalised(a.template), _normalised(b.template), cv2.TM_CCOEFF_NORMED)[0, 0]
            )
            if shape >= LOOKALIKE and float(colour_distance(a.colour, b.colour)) <= 20:
                out.add(frozenset((a.name, b.name)))
    return out


def refine_scope(img: np.ndarray, box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Snaps each edge of the model's rough scope box to the heavy dashed boundary line nearest to it."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thick = cv2.erode((gray < 90).astype(np.uint8), np.ones((3, 3), np.uint8))  # heavy lines survive, thin ones go
    x0, y0, x1, y1 = (int(v) for v in box)
    h, w = gray.shape
    reach = int(0.04 * max(h, w))
    rows = cv2.morphologyEx(thick, cv2.MORPH_CLOSE, np.ones((1, 41), np.uint8))
    cols = cv2.morphologyEx(thick, cv2.MORPH_CLOSE, np.ones((41, 1), np.uint8))

    def snap(value: int, profile_of, span: int) -> int:
        lo, hi = max(0, value - reach), value + reach
        profile = profile_of(lo, hi)
        if profile.size == 0 or profile.max() < 0.5 * span:
            return value
        best = np.flatnonzero(profile >= 0.9 * profile.max())
        return int(lo + best[np.argmin(np.abs(lo + best - value))])

    rx = slice(max(0, x0), min(w, x1))
    ry = slice(max(0, y0), min(h, y1))
    top = snap(y0, lambda a, b: rows[a:b, rx].sum(axis=1), x1 - x0)
    bottom = snap(y1, lambda a, b: rows[a:b, rx].sum(axis=1), x1 - x0)
    left = snap(x0, lambda a, b: cols[ry, a:b].sum(axis=0), y1 - y0)
    right = snap(x1, lambda a, b: cols[ry, a:b].sum(axis=0), y1 - y0)
    if right - left < 0.5 * (x1 - x0) or bottom - top < 0.5 * (y1 - y0):
        return box
    return (float(left), float(top), float(right), float(bottom))


def propose(img: np.ndarray, sheet: Sheet, ink: np.ndarray, lab: np.ndarray) -> list[Candidate]:
    """Template peaks for every legend icon at several scales and orientations, merged across symbols."""
    f = MATCH_SCALE
    shape = (round(img.shape[0] * f), round(img.shape[1] * f))
    entries = [e for e in sheet.entries if e.template is not None and not rules.ARCHITECTURAL.search(e.name)]
    if not entries:
        return []

    def response(e: Entry) -> tuple[np.ndarray, np.ndarray]:
        assert e.template is not None and e.colour is not None
        weight = ink * np.exp(-((colour_distance(lab, e.colour) / 35.0) ** 2))
        for x0, y0, x1, y1 in sheet.legend_boxes:
            weight[int(y0) : int(y1) + 1, int(x0) : int(x1) + 1] = 0
        if sheet.scope_box is not None:  # spend the candidate budget inside the scope only
            x0, y0, x1, y1 = (int(v) for v in sheet.scope_box)
            m = int(max(e.template.shape))
            outside = np.ones_like(weight, dtype=bool)
            outside[max(0, y0 - m) : y1 + m, max(0, x0 - m) : x1 + m] = False
            weight[outside] = 0
        small = cv2.GaussianBlur(cv2.resize(weight, (shape[1], shape[0]), interpolation=cv2.INTER_AREA), (0, 0), 0.8)
        best = np.full(shape, -1.0, np.float32)
        size = np.zeros(shape, np.float32)
        for s in SCALES:
            seen: list[np.ndarray] = []
            for flipped in (e.template, e.template[:, ::-1]):
                for k in range(4):
                    t = np.ascontiguousarray(np.rot90(flipped, k))
                    t = cv2.resize(t, None, fx=s * f, fy=s * f, interpolation=cv2.INTER_AREA)
                    if min(t.shape) < 4:
                        continue
                    t = cv2.GaussianBlur(t, (0, 0), 0.8)
                    if any(a.shape == t.shape and np.abs(a - t).mean() < 0.02 for a in seen):
                        continue
                    seen.append(t)
                    res = cv2.matchTemplate(small, t, cv2.TM_CCOEFF_NORMED)
                    th, tw = t.shape
                    amount = cv2.boxFilter(small, -1, (tw, th), normalize=False)
                    amount = amount[th // 2 : th // 2 + res.shape[0], tw // 2 : tw // 2 + res.shape[1]]
                    ratio = amount / max(float(t.sum()), 1e-3)
                    res[(ratio < 0.5) | (ratio > 2.0)] = -1
                    full = np.full(shape, -1.0, np.float32)
                    full[th // 2 : th // 2 + res.shape[0], tw // 2 : tw // 2 + res.shape[1]] = res
                    better = full > best
                    best[better] = full[better]
                    size[better] = max(t.shape) / f
        return best, size

    with ThreadPoolExecutor(max_workers=min(8, len(entries))) as pool:
        maps = list(pool.map(response, entries))
    best = np.full(shape, -1.0, np.float32)
    label = np.full(shape, -1, np.int16)
    size = np.zeros(shape, np.float32)
    for k, (b, s) in enumerate(maps):
        better = b > best
        best[better], label[better], size[better] = b[better], k, s[better]

    ys, xs = np.nonzero((best >= PEAK) & (best == cv2.dilate(best, np.ones((5, 5), np.uint8))))
    peaks = sorted(zip(best[ys, xs], ys, xs, strict=True), reverse=True)
    out: list[Candidate] = []
    for score, y, x in peaks:
        sz = float(size[y, x])
        cx, cy = x / f, y / f
        if any((c.x - cx) ** 2 + (c.y - cy) ** 2 < (0.9 * max(c.size, sz)) ** 2 for c in out):
            continue
        out.append(Candidate(cx, cy, sz, float(score), entries[int(label[y, x])].name))
        if len(out) >= MAX_CANDIDATES:
            break
    return out + _blobs(sheet, ink, lab, entries, out)[: max(0, MAX_CANDIDATES - len(out))]


def _blobs(sheet: Sheet, ink: np.ndarray, lab: np.ndarray, entries: list[Entry], found: list[Candidate]) -> list:
    """Isolated, symbol-sized ink blobs in a legend colour that template matching missed."""
    if not found:
        return []
    typical = float(np.median([c.size for c in found]))
    mask = (ink > 0.3).astype(np.uint8)
    for x0, y0, x1, y1 in sheet.legend_boxes:
        mask[int(y0) : int(y1) + 1, int(x0) : int(x1) + 1] = 0
    n, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask)
    out: list[Candidate] = []
    for k in range(1, n):
        x, y, w, h, _area = stats[k]
        size = max(w, h)
        if not (0.5 * typical <= size <= 1.6 * typical) or max(w, h) > 3 * max(1, min(w, h)):
            continue
        cx, cy = x + w / 2, y + h / 2
        if any((c.x - cx) ** 2 + (c.y - cy) ** 2 < (0.9 * max(c.size, size)) ** 2 for c in found + out):
            continue
        colour = lab[y : y + h, x : x + w][labels[y : y + h, x : x + w] == k].mean(axis=0)
        dist, guess = min((float(colour_distance(colour, e.colour)), e.name) for e in entries if e.colour is not None)
        if dist <= 40:
            out.append(Candidate(cx, cy, float(size), 0.0, guess))
    return out


def crop_sheet(img: np.ndarray, cands: list[Candidate]) -> np.ndarray:
    cols = 12
    rows = (len(cands) + cols - 1) // cols
    sheet = np.full((rows * (CELL + 16), cols * CELL, 3), 255, np.uint8)
    for i, c in enumerate(cands):
        half = 1.3 * c.size
        x0, y0 = int(max(0, c.x - half)), int(max(0, c.y - half))
        x1, y1 = int(min(img.shape[1], c.x + half)), int(min(img.shape[0], c.y + half))
        crop = img[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        side = max(crop.shape[:2])
        pad = np.full((side, side, 3), 255, np.uint8)
        pad[: crop.shape[0], : crop.shape[1]] = crop
        cell = cv2.resize(pad, (CELL - 4, CELL - 4), interpolation=cv2.INTER_AREA)
        r, q = divmod(i, cols)
        oy, ox = r * (CELL + 16) + 16, q * CELL + 2
        sheet[oy : oy + CELL - 4, ox : ox + CELL - 4] = cell
        cv2.rectangle(sheet, (ox - 1, oy - 1), (ox + CELL - 4, oy + CELL - 4), (200, 200, 200), 1)
        cv2.putText(sheet, str(i), (ox, oy - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 200), 1)
    return sheet


CLASSIFY_PROMPT = """Image 1 is the legend of a construction drawing. Image 2 is a grid of numbered crops from the plan; \
each crop is centred on a candidate symbol.
For each crop, name the legend symbol drawn at the CENTRE of the crop, or "none" if the centre shows no legend symbol \
(furniture, walls, text, trees, half a symbol, or a symbol only at the crop edge). Legend names: {names}.
Rules: symbols may be rotated or mirrored. A symbol inside another symbol is part of it (name the whole). Letters drawn \
beside a symbol (e.g. WP) select the lettered legend variant. If a number with x (e.g. "3x") is written right beside the \
centre symbol, give that multiplier. If the centre symbol is drawn dashed and struck through (demolished), say so.
Reply with JSON only: {{"labels": ["<name or none>", ... one per crop in order, {n} items], \
"multipliers": {{"<crop number>": <n>}}, "demolished": [<crop numbers>]}}"""


async def classify(img: np.ndarray, sheet: Sheet, cands: list[Candidate]) -> dict[int, tuple[str, int]] | None:
    if not cands:
        return {}
    legend = _legend_crop(img, sheet)
    grid = await asyncio.to_thread(crop_sheet, img, cands)
    (legend_data, _), (grid_data, _) = await asyncio.gather(
        asyncio.to_thread(vision.encode, legend, 1000), asyncio.to_thread(vision.encode, grid)
    )
    names = [e.name for e in sheet.entries if not rules.ARCHITECTURAL.search(e.name)]
    prompt = CLASSIFY_PROMPT.format(names=", ".join(names), n=len(cands))
    reply = await vision.ask_json(prompt, [legend_data, grid_data], max_tokens=6000)
    if not reply or not isinstance(reply.get("labels"), list):
        return None
    by_lower = {n.lower(): n for n in names}
    multipliers = reply.get("multipliers") or {}
    demolished = {int(i) for i in reply.get("demolished") or [] if str(i).isdigit()}
    out = {}
    for i, raw in enumerate(reply["labels"][: len(cands)]):
        name = by_lower.get(str(raw).strip().lower())
        if name is None or i in demolished:
            continue
        try:
            n = max(1, int(multipliers.get(str(i), 1)))
        except (TypeError, ValueError):
            n = 1
        out[i] = (name, n)
    return out


def _legend_crop(img: np.ndarray, sheet: Sheet) -> np.ndarray:
    icons = [e.icon_box for e in sheet.entries if e.icon_box[2] > 0]
    boxes = [b for b in sheet.legend_boxes if b not in icons] or icons
    x0 = int(min(b[0] for b in boxes))
    y0 = int(min(b[1] for b in boxes))
    x1 = int(max(b[2] for b in boxes))
    y1 = int(max(b[3] for b in boxes))
    return img[max(0, y0 - 10) : y1 + 10, max(0, x0 - 10) : x1 + 10]


ARCH_PROMPT = """This is part of a construction drawing{scope_note}. Count these legend items in the image: {names}.
Rules: a door is one door leaf with its swing arc (an opening without a leaf is not a door; a double door is two). \
A window is one glazed gap in an outside wall. A bed is any bed. Do not count anything in the legend or title block. \
Demolished items (dashed and struck through) do not count. Items in a layer that is not shown do not count.
{extra}Reply with one JSON object and nothing else (no prose before it). Keep "notes" brief, one short line per item:
{{"notes": {{"<name>": "<where you found each one>"}}, "counts": {{"<name>": <int>, ...}}}}"""


async def count_by_vision(
    img: np.ndarray, names: list[str], region: tuple[float, float, float, float] | None, extra_names: Sequence[str] = ()
) -> dict[str, int] | None:
    """Asks the model to count `names` (plus `extra_names` as a cross-check) inside `region` of the rendered page."""
    if not names and not extra_names:
        return {}
    crop = img
    if region is not None:
        x0, y0, x1, y1 = (int(v) for v in region)
        m = 10
        crop = img[max(0, y0 - m) : y1 + m, max(0, x0 - m) : x1 + m]
    data, _ = await asyncio.to_thread(vision.encode, crop)
    all_names = list(names) + [n for n in extra_names if n not in names]
    prompt = ARCH_PROMPT.format(
        scope_note=" cropped to the area in scope" if region is not None else "",
        names=", ".join(all_names),
        extra="",
    )
    reply = await vision.ask_json(prompt, [data], max_tokens=6000)  # leaves room for the model's thinking
    counts = reply.get("counts") if reply else None
    if not isinstance(counts, dict):
        return None
    lower = {str(k).strip().lower(): v for k, v in counts.items()}
    out = {}
    for n in all_names:
        try:
            out[n] = max(0, int(lower.get(n.lower(), 0)))
        except (TypeError, ValueError):
            out[n] = 0
    return out


def in_box(box: tuple[float, float, float, float] | None, x: float, y: float) -> bool:
    return box is None or (box[0] <= x <= box[2] and box[1] <= y <= box[3])


async def solve_raster(doc: pymupdf.Document, partial: dict[str, int] | None = None) -> RasterResult:
    """Raster fallback; fills `partial` with whatever is known so far, so a timeout still answers every name."""
    partial = {} if partial is None else partial
    img = await asyncio.to_thread(render, doc)
    sheet = await read_sheet(img)
    if sheet is None:
        return RasterResult({}, [], ["legend not readable"])
    names = [e.name for e in sheet.entries]
    counts = {n: 0 for n in names}
    partial.update(counts)
    if sheet.scope_box is not None:
        sheet.scope_box = await asyncio.to_thread(refine_scope, img, sheet.scope_box)
    ink, lab = await asyncio.to_thread(inkness, img)
    await asyncio.to_thread(extract_templates, img, sheet, ink, lab)
    twins = lookalikes(sheet)
    cands = await asyncio.to_thread(propose, img, sheet, ink, lab)
    cands = [c for c in cands if in_box(sheet.scope_box, c.x, c.y)]
    arch = [n for n in names if rules.ARCHITECTURAL.search(n)]
    region = sheet.scope_box or sheet.plan_box
    labels, arch_counts = await asyncio.gather(classify(img, sheet, cands), count_by_vision(img, arch, region))
    notes = [f"{len(cands)} candidates"]
    if labels is None:
        notes.append("classification failed: using template guesses")
        labels = {i: (c.guess, 1) for i, c in enumerate(cands) if c.score >= 0.7}
    if arch_counts is None and arch:
        notes.append(f"could not count {', '.join(arch)}")
    for i, (name, n) in labels.items():
        c = cands[i]
        if name != c.guess and frozenset((name, c.guess)) in twins and c.score >= TRUST_GUESS:
            name = c.guess  # the vision model confuses lookalikes at crop size; a clear template match does not
        counts[name] += n
    for name, n in (arch_counts or {}).items():
        counts[name] = n
    return RasterResult(counts, names, notes)
