"""Routing: which model for which drawing.

Features are computed from preflight + legend (no model call), mapped to a difficulty bucket, and the bucket is
looked up in routing.json, which eval_matrix.py writes from measured results. Without that file the defaults
below apply. Environment variables override everything (for experiments):
  SOLVE_COUNT_MODEL, SOLVE_LEGEND_MODEL, SOLVE_LAYOUT_MODEL (empty = no layout call), SOLVE_FALLBACK_MODEL,
  SOLVE_MIN_SYMBOL_PX, SOLVE_MAX_TILES, SOLVE_TILES ("CxR" forces a grid).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from client.pipeline.legend import Legend, norm
from client.pipeline.preflight import DocProfile

ROUTING_FILE = Path(__file__).resolve().parent / "routing.json"


@dataclass
class Route:
    count_model: str = "openai:gpt-6.2-sol"
    fallback_model: str | None = "anthropic:claude-sonnet-5-5"
    legend_model: str = "anthropic:claude-haiku-5-5"
    layout_model: str | None = "anthropic:claude-haiku-5-5"
    min_symbol_px: int = 28
    max_tiles: int = 12
    tiles: str | None = None  # "CxR" forces a grid
    bucket: str = "default"
    source: str = "defaults"


# Defaults from the team's tests (01.12.2026), used until eval_matrix.py writes routing.json:
#  - legend: Haiku read 18/18 legends exactly (Sonnet too) -> Haiku (~0.001 $/plan); it is only the vision fallback
#    behind metadata + OCR anyway.
#  - count: on 18 plans (3x2 tiles @ 200 dpi) gpt-6.2-sol 96.5 % at 0.054 $/plan vs Sonnet 5.5 90.0 % at 0.090 $/plan;
#    gpt-6.2-sol equal or better on 16/17 plans with a real solution. The counting model decides accuracy, not the
#    legend model. Sonnet stays as fallback (other provider = robust against one provider failing).
#  - "simple" path (Haiku, whole sheet, one call): 97-100 % on plan-1 for ~0.001 $, but 87-94 % on plan-2 and ~75 % on
#    plan-3. plan-2 (raster, 3 symbols) lands in "easy" here, so it is NOT the default: 10 points of accuracy cost more
#    than any speed/cost rank can win back. Opt in per bucket via routing.json or
#    SOLVE_COUNT_MODEL=anthropic:claude-haiku-5-5 SOLVE_TILES=1x1. (Vector plans like plan-1 are usually answered by
#    the free rule-based step before routing anyway.)
DEFAULTS = {
    "easy": Route(),
    "medium": Route(),
    "hard": Route(),
}


def lookalikes(names: list[str]) -> int:
    """Pairs of legend names where one contains the other's words (socket / double-socket, light / emergency-light)."""
    toks = [set(norm(n).split("-")) for n in names]
    return sum(1 for i, a in enumerate(toks) for b in toks[i + 1 :] if a < b or b < a)


def features(profile: DocProfile, legend: Legend) -> dict:
    notes = (legend.notes or "").lower()
    sym = legend.symbol_pt
    return {
        "n_symbols": len(legend.names),
        "lookalikes": lookalikes(legend.names),
        "marks": sum(1 for s in legend.symbols if s.marks),
        "raster_only": profile.raster_only,
        "outlined_text": profile.outlined_text,
        "has_metadata": profile.has_metadata,
        "symbol_pt": round(sym, 1) if sym else None,
        "legend_source": legend.source,
        "legend_confidence": legend.confidence,
        "scope_note": "scope" in notes,
        "demolition_note": "demoli" in notes,
        "multiplier_note": bool(re.search(r"\b\d+\s?x\b|stands for|multipl", notes)),
        "hidden_layers": len(profile.hidden_layers),
    }


def bucket(f: dict) -> str:
    score = 0
    score += 2 if f["n_symbols"] >= 10 else 1 if f["n_symbols"] >= 5 else 0
    score += 2 if f["lookalikes"] >= 3 else 1 if f["lookalikes"] else 0
    score += 1 if f["raster_only"] or f["outlined_text"] else 0
    score += 1 if f["symbol_pt"] and f["symbol_pt"] < 10 else 0
    score += 1 if f["demolition_note"] or f["multiplier_note"] else 0
    score += 1 if f["legend_confidence"] in ("low", "none") else 0
    return "hard" if score >= 4 else "medium" if score >= 2 else "easy"


def _load_table() -> dict:
    try:
        return json.loads(ROUTING_FILE.read_text())
    except (OSError, ValueError):
        return {}


def legend_model(overrides: dict | None = None) -> str:
    """The legend is read before the drawing's features are known, so it has one model for all buckets."""
    return (
        (overrides or {}).get("legend_model")
        or os.environ.get("SOLVE_LEGEND_MODEL")
        or _load_table().get("legend_model")
        or Route().legend_model
    )


def choose(f: dict, overrides: dict | None = None) -> Route:
    b = bucket(f)
    route, source = DEFAULTS[b], "defaults"
    table = _load_table().get("buckets", {})
    if b in table:
        route, source = Route(**{**asdict(DEFAULTS[b]), **table[b]}), "routing.json"
    route = Route(**{**asdict(route), "bucket": b, "source": source})
    env = {
        "count_model": os.environ.get("SOLVE_COUNT_MODEL"),
        "legend_model": os.environ.get("SOLVE_LEGEND_MODEL"),
        "layout_model": os.environ.get("SOLVE_LAYOUT_MODEL"),
        "fallback_model": os.environ.get("SOLVE_FALLBACK_MODEL"),
        "min_symbol_px": os.environ.get("SOLVE_MIN_SYMBOL_PX"),
        "max_tiles": os.environ.get("SOLVE_MAX_TILES"),
        "tiles": os.environ.get("SOLVE_TILES"),
    }
    for k, v in {**{k: v for k, v in env.items() if v is not None}, **(overrides or {})}.items():
        if k in ("min_symbol_px", "max_tiles") and v not in (None, ""):
            v = int(v)
        if k in ("layout_model", "fallback_model", "tiles") and v == "":
            v = None
        setattr(route, k, v)
        route.source = "override"
    return route
