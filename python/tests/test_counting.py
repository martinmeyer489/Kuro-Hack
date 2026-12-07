from pathlib import Path

import pymupdf
import pytest

from client.evaluate import score_drawing, symbol_score
from client.pipeline.vector import vector_path
from client.pipeline.vector.rules import multiplier

DATASET = Path(__file__).resolve().parents[2] / "dataset"


def test_symbol_score_follows_readme():
    assert symbol_score(10, 10) == 1.0
    assert symbol_score(9, 10) == pytest.approx(0.9)
    assert symbol_score(15, 4) == 0.0  # off by 10 or more
    assert symbol_score(0, 0) == 1.0
    assert symbol_score(1, 0) == 0.0


def test_score_drawing_missing_and_extra_symbols():
    scores = score_drawing({"Socket": 3, "ghost": 2}, {"socket": 3, "light": 4})
    assert scores == {"socket": 1.0, "light": 0.0, "ghost": 0.0}


@pytest.mark.parametrize(("text", "n"), [("3x", 3), ("x2", 2), ("4X", 4), ("WP", None), ("13", None)])
def test_multiplier(text, n):
    assert multiplier(text) == n


def analyse(plan: str) -> vector_path.VectorResult:
    return vector_path.analyse(pymupdf.open(DATASET / f"{plan}.pdf"))


def test_plan_1_vector_counts():
    result = analyse("plan-1")
    assert result.counts == {"socket": 12, "switch": 6, "light": 7}
    assert result.unresolved == []


def test_plan_3_vector_counts_leave_doors_for_vision():
    result = analyse("plan-3")
    truth = {
        "socket": 9, "socket-wp": 5, "double-socket": 12, "switch": 7, "two-way-switch": 5, "light": 21,
        "emergency-light": 6, "extinguisher": 4, "call-point": 3, "sprinkler": 0, "window": 16,
    }  # fmt: skip
    assert set(result.names) == set(truth) | {"door"}
    assert {n: result.counts[n] for n in truth} == truth
    assert result.unresolved == ["door"]


def test_picture_only_pdf_is_not_vector():
    result = analyse("plan-2")
    assert not result.has_text


def test_plan_4_unlayered_vector_with_table_legend():
    # No layers and a boxed legend table; counts checked by eye (no answer key ships with plan-4).
    result = analyse("plan-4")
    assert result.counts == {"socket": 10, "switch": 5, "light": 8, "data": 4, "smoke-detector": 0}
