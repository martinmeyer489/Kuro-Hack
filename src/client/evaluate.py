"""Offline evaluation: runs solve() on every dataset/plan-*.pdf and scores it with the README's formula.

uv run --env-file .env python -m client.evaluate            # with vision calls (costs budget)
uv run python -m client.evaluate --no-llm                   # vector path only, free
uv run --env-file .env python -m client.evaluate plan-2     # just some drawings
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

DATASET = Path(__file__).resolve().parents[3] / "dataset"


def symbol_score(predicted: int, true: int) -> float:
    """100% for an exact count, minus the share it is off by; off by 10 or more (or any count of an absent symbol) is 0%."""
    off = abs(predicted - true)
    if true == 0:
        return 1.0 if predicted == 0 else 0.0
    if off >= 10:
        return 0.0
    return max(0.0, 1.0 - off / true)


def score_drawing(predicted: dict[str, int], truth: dict[str, int]) -> dict[str, float]:
    """Per-symbol scores; legend symbols left out count as 0, extra symbols counted above 0 score 0%."""
    pred = {k.lower(): v for k, v in predicted.items()}
    true = {k.lower(): v for k, v in truth.items()}
    scores = {name: symbol_score(pred.get(name, 0), n) for name, n in true.items()}
    for name, n in pred.items():
        if name not in true and n > 0:
            scores[name] = 0.0
    return scores


async def evaluate(names: list[str]) -> float:
    from client import vision
    from client.llm import with_request_id
    from client.solve import solve

    pdfs = sorted(DATASET.glob("plan-*.pdf"))
    if names:
        pdfs = [p for p in pdfs if p.stem in names]
    all_scores: list[float] = []
    for pdf in pdfs:
        truth = json.loads(pdf.with_suffix(".json").read_text())["counts"]
        started = time.perf_counter()
        predicted = await with_request_id(f"eval-{pdf.stem}-{int(time.time())}", solve(pdf.read_bytes()))
        elapsed = time.perf_counter() - started
        budget = vision.current_budget()
        scores = score_drawing(predicted, truth)
        all_scores.extend(scores.values())
        calls = f"{budget.calls_made} calls, {budget.input_tokens}+{budget.output_tokens} tokens" if budget else ""
        print(f"\n{pdf.stem}: {100 * sum(scores.values()) / len(scores):.1f}%  ({elapsed:.1f}s, {calls})")
        pred = {k.lower(): v for k, v in predicted.items()}
        true = {k.lower(): v for k, v in truth.items()}
        for name, s in scores.items():
            mark = "" if s == 1.0 else "  ✗"
            print(f"  {name:20} true {true.get(name, 0):>3}  got {pred.get(name, 0):>3}  {100 * s:5.1f}%{mark}")
    overall = 100 * sum(all_scores) / len(all_scores) if all_scores else 0.0
    print(f"\noverall accuracy: {overall:.1f}% over {len(all_scores)} symbols")
    return overall


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("plans", nargs="*", help="e.g. plan-1 plan-3 (default: all)")
    parser.add_argument("--no-llm", action="store_true", help="skip vision calls (free, vector path only)")
    args = parser.parse_args()
    if args.no_llm:
        import client.solve

        client.solve.LLM_ENABLED = False
    asyncio.run(evaluate(args.plans))


if __name__ == "__main__":
    main()
