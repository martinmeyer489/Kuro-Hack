"""Offline evaluation: runs solve() on every dataset/plan-*.pdf and scores it with the README's formula.

uv run --env-file .env python -m client.evaluate            # with vision calls (costs budget)
uv run python -m client.evaluate --no-llm                   # vector path only, free
uv run --env-file .env python -m client.evaluate plan-2 8   # just some drawings ("8" = "plan-8")
uv run --env-file .env python -m client.evaluate -j 4       # four drawings in parallel (faster, same cost)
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


def _number(pdf: Path) -> int:
    digits = pdf.stem.removeprefix("plan-")
    return int(digits) if digits.isdigit() else 10**6


def plans(names: list[str]) -> list[Path]:
    """Every dataset/plan-N.pdf with an answer key, in numeric order; `names` may be "plan-2" or just "2"."""
    wanted = {n if n.startswith("plan-") else f"plan-{n}" for n in names}
    pdfs = sorted((p for p in DATASET.glob("plan-*.pdf") if p.with_suffix(".json").exists()), key=_number)
    return [p for p in pdfs if not wanted or p.stem in wanted]


async def _run(pdf: Path) -> tuple[str, dict[str, float], float, str, list[str]]:
    from client2 import vision
    from client2.llm import with_request_id
    from client2.solve import solve

    truth = json.loads(pdf.with_suffix(".json").read_text())["counts"]
    started = time.perf_counter()
    try:
        predicted = await with_request_id(f"eval-{pdf.stem}-{int(time.time())}", solve(pdf.read_bytes()))
    except Exception as exc:  # noqa: BLE001 - solve() should never raise; score it as all zeros if it does
        predicted = {}
        print(f"{pdf.stem}: solve() raised {exc!r}")
    elapsed = time.perf_counter() - started
    budget = vision.current_budget()
    calls = f"{budget.calls_made} calls, {budget.input_tokens}+{budget.output_tokens} tokens" if budget else "0 calls"
    scores = score_drawing(predicted, truth)
    pred = {k.lower(): v for k, v in predicted.items()}
    true = {k.lower(): v for k, v in truth.items()}
    lines = [
        f"  {name:20} true {true.get(name, 0):>3}  got {pred.get(name, 0):>3}  {100 * sc:5.1f}%{'' if sc == 1.0 else '  ✗'}"
        for name, sc in scores.items()
    ]
    return pdf.stem, scores, elapsed, calls, lines


async def evaluate(names: list[str], jobs: int = 1) -> float:
    pdfs = plans(names)
    if not pdfs:
        print("no matching plans with a JSON answer key in", DATASET)
        return 0.0
    gate = asyncio.Semaphore(max(1, jobs))

    async def one(pdf: Path):
        async with gate:
            result = await _run(pdf)
        stem, scores, elapsed, calls, lines = result
        print(f"\n{stem}: {100 * sum(scores.values()) / len(scores):.1f}%  ({elapsed:.1f}s, {calls})", *lines, sep="\n")
        return result

    results = await asyncio.gather(*(one(p) for p in pdfs))
    all_scores = [sc for _, scores, *_ in results for sc in scores.values()]
    print("\nsummary")
    for stem, scores, elapsed, calls, _ in results:
        print(f"  {stem:8} {100 * sum(scores.values()) / len(scores):6.1f}%  {elapsed:6.1f}s  {calls}")
    per_drawing = [sum(s.values()) / len(s) for _, s, *_ in results]
    overall = 100 * sum(all_scores) / len(all_scores)
    print(
        f"\noverall accuracy: {overall:.1f}% over {len(all_scores)} symbols, "
        f"{100 * sum(per_drawing) / len(per_drawing):.1f}% mean per drawing ({len(results)} drawings)"
    )
    return overall


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("plans", nargs="*", help="e.g. plan-1 3 (default: every plan with a JSON)")
    parser.add_argument("-j", "--jobs", type=int, default=1, help="drawings solved in parallel (default 1)")
    parser.add_argument("--no-llm", action="store_true", help="skip vision calls (free, vector path only)")
    args = parser.parse_args()
    if args.no_llm:
        import client2.solve

        client2.solve.LLM_ENABLED = False
    asyncio.run(evaluate(args.plans, args.jobs))


if __name__ == "__main__":
    main()
