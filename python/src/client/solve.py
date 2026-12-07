# Count every symbol in the drawing's legend: return {legend word: count}, e.g. {"socket": 14, "switch": 6}.
# The work happens in client/pipeline (see PIPELINE.md): preflight -> legend -> route -> layout -> splice -> count.
from client.pipeline.models import usage_log  # noqa: F401  (eval.py reads token usage from here)
from client.pipeline.run import run


async def solve(pdf: bytes) -> dict[str, int]:
    result, _trace = await run(pdf)
    return result
