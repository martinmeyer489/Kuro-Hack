"""Vision-model calls through the Langfuse gateway: images in, JSON out, with a per-drawing call budget."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
from contextvars import ContextVar
from dataclasses import dataclass

import cv2
import numpy as np

MODEL = os.environ.get("VISION_MODEL", "claude-sonnet-5-5")
MAX_CALLS = int(os.environ.get("VISION_MAX_CALLS", "4"))
CALL_TIMEOUT = 100.0
MAX_SIDE = 1568  # longest image side the model sees without downscaling


@dataclass
class Budget:
    calls_left: int = MAX_CALLS
    enabled: bool = True
    calls_made: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


_budget: ContextVar[Budget | None] = ContextVar("vision_budget", default=None)


def start_budget(enabled: bool = True) -> Budget:
    budget = Budget(enabled=enabled)
    _budget.set(budget)
    return budget


def current_budget() -> Budget | None:
    return _budget.get()


def available() -> bool:
    budget = _budget.get()
    return budget is None or (budget.enabled and budget.calls_left > 0)


def encode(image: np.ndarray, max_side: int = MAX_SIDE) -> tuple[str, float]:
    """PNG-encodes an image (downscaled to fit `max_side`); returns base64 and the scale applied."""
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("could not encode image")
    return base64.b64encode(buf.tobytes()).decode(), scale


async def ask_json(prompt: str, images: list[str], max_tokens: int = 4000) -> dict | None:
    """Sends base64 PNGs plus a prompt; returns the JSON object in the reply, or None if unavailable/failed."""
    from client.llm import anthropic

    budget = _budget.get()
    for attempt in range(2):
        if not available():
            return None
        if budget is not None:
            budget.calls_left -= 1
            budget.calls_made += 1
        content: list = [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}} for data in images
        ]
        content.append({"type": "text", "text": prompt})
        try:
            message = await asyncio.wait_for(
                anthropic.messages.create(
                    model=MODEL, max_tokens=max_tokens, messages=[{"role": "user", "content": content}]
                ),
                CALL_TIMEOUT,
            )
            if budget is not None and message.usage is not None:
                budget.input_tokens += message.usage.input_tokens
                budget.output_tokens += message.usage.output_tokens
            text = "".join(getattr(block, "text", "") for block in message.content)
            parsed = parse_json(text)
            if parsed is not None:
                return parsed
            print("⚠️  vision reply had no JSON")
        except Exception as error:  # noqa: BLE001
            print(f"⚠️  vision call failed ({type(error).__name__})")
        if attempt == 0:
            await asyncio.sleep(1.0)
    return None


def parse_json(text: str) -> dict | None:
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text[text.find("{") : text.rfind("}") + 1]
    try:
        value = json.loads(candidate)
    except (json.JSONDecodeError, ValueError):
        return None
    return value if isinstance(value, dict) else None
