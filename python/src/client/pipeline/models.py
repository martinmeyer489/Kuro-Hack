"""Model registry + one call interface for every provider behind the Langfuse gateway.

A model is named by a spec string: "<gateway id>[@<effort>]", e.g. "anthropic:claude-sonnet-5-5@low",
"openai:gpt-5.4-mini@low". The registry holds what the pipeline must know BEFORE calling a model:
  - how the provider shrinks images (long edge / short edge limits): a symbol smaller than ~25 px after that
    shrink is a guess, so the splicer cuts the page into tiles that survive the shrink;
  - per-image byte limit, images per request, context window: checked before the call (no wasted spend);
  - price per 1M tokens (None = unknown: check Langfuse), used for cost estimates and routing.

Image numbers are the documented provider behaviour where known and conservative guesses otherwise.
The eval matrix (eval_matrix.py) is how we find the real limits: sweep tile resolution per model.
"""

from __future__ import annotations

import base64
import json
import re
import time
from contextvars import ContextVar
from dataclasses import dataclass, replace

import pymupdf as fitz

from client.llm import anthropic, openai

MB = 1024 * 1024


@dataclass(frozen=True)
class ModelSpec:
    id: str  # gateway id, e.g. "anthropic:claude-sonnet-5-5"
    provider: str  # "anthropic" | "openai"
    tier: str  # "small" | "medium" | "large": routing hint only
    price_in: float | None  # USD per 1M input tokens (None = unknown)
    price_out: float | None
    max_long_edge: int  # px: larger images are downscaled by the provider
    max_short_edge: int | None = None  # px: OpenAI "high" detail also shrinks the short side to 768
    max_image_bytes: int = 5 * MB
    max_images: int = 20
    context_tokens: int = 200_000
    effort: str | None = None  # Anthropic output_config.effort / OpenAI reasoning.effort
    timeout: float = 120.0

    @property
    def name(self) -> str:
        default_edge = REGISTRY[self.id].max_long_edge if self.id in REGISTRY else None
        edge = f"#{self.max_long_edge}" if default_edge and self.max_long_edge != default_edge else ""
        return self.id + (f"@{self.effort}" if self.effort else "") + edge


_A = {"provider": "anthropic", "max_long_edge": 1568, "max_images": 100, "context_tokens": 1_000_000}
_O = {
    "provider": "openai",
    "max_long_edge": 2048,
    "max_short_edge": 768,
    "max_image_bytes": 20 * MB,
    "max_images": 50,
    "context_tokens": 400_000,
}

REGISTRY: dict[str, ModelSpec] = {
    m.id: m
    for m in [
        # Anthropic (prices: Anthropic list prices)
        ModelSpec("anthropic:claude-haiku-5-5", tier="small", price_in=0.10, price_out=0.50, **_A),
        ModelSpec("anthropic:claude-sonnet-5-5", tier="medium", price_in=2.0, price_out=10.0, **_A),
        ModelSpec("anthropic:claude-opus-5-5", tier="large", price_in=4.0, price_out=20.0, **_A),
        ModelSpec("anthropic:claude-fable-5-2", tier="large", price_in=8.0, price_out=40.0, **_A, timeout=240.0),
        # OpenAI (gpt-5.4 / gpt-6.x: Langfuse model prices, from the team's tests 01.12.; gateway may differ slightly)
        ModelSpec("openai:gpt-4.1-mini", tier="small", price_in=0.40, price_out=1.60, **_O),
        ModelSpec("openai:gpt-5-mini", tier="small", price_in=0.25, price_out=2.0, **_O),
        ModelSpec("openai:gpt-5.4-nano", tier="small", price_in=0.20, price_out=1.25, **_O),
        ModelSpec("openai:gpt-5.4-mini", tier="small", price_in=0.75, price_out=4.50, **_O),
        ModelSpec("openai:gpt-5.5", tier="large", price_in=None, price_out=None, **_O),
        ModelSpec("openai:gpt-6-luna", tier="small", price_in=0.10, price_out=0.50, **_O),
        ModelSpec("openai:gpt-6.1-terra", tier="medium", price_in=1.0, price_out=5.0, **_O),
        ModelSpec("openai:gpt-6-sol", tier="large", price_in=2.0, price_out=10.0, **_O),
        ModelSpec("openai:gpt-6.1-sol", tier="large", price_in=2.0, price_out=10.0, **_O),
        ModelSpec("openai:gpt-6.2-sol", tier="large", price_in=2.0, price_out=10.0, **_O),
    ]
}


def get(spec: str) -> ModelSpec:
    """'anthropic:claude-sonnet-5-5@low' -> ModelSpec. Unknown ids get conservative provider defaults.

    A '#<px>' suffix overrides the long-edge image limit, to probe whether a model reads larger images
    (e.g. 'anthropic:claude-opus-5-5@low#2576'). Check the eval before relying on it.
    """
    spec, _, px = spec.partition("#")
    mid, _, effort = spec.partition("@")
    base = REGISTRY.get(mid)
    if base is None:
        provider = mid.split(":", 1)[0]
        if provider not in ("anthropic", "openai"):
            raise ValueError(f"unknown provider in model spec {spec!r}")
        base = ModelSpec(mid, tier="medium", price_in=None, price_out=None, **(_A if provider == "anthropic" else _O))
    m = replace(base, effort=effort or None)
    return replace(m, max_long_edge=int(px)) if px else m


# ---------- limits ----------


def effective_size(m: ModelSpec, w: int, h: int) -> tuple[int, int]:
    """Pixel size the model actually sees after the provider's own downscaling."""
    s = min(1.0, m.max_long_edge / max(w, h))
    if m.max_short_edge:
        s = min(s, m.max_short_edge / min(w, h))
    return max(1, int(w * s)), max(1, int(h * s))


def image_tokens(m: ModelSpec, w: int, h: int) -> int:
    ew, eh = effective_size(m, w, h)
    if m.provider == "anthropic":
        return ew * eh // 750 + 1
    return 85 + 170 * (-(-ew // 512)) * (-(-eh // 512))  # OpenAI high detail: 512 px tiles


def estimate_cost(m: ModelSpec, tokens_in: int, tokens_out: int) -> float | None:
    if m.price_in is None or m.price_out is None:
        return None
    return tokens_in / 1e6 * m.price_in + tokens_out / 1e6 * m.price_out


class ModelInputError(Exception):
    """The request would break a model limit: raised before any spend."""


class ModelOutputError(Exception):
    """The model answered but not usably (refusal, truncated, no JSON)."""


def _fit_image(m: ModelSpec, png: bytes) -> tuple[bytes, str, int, int]:
    """Shrink/re-encode so the image is within the model's limits. Downscaling here instead of at the provider
    is lossless for us (it would shrink anyway) and keeps the request small."""
    pix = fitz.Pixmap(png)
    w, h = pix.width, pix.height
    ew, eh = effective_size(m, w, h)
    if (ew, eh) != (w, h):
        pix = fitz.Pixmap(pix, ew, eh, None)
        png = pix.tobytes("png")
    if len(png) <= m.max_image_bytes:
        return png, "image/png", pix.width, pix.height
    for q in (90, 80, 65):
        jpg = pix.tobytes("jpg", jpg_quality=q)
        if len(jpg) <= m.max_image_bytes:
            return jpg, "image/jpeg", pix.width, pix.height
    raise ModelInputError(f"image {pix.width}x{pix.height} too large for {m.name} even as JPEG")


# ---------- usage log (read by the eval and the trace) ----------

usage_log: ContextVar[list | None] = ContextVar("usage_log", default=None)


def _log(m: ModelSpec, stage: str, tin: int, tout: int, secs: float) -> None:
    log = usage_log.get()
    if log is not None:
        log.append(
            {
                "model": m.name,
                "stage": stage,
                "in": tin,
                "out": tout,
                "secs": round(secs, 2),
                "cost": estimate_cost(m, tin, tout),
            }
        )


def parse_json(text: str):
    text = re.sub(r"```(?:json)?", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ModelOutputError(f"no JSON object in answer: {text[:200]!r}")
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError as e:
        raise ModelOutputError(f"invalid JSON: {e}") from e


# Haiku/Sonnet 5.5 think before answering: a small max_tokens truncates the answer (team test: 2000 -> 0 %).
# Only used tokens are billed, so the limit stays high.
async def ask_json(spec: str | ModelSpec, images: list[bytes], prompt: str, *, stage: str, max_tokens: int = 16000):
    """Send images + prompt, return parsed JSON. Checks limits first; raises ModelInputError / ModelOutputError."""
    m = get(spec) if isinstance(spec, str) else spec
    if len(images) > m.max_images:
        raise ModelInputError(f"{len(images)} images > {m.max_images} allowed for {m.name}")
    fitted = [_fit_image(m, i) for i in images]
    est = sum(image_tokens(m, w, h) for _, _, w, h in fitted) + len(prompt) // 3 + max_tokens
    if est > m.context_tokens:
        raise ModelInputError(f"~{est} tokens > context {m.context_tokens} of {m.name}")
    t0 = time.perf_counter()
    if m.provider == "anthropic":
        content = [
            {"type": "image", "source": {"type": "base64", "media_type": mt, "data": base64.b64encode(b).decode()}}
            for b, mt, _, _ in fitted
        ] + [{"type": "text", "text": prompt}]
        kw = {"output_config": {"effort": m.effort}} if m.effort else {}
        resp = await anthropic.with_options(timeout=m.timeout, max_retries=1).messages.create(
            model=m.id, max_tokens=max_tokens, messages=[{"role": "user", "content": content}], **kw
        )
        _log(m, stage, resp.usage.input_tokens, resp.usage.output_tokens, time.perf_counter() - t0)
        if resp.stop_reason == "refusal":
            raise ModelOutputError("refusal")
        if resp.stop_reason == "max_tokens":
            raise ModelOutputError("truncated (max_tokens)")
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
    else:
        content = [
            {"type": "input_image", "image_url": f"data:{mt};base64,{base64.b64encode(b).decode()}", "detail": "high"}
            for b, mt, _, _ in fitted
        ] + [{"type": "input_text", "text": prompt}]
        kw = {"reasoning": {"effort": m.effort}} if m.effort else {}
        resp = await openai.with_options(timeout=m.timeout, max_retries=1).responses.create(
            model=m.id, max_output_tokens=max_tokens, input=[{"role": "user", "content": content}], **kw
        )
        u = resp.usage
        _log(m, stage, u.input_tokens if u else 0, u.output_tokens if u else 0, time.perf_counter() - t0)
        if resp.status != "completed":
            raise ModelOutputError(f"status {resp.status}")
        text = resp.output_text
    return parse_json(text)
