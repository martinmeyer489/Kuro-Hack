import os
from collections.abc import Awaitable
from contextvars import ContextVar

import httpx2
from anthropic import AsyncAnthropic
from anthropic import DefaultAsyncHttpxClient as AnthropicHttpClient
from openai import AsyncOpenAI
from openai import DefaultAsyncHttpxClient as OpenAIHttpClient

from client2.heartbeat import receive_api_key

receive_api_key()  # 🔑 if LANGFUSE_GATEWAY_KEY is missing: gets your team's key from the hackathon server and saves it in .env

# Every model call goes through the Langfuse AI Gateway with your team key, which records what each call costs.
# Calls made while answering a drawing are tagged with its request id, so their cost counts for that drawing.
GATEWAY_URL = "https://gateway.cloud.langfuse.com"
if not os.environ.get("LANGFUSE_GATEWAY_KEY"):
    print("⚠️  LANGFUSE_GATEWAY_KEY is not set: your team key goes in .env")
# Without a key the SDKs won't even start, so the server keeps running and only model calls fail.
api_key = os.environ.get("LANGFUSE_GATEWAY_KEY") or "missing-LANGFUSE_GATEWAY_KEY"

_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)


async def with_request_id[T](request_id: str, work: Awaitable[T]) -> T:
    """Awaits `work` with every model call inside it (tasks and to_thread included) tagged with `request_id`."""
    token = _request_id.set(request_id)
    try:
        return await work
    finally:
        _request_id.reset(token)


async def _tag_request(request: httpx2.Request) -> None:
    if request_id := _request_id.get():
        request.headers["langfuse-session-id"] = request_id


openai = AsyncOpenAI(
    api_key=api_key,
    base_url=f"{GATEWAY_URL}/openai/v1",
    http_client=OpenAIHttpClient(event_hooks={"request": [_tag_request]}),
)
# An explicit api_key stops the SDK from also sending an ANTHROPIC_AUTH_TOKEN set for Claude Code.
anthropic = AsyncAnthropic(
    api_key=api_key,
    base_url=f"{GATEWAY_URL}/anthropic",
    http_client=AnthropicHttpClient(event_hooks={"request": [_tag_request]}),
)
