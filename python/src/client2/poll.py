import asyncio
import time
from collections.abc import Callable, Coroutine
from typing import Any

import httpx2

from client2.heartbeat import server_url


def run_polling(
    config: dict[str, Any],
    answer: Callable[[bytes, str], Coroutine[Any, Any, dict[str, Any]]],
    loop: asyncio.AbstractEventLoop,
) -> None:
    """Fetches drawings from the hackathon server, one at a time, and sends back the answer to each.

    Every request waits on the server until there is a drawing (or ~25s), so nothing has to reach this machine.
    Runs in its own thread; `answer` runs on the app's event loop, where the model clients live.
    """
    server = server_url(config)
    name = config["team"]["name"]
    with httpx2.Client(timeout=60) as http:
        while True:
            # A server that is down must not crash the client; we just try again in 5s.
            try:
                res = http.get(f"{server}/jobs", params={"name": name})
                if res.status_code == 204:  # no drawing yet, ask again
                    continue
                res.raise_for_status()
                request_id = res.headers["x-request-id"]
                result = asyncio.run_coroutine_threadsafe(answer(res.content, request_id), loop).result()
                sent = http.post(f"{server}/answer", json={"name": name, "request_id": request_id, **result})
                if not sent.is_success:
                    print(f"❌ {request_id}: answer not accepted:", sent.status_code, sent.text)
            except Exception as error:  # noqa: BLE001
                print("Can't fetch drawings, retrying:", error)
                time.sleep(5)
