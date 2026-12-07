import mimetypes
import os
import re
import time
import tomllib
from pathlib import Path
from typing import Any

import httpx2

CLIENT_DIR = Path(__file__).resolve().parents[2]
TEAM_DIR = CLIENT_DIR.parent / "team"  # config.toml and the icon, shared by both starters
CONFIG = tomllib.loads((TEAM_DIR / "config.toml").read_text())
ENV_FILE = CLIENT_DIR / ".env"
_KEY_LINE = re.compile(r"^LANGFUSE_GATEWAY_KEY=(.*)$", re.MULTILINE)


def server_url(config: dict[str, Any]) -> str:
    server = config["settings"]["server"]
    return server if "://" in server else f"http://{server}"


def require_team_name(config: dict[str, Any]) -> None:
    """The server tells teams apart by name alone, so without one every request would fail: stop right away instead."""
    if not str(config.get("team", {}).get("name", "")).strip():
        raise SystemExit("❌ Set your team name in team/config.toml (pick one no other team uses), then start again.")


def _http() -> httpx2.Client:
    return httpx2.Client(timeout=5)


def receive_api_key() -> None:
    """Whenever LANGFUSE_GATEWAY_KEY is missing or empty: asks the hackathon server for your team's gateway key and saves it in .env.

    If the key is already set (in the environment or in .env), this does nothing.
    """
    env = ENV_FILE.read_text() if ENV_FILE.exists() else ""
    in_file = _KEY_LINE.search(env)
    # .env is only loaded once uvicorn starts, so look in the file too.
    if os.environ.get("LANGFUSE_GATEWAY_KEY") or (in_file and in_file[1].strip()):
        return
    require_team_name(CONFIG)
    try:
        with _http() as http:
            res = http.post(f"{server_url(CONFIG)}/api-key", data={"name": CONFIG["team"]["name"]})
        body = res.json() if "json" in res.headers.get("content-type", "") else {}
        if not res.is_success or not body.get("key"):
            raise RuntimeError(body.get("error") or f"HTTP {res.status_code}")
    except Exception as error:  # noqa: BLE001
        print(f"❌ Couldn't get your team key from the hackathon server: {error}. Restart once it's up.")
        return

    os.environ["LANGFUSE_GATEWAY_KEY"] = body["key"]
    line = f"LANGFUSE_GATEWAY_KEY={body['key']}"
    if in_file:
        env = _KEY_LINE.sub(lambda _: line, env)
    else:
        env += ("\n" if env and not env.endswith("\n") else "") + line + "\n"
    ENV_FILE.write_text(env)
    print(f"🔑 Got your team key ({body['keyName']}), saved in .env")


def run_heartbeat(config: dict[str, Any]) -> None:
    """Registers this team now and every 5s; the server drops teams it hasn't heard from in 15s.

    The server knows your team by its name.
    Runs in its own thread, so a solve() that keeps the event loop busy can't make the team look offline.
    """
    server = server_url(config)
    data = {"name": config["team"]["name"]}
    files = None
    if icon_path := config["team"].get("iconPath"):
        icon = TEAM_DIR / icon_path  # an absolute iconPath stays absolute
        files = {"icon": (icon.name, icon.read_bytes(), mimetypes.guess_type(icon)[0] or "image/png")}

    registered: bool | None = None
    with _http() as http:
        while True:
            # A server that is down must not crash the client; we just try again in 5s.
            try:
                res = http.post(f"{server}/heartbeat", data=data, files=files)
                ok = res.is_success
                if not ok:
                    print("Heartbeat error:", res.status_code, res.text)
            except Exception as error:  # noqa: BLE001
                ok = False
                print("Heartbeat error:", error)
            if ok != registered:
                print("✅ Registered with the hackathon server" if ok else "❌ Not registered, retrying")
            registered = ok
            time.sleep(5)
