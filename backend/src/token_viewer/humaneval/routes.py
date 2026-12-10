"""The routes to the providers: one request in, one attempt record out.

An attempt is "answered" only for an HTTP 200 whose body holds a choice and no
error; everything else is "failed" and is tried again on the next call
(HUMANEVAL.md, section 5; task sheet, step 3).
"""

import time
from pathlib import Path
from typing import Any

import requests
from dotenv import dotenv_values

from token_viewer.humaneval.echo import echo_completion
from token_viewer.humaneval.registry import Experiment
from token_viewer.humaneval.store import now

TIMEOUT_SECONDS = 60
URLS = {
    "nvidia_build": "https://integrate.api.nvidia.com/v1/chat/completions",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
}
KEY_NAMES = {"nvidia_build": "NVIDIA_API_KEY", "openrouter": "OPENROUTER_API_KEY"}


def thinking_fields(experiment: Experiment) -> dict[str, Any]:
    """How each route spells the thinking switch; nothing if unavailable."""
    if experiment.thinking == "unavailable":
        return {}
    enabled = experiment.thinking == "on"
    if experiment.route == "nvidia_build":
        return {"chat_template_kwargs": {"enable_thinking": enabled}}
    if experiment.route == "openrouter":
        return {"reasoning": {"enabled": enabled}}
    return {}


def read_key(route: str, env_file: Path = Path(".env")) -> str:
    """Read the route's key from backend/.env, never from code."""
    key = dotenv_values(env_file).get(KEY_NAMES[route])
    if not key:
        raise RuntimeError(f"{KEY_NAMES[route]} is empty in {env_file}")
    return key


def attempt(
    n: int,
    sent_at: str,
    seconds: float,
    *,
    response: object = None,
    http_status: int | None = None,
    retry_after: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """One attempt record of the exchange format."""
    return {
        "n": n,
        "sent_at": sent_at,
        "http_status": http_status,
        "status": "failed" if error else "answered",
        "retry_after": retry_after,
        "seconds": round(seconds, 3),
        "error": error,
        "response": response,
    }


def send_echo(task: dict[str, Any], n: int) -> dict[str, Any]:
    """The echo: the task's reference solution, nothing sent."""
    sent_at, start = now(), time.monotonic()
    body = echo_completion(task["prompt"], task["canonical_solution"])
    return attempt(n, sent_at, time.monotonic() - start, response=body)


def send_http(route: str, request: dict[str, Any], key: str, n: int) -> dict[str, Any]:
    """POST one request; classify the outcome as answered or failed."""
    sent_at, start = now(), time.monotonic()
    try:
        r = requests.post(
            URLS[route],
            headers={"Authorization": f"Bearer {key}"},
            json=request,
            timeout=TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        # The exception's class only: its text can quote the request.
        reason = f"{type(exc).__name__}: no response"
        return attempt(n, sent_at, time.monotonic() - start, error=reason)

    seconds = time.monotonic() - start
    try:
        body: Any = r.json()
    except ValueError:
        body = r.text
    meta = {
        "response": body,
        "http_status": r.status_code,
        "retry_after": r.headers.get("Retry-After"),
    }
    error: str | None
    if r.status_code == 202:
        error = "HTTP 202: accepted but pending (NVCF), not polled"
    elif r.status_code != 200:
        error = f"HTTP {r.status_code}"
    elif not isinstance(body, dict):
        error = "HTTP 200 without a JSON object"
    elif "error" in body:
        error = "HTTP 200 with an error in the body"
    elif not body.get("choices"):
        error = "HTTP 200 without choices"
    elif "error" in body["choices"][0]:
        error = "HTTP 200 with an error in choices[0]"
    else:
        error = None
    return attempt(n, sent_at, seconds, error=error, **meta)
