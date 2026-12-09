"""Utilities for writing reproducible request debug logs."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiofiles
from fastapi import Request

from common.logger import xlogger
from common.networking import request_tag
from common.tabby_config import config


DEBUG_LOG_DIR = Path("logs/debug")

# Headers that carry credentials
CREDENTIAL_HEADERS = {
    "authorization",
    "cookie",
    "set-cookie",
    "x-admin-key",
    "x-api-key",
}

# Debug logs are meant to be shared, so they also leave out where they came from
SENSITIVE_HEADERS = CREDENTIAL_HEADERS | {"host", "user-agent"}

SENSITIVE_KEYS = {
    "admin_key",
    "api_key",
    "authorization",
    "hf_token",
    "token",
    "x-admin-key",
    "x-api-key",
}


def redact_sensitive_values(value: Any) -> Any:
    """Recursively redact auth-like fields from a JSON-compatible object."""

    if isinstance(value, dict):
        redacted = {}
        for key, item in value.items():
            if key.lower() in SENSITIVE_KEYS:
                redacted[key] = "[REDACTED]"
            else:
                redacted[key] = redact_sensitive_values(item)
        return redacted

    if isinstance(value, list):
        return [redact_sensitive_values(item) for item in value]

    return value


def redact_headers(headers, names=SENSITIVE_HEADERS) -> dict:
    """Return request headers with the values of the named headers removed."""

    return {key: "[REDACTED]" if key.lower() in names else value for key, value in headers.items()}


async def write_chat_completion_request_log(request: Request, body: dict) -> Path | None:
    """Write a /v1/chat/completions request as a JSON debug artifact."""

    timestamp = datetime.now(timezone.utc)
    request_id = getattr(request.state, "id", "unknown")
    filename = f"{timestamp.strftime('%Y%m%dT%H%M%S.%fZ')}_{request_id}.json"
    log_path = DEBUG_LOG_DIR / filename

    payload = {
        "schema": "tabbyapi.chat_completion_request_log.v1",
        "created_at": timestamp.isoformat(),
        "request": {
            "id": "[REDACTED]",
            "method": request.method,
            "url": f"[REDACTED]{request.url.path}",
            "path": request.url.path,
            "query": redact_sensitive_values(dict(request.query_params)),
            "headers": redact_headers(request.headers),
            "body": redact_sensitive_values(body),
        },
    }

    try:
        DEBUG_LOG_DIR.mkdir(parents=True, exist_ok=True)
        async with aiofiles.open(log_path, "w", encoding="utf8") as debug_file:
            await debug_file.write(json.dumps(payload, indent=2, ensure_ascii=False))
            await debug_file.write("\n")
    except Exception as exc:
        xlogger.error(
            "Failed to write chat completion request debug log",
            str(exc),
            details=f"\n{exc}",
        )
        return None

    xlogger.info(f"{request_tag(request)}: wrote request debug log {log_path}")
    return log_path


async def write_chat_completion_prompt_log(request: Request, prompt: str):
    """Write the fully templated prompt next to the JSON request log.

    Saves the exact text that is sent to the tokenizer as a .txt file with
    the same basename as the request's JSON debug log.
    """

    if not config.logging.log_chat_completion_requests:
        return

    json_path = getattr(request.state, "debug_log_path", None)
    if json_path is None:
        return

    prompt_path = json_path.with_suffix(".txt")
    try:
        async with aiofiles.open(prompt_path, "w", encoding="utf8") as prompt_file:
            await prompt_file.write(prompt)
    except Exception as exc:
        xlogger.error(
            "Failed to write chat completion prompt debug log",
            str(exc),
            details=f"\n{exc}",
        )


async def log_chat_completion_request(request: Request):
    """FastAPI dependency to log chat completion request bodies when enabled."""

    if not config.logging.log_chat_completion_requests:
        return

    try:
        body = await request.json()
    except Exception:
        body = {"_invalid_json_body": "[omitted: request body was not valid JSON]"}

    log_path = await write_chat_completion_request_log(request, body)
    if log_path is not None:
        request.state.debug_log_path = log_path
