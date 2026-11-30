"""Strip credentials from log lines. Stdlib only."""

from __future__ import annotations

import os
import re

_SECRET_ENV = (
    "SUPABASE_URL",
    "SUPABASE_KEY",
    "THETADATA_API_KEY",
    "DATABENTO_API_KEY",
    "ALPACA_API_KEY_ID",
    "ALPACA_API_SECRET_KEY",
    "ALPACA_API_KEY",
    "ALPACA_SECRET_KEY",
    "ALPACA_API_BASE_URL",
    "APCA_API_KEY_ID",
    "APCA_API_SECRET_KEY",
    "APCA_API_BASE_URL",
    "FRED_API_KEY",
)

_URL = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)
_CREDENTIAL_QUERY = re.compile(
    r"(?i)(?:api[_-]?key|access[_-]?token|secret|token|key)="
)
_LEFTOVER_QUERY = re.compile(
    r"(?i)(?:api[_-]?key|access[_-]?token|secret|token|key)=[^\s'\"<>&]*"
)
_JWT = re.compile(r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")


def _scrub_url(match: re.Match[str]) -> str:
    url = match.group(0)
    host = url.split("://", 1)[-1].split("/", 1)[0]
    if "@" in host or _CREDENTIAL_QUERY.search(url):
        return "[redacted-url]"
    return url


def redact_secrets(text: object) -> str:
    """Replace env secrets, JWTs, and URLs that carry credentials."""
    redacted = str(text)
    # Scrub credential-bearing URLs before substituting env values. Replacing
    # SUPABASE_URL first would split the URL and leave "?apikey=<key>" behind.
    redacted = _JWT.sub("[redacted]", redacted)
    redacted = _URL.sub(_scrub_url, redacted)
    secrets: list[str] = []
    for name in _SECRET_ENV:
        secret = (os.environ.get(name) or "").strip()
        if len(secret) >= 8:
            secrets.append(secret)
    for secret in sorted(set(secrets), key=len, reverse=True):
        redacted = redacted.replace(secret, "[redacted]")
    redacted = _LEFTOVER_QUERY.sub("[redacted]", redacted)
    return redacted
