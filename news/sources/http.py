"""One HTTP call that raises `SourceError` and never prints a secret.

An `httpx` exception renders the full URL, and a URL can carry a key in its
query string. The message here holds the host and path, the status or the
exception type, and nothing else.
"""
from __future__ import annotations

from typing import Mapping, Optional
from urllib.parse import urlsplit

import httpx

from news.sources import HttpStatusError, SourceError

TIMEOUT_S = 20.0
GENERIC_USER_AGENT = "Nemo news-recorder"


def identity() -> str:
    """The SEC contact identity, or an error naming `SEC_EMAIL`.

    Imported on use: the module pulls in edgartools, and a test or a source
    that needs no identity should not pay for it.
    """
    from tools.web_search_server.sec_series import _require_identity

    return _require_identity()


def headers() -> dict:
    """The User-Agent for every host that is not the SEC: it names the tool only.

    A third-party feed keeps what a request tells it. It gets no name and no
    address, and it needs no `SEC_EMAIL` to be asked.
    """
    return {"User-Agent": GENERIC_USER_AGENT}


def sec_headers() -> dict:
    """A User-Agent with a real contact address, which SEC fair access needs.

    Only `edgar_8k` may send this.
    """
    return {"User-Agent": f"{GENERIC_USER_AGENT} ({identity()})"}


def _where(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.hostname}{parts.path}"


def get(url: str, *, params: Optional[Mapping[str, str]] = None,
        headers: Optional[Mapping[str, str]] = None,
        timeout: float = TIMEOUT_S,
        transport: Optional[httpx.BaseTransport] = None) -> bytes:
    """GET `url` and return the body of a 200. Anything else raises."""
    try:
        with httpx.Client(transport=transport, timeout=timeout,
                          follow_redirects=True) as client:
            response = client.get(url, params=params, headers=headers)
    except httpx.HTTPError as exc:
        raise SourceError(f"{_where(url)}: {type(exc).__name__}") from None
    if response.status_code != 200:
        raise HttpStatusError(response.status_code,
                              f"{_where(url)}: HTTP {response.status_code}")
    return response.content
