"""Read a running, OpenAI-compatible vLLM server: its models, its Prometheus `/metrics`,
and one timed completion. Standard library only, so the package stays dependency-free.

Safety, mirroring gpu-guard:
- redirects are never followed, so an API key can't be forwarded to another host;
- the API key is redacted from any error text (servers sometimes echo it back);
- responses are size-capped and every call has a short timeout.

`check` and `probe` only ever talk to the one server the user points `--url` at; nothing is
sent anywhere else.
"""

import json
import math
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Optional

MAX_BODY = 1 << 20  # 1 MiB cap on any response we read
DEFAULT_TIMEOUT = 15.0


def _safe_int(v):
    """int(v) or None — a server returning a non-numeric or non-finite field must not crash the tool."""
    try:
        if isinstance(v, float) and not math.isfinite(v):
            return None
        return int(v)
    except (TypeError, ValueError, OverflowError):
        return None


class ServerError(RuntimeError):
    """A request to the server failed (network, HTTP status, or bad JSON)."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    # Returning None makes urllib raise on a 3xx instead of following it, so an Authorization
    # header is never replayed to a redirect target on another host.
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        return None


@dataclass
class ModelInfo:
    id: str
    max_model_len: Optional[int] = None


@dataclass
class Metric:
    name: str
    labels: dict
    value: float


# A Prometheus sample line: `name{label="v",...} 1.23` (the label set is optional).
# `name{labels} value` with an optional trailing timestamp (Prometheus allows `value timestamp`).
_SAMPLE = re.compile(r'^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?P<labels>\{[^}]*\})?\s+(?P<value>[^\s]+)(?:\s+\S+)?\s*$')
_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')


def parse_prometheus(text: str) -> list:
    """Parse Prometheus text-exposition into a list of Metric. Comments and blanks are skipped;
    `info` metrics (e.g. vLLM's cache config) carry their data in the labels, so labels are kept."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _SAMPLE.match(line)
        if not m:
            continue
        labels = {}
        if m.group("labels"):
            for k, v in _LABEL.findall(m.group("labels")):
                labels[k] = v.replace('\\"', '"').replace("\\\\", "\\").replace("\\n", "\n")
        try:
            value = float(m.group("value"))
        except ValueError:
            continue
        out.append(Metric(m.group("name"), labels, value))
    return out


class ServerClient:
    """Minimal client for an OpenAI-compatible server (vLLM's `/v1/...` plus its `/metrics`)."""

    def __init__(self, base_url: str, api_key: Optional[str] = None, timeout: float = DEFAULT_TIMEOUT):
        # Accept either the root (http://host:8000) or the OpenAI base (.../v1); normalise to the root.
        self.root = base_url.rstrip("/")
        if self.root.endswith("/v1"):
            self.root = self.root[: -len("/v1")]
        # A newline in the key would make urllib raise an error that echoes the header value; reject
        # it up front, without ever putting the key in the message.
        if api_key and not api_key.isprintable():
            raise ValueError("api_key contains non-printable characters (e.g. a stray newline)")
        self.api_key = api_key
        self.timeout = timeout
        self._opener = urllib.request.build_opener(_NoRedirect)

    def _redact(self, text: str) -> str:
        if not self.api_key:
            return text
        text = text.replace(self.api_key, "[redacted]")
        # Also drop a trailing fragment that is a prefix of the key, in case a read or truncation
        # boundary split it — so no usable key prefix survives into an error message.
        k = self.api_key
        for n in range(len(k) - 1, 7, -1):
            if text.endswith(k[:n]):
                return text[:-n] + "[redacted]"
        return text

    def _request(self, path: str, body: Optional[dict] = None, timeout: Optional[float] = None):
        url = self.root + path
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
        try:
            with self._opener.open(req, timeout=timeout or self.timeout) as r:
                raw = r.read(MAX_BODY)
                return r.headers.get_content_type(), raw
        except urllib.error.HTTPError as e:
            # Read enough to catch a key that straddles a truncation boundary, redact, THEN shorten.
            detail = self._redact(e.read(MAX_BODY).decode("utf-8", "replace")).strip()[:300]
            raise ServerError(f"{path}: HTTP {e.code}{': ' + detail if detail else ''}") from None
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise ServerError(f"{path}: {self._redact(str(e))}") from None

    def _json(self, path: str, body: Optional[dict] = None, timeout: Optional[float] = None) -> dict:
        _ctype, raw = self._request(path, body, timeout)
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            raise ServerError(f"{path}: the server did not return JSON") from None
        if not isinstance(obj, dict):
            raise ServerError(f"{path}: expected a JSON object from the server")
        return obj

    def models(self) -> list:
        """GET /v1/models -> the models the server serves (id and, when exposed, max_model_len)."""
        raw = self._json("/v1/models").get("data")
        data = raw if isinstance(raw, list) else []
        return [ModelInfo(id=m.get("id", ""), max_model_len=_safe_int(m.get("max_model_len")))
                for m in data if isinstance(m, dict)]

    def metrics(self) -> list:
        """GET /metrics -> parsed Prometheus samples (empty list if the server exposes none)."""
        ctype, raw = self._request("/metrics")
        return parse_prometheus(raw.decode("utf-8", "replace"))

    def timed_completion(self, model: str, prompt: str, max_tokens: int) -> tuple:
        """POST /v1/chat/completions once, deterministically; return (completion_tokens, seconds).

        A model that has fallen back to the CPU still answers, just many times slower — so the
        measurement is speed, not liveness."""
        body = {"model": model, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens, "temperature": 0, "stream": False}
        start = time.monotonic()
        data = self._json("/v1/chat/completions", body, timeout=self.timeout)
        seconds = time.monotonic() - start
        usage = data.get("usage")
        tokens = (_safe_int(usage.get("completion_tokens")) or 0) if isinstance(usage, dict) else 0
        return tokens, seconds
