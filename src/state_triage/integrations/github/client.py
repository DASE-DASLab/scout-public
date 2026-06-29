from __future__ import annotations

import json
import time
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import requests


@dataclass(frozen=True, slots=True)
class GitHubRateLimit:
    limit: int
    remaining: int
    reset_epoch: int


class GitHubApiClient:
    """Tiny GitHub REST client with optional on-disk caching.

    Notes:
    - Tests should mock `requests.get`; this class should not be used directly in unit tests with live network.
    - For public repos, unauthenticated calls work but are heavily rate-limited (typically 60/hr).
    """

    def __init__(
        self,
        *,
        token: str | None = None,
        cache_dir: Path | None = None,
        user_agent: str = "state-triage-lab/0.1",
        max_retries: int = 4,
        timeout_seconds: float = 30.0,
        sleep_on_ratelimit: bool = True,
        max_sleep_seconds: float = 3600.0,
    ) -> None:
        self._token = token
        self._cache_dir = cache_dir
        self._user_agent = user_agent
        self._max_retries = int(max_retries)
        self._timeout = float(timeout_seconds)
        self._sleep_on_ratelimit = bool(sleep_on_ratelimit)
        self._max_sleep_seconds = float(max_sleep_seconds)

    def get_json(self, url: str, *, params: dict[str, Any] | None = None) -> dict[str, Any]:
        cache_path = self._cache_path(url, params=params)
        if cache_path is not None and cache_path.exists():
            return json.loads(cache_path.read_text(encoding="utf-8"))

        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": self._user_agent,
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"

        last_err: Exception | None = None
        last_status: int | None = None
        last_headers: dict[str, str] | None = None
        last_message: str | None = None
        for attempt in range(self._max_retries):
            try:
                resp = requests.get(url, headers=headers, params=params, timeout=self._timeout)
                last_status = int(resp.status_code)
                last_headers = dict(resp.headers)
                last_message = None

                if self._sleep_on_ratelimit and resp.status_code in (403, 429):
                    # GitHub may return 403 for both primary rate limits and "secondary" abuse limits.
                    retry_after = _parse_retry_after(resp.headers)
                    if retry_after is not None:
                        # Honor server guidance when present.
                        time.sleep(max(1.0, min(self._max_sleep_seconds, float(retry_after) + 1.0)))
                        continue

                    rl = _parse_ratelimit(resp.headers)
                    if rl is not None and rl.remaining <= 0:
                        # Sleep until reset (plus small guard). This is usually <= 1 hour.
                        sleep_s = max(1.0, float(rl.reset_epoch - int(time.time()) + 2))
                        time.sleep(min(self._max_sleep_seconds, sleep_s))
                        continue

                    # Secondary rate limits sometimes omit Retry-After. Try to detect them by message.
                    try:
                        payload = resp.json()
                        if isinstance(payload, dict):
                            msg = payload.get("message")
                            if isinstance(msg, str):
                                last_message = msg
                                msg_l = msg.lower()
                                if ("secondary rate limit" in msg_l) or ("abuse detection" in msg_l):
                                    # Cool down aggressively to avoid a burst loop.
                                    time.sleep(min(self._max_sleep_seconds, 5.0 * (2**attempt)))
                                    continue
                    except Exception:
                        # Not JSON, ignore.
                        pass
                if resp.status_code == 403 and self._sleep_on_ratelimit:
                    rl = _parse_ratelimit(resp.headers)
                    # If we are rate-limited, sleep until reset (plus a small guard).
                    if rl is not None and rl.remaining <= 0:
                        sleep_s = max(1.0, float(rl.reset_epoch - int(time.time()) + 2))
                        time.sleep(min(self._max_sleep_seconds, sleep_s))
                        continue
                resp.raise_for_status()
                payload = resp.json()
                if cache_path is not None:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                return payload
            except Exception as e:  # noqa: BLE001 - callers treat as hard failure.
                last_err = e
                # Basic exponential backoff for transient failures.
                time.sleep(0.6 * (2**attempt))
                continue

        extra: list[str] = []
        if last_status is not None:
            extra.append(f"last_status={last_status}")
        if last_headers is not None:
            rl = _parse_ratelimit(last_headers)
            if rl is not None:
                extra.append(f"ratelimit_remaining={rl.remaining}")
                extra.append(f"ratelimit_reset={rl.reset_epoch}")
            ra = last_headers.get("Retry-After")
            if ra:
                extra.append(f"retry_after={ra}")
        if last_message:
            extra.append(f"message={last_message!r}")
        suffix = f" ({', '.join(extra)})" if extra else ""
        raise RuntimeError(f"GitHub API request failed after retries: {url}{suffix}") from last_err

    def _cache_path(self, url: str, *, params: dict[str, Any] | None) -> Path | None:
        if self._cache_dir is None:
            return None
        key = {"url": str(url), "params": params or {}}
        digest = sha256(json.dumps(key, sort_keys=True).encode("utf-8")).hexdigest()[:24]
        return self._cache_dir / f"{digest}.json"


def _parse_ratelimit(headers: dict[str, str]) -> GitHubRateLimit | None:
    try:
        limit = int(headers.get("X-RateLimit-Limit", "0"))
        remaining = int(headers.get("X-RateLimit-Remaining", "0"))
        reset_epoch = int(headers.get("X-RateLimit-Reset", "0"))
        if limit <= 0:
            return None
        return GitHubRateLimit(limit=limit, remaining=remaining, reset_epoch=reset_epoch)
    except Exception:
        return None


def _parse_retry_after(headers: dict[str, str]) -> int | None:
    ra = headers.get("Retry-After")
    if not ra:
        return None
    try:
        v = int(str(ra).strip())
        return v if v > 0 else None
    except Exception:
        return None
