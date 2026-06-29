import requests


class _FakeResp:
    def __init__(self, *, status_code: int, headers: dict[str, str] | None = None, json_data=None) -> None:
        self.status_code = int(status_code)
        self.headers = dict(headers or {})
        self._json_data = json_data if json_data is not None else {}

    def json(self):
        return self._json_data

    def raise_for_status(self) -> None:
        if int(self.status_code) >= 400:
            raise requests.HTTPError(f"{self.status_code} error")


def test_github_client_sleeps_until_reset_on_primary_rate_limit(monkeypatch):
    from state_triage.integrations.github.client import GitHubApiClient

    now = 1000
    reset = now + 10
    sleeps: list[float] = []
    seq = [
        _FakeResp(
            status_code=403,
            headers={
                "X-RateLimit-Limit": "60",
                "X-RateLimit-Remaining": "0",
                "X-RateLimit-Reset": str(reset),
            },
            json_data={"message": "API rate limit exceeded"},
        ),
        _FakeResp(status_code=200, json_data={"ok": True}),
    ]

    def fake_get(*_a, **_kw):
        return seq.pop(0)

    monkeypatch.setattr("state_triage.integrations.github.client.requests.get", fake_get)
    monkeypatch.setattr("state_triage.integrations.github.client.time.time", lambda: now)
    monkeypatch.setattr("state_triage.integrations.github.client.time.sleep", lambda s: sleeps.append(float(s)))

    client = GitHubApiClient(token=None, cache_dir=None, max_retries=3, sleep_on_ratelimit=True, max_sleep_seconds=3600)
    out = client.get_json("https://api.github.com/repos/x/y/actions/runs")
    assert out["ok"] is True
    assert len(sleeps) == 1
    assert sleeps[0] == 12.0  # reset-now + 2s guard


def test_github_client_honors_retry_after_on_secondary_limit(monkeypatch):
    from state_triage.integrations.github.client import GitHubApiClient

    sleeps: list[float] = []
    seq = [
        _FakeResp(
            status_code=403,
            headers={
                "Retry-After": "2",
                "X-RateLimit-Limit": "5000",
                "X-RateLimit-Remaining": "4999",
                "X-RateLimit-Reset": "2000",
            },
            json_data={"message": "You have exceeded a secondary rate limit"},
        ),
        _FakeResp(status_code=200, json_data={"ok": True}),
    ]

    def fake_get(*_a, **_kw):
        return seq.pop(0)

    monkeypatch.setattr("state_triage.integrations.github.client.requests.get", fake_get)
    monkeypatch.setattr("state_triage.integrations.github.client.time.sleep", lambda s: sleeps.append(float(s)))

    client = GitHubApiClient(token=None, cache_dir=None, max_retries=3, sleep_on_ratelimit=True, max_sleep_seconds=3600)
    out = client.get_json("https://api.github.com/repos/x/y/actions/runs")
    assert out["ok"] is True
    assert len(sleeps) == 1
    assert sleeps[0] == 3.0  # Retry-After + 1s guard


def test_github_client_backoff_on_timeout(monkeypatch):
    from state_triage.integrations.github.client import GitHubApiClient

    sleeps: list[float] = []
    state = {"i": 0}

    def fake_get(*_a, **_kw):
        if state["i"] == 0:
            state["i"] += 1
            raise requests.Timeout("timeout")
        return _FakeResp(status_code=200, json_data={"ok": True})

    monkeypatch.setattr("state_triage.integrations.github.client.requests.get", fake_get)
    monkeypatch.setattr("state_triage.integrations.github.client.time.sleep", lambda s: sleeps.append(float(s)))

    client = GitHubApiClient(token=None, cache_dir=None, max_retries=3, sleep_on_ratelimit=True, max_sleep_seconds=3600)
    out = client.get_json("https://api.github.com/repos/x/y/actions/runs")
    assert out["ok"] is True
    assert sleeps and abs(sleeps[0] - 0.6) < 1e-9

