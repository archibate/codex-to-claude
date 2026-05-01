"""HTTP-level smoke tests against the FastAPI app (no live WHAM call)."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from codex_to_claude.auth import init_auth
from codex_to_claude.config import Settings
from codex_to_claude.server import create_app


@pytest.fixture
def client():
    init_auth(Path("/tmp/codex-to-claude-nonexistent.json"))
    return TestClient(create_app(Settings()))


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_count_tokens_returns_positive(client):
    r = client.post(
        "/v1/messages/count_tokens",
        json={
            "model": "claude-sonnet-4-6",
            "messages": [{"role": "user", "content": "hello world"}],
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["input_tokens"] > 0


def test_messages_rejects_invalid_body(client):
    r = client.post("/v1/messages", json={"model": "claude-sonnet-4-6"})
    assert r.status_code == 400
