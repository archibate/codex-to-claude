"""Process-wide AuthManager singleton + small helpers."""
from __future__ import annotations

from pathlib import Path

from ._codex_oauth import AuthManager

_AUTH: AuthManager | None = None


def init_auth(auth_path: Path) -> AuthManager:
    global _AUTH
    _AUTH = AuthManager(path=auth_path)
    return _AUTH


def get_auth() -> AuthManager:
    if _AUTH is None:
        raise RuntimeError("auth not initialised; call init_auth() at startup")
    return _AUTH
