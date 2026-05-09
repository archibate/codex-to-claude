"""Process-wide AuthManager singleton + small helpers.

Includes a CodexCliAuthManager that adapts codex CLI's ~/.codex/auth.json
format so this proxy and codex CLI can share a single auth file.
"""
from __future__ import annotations

import base64
import datetime as _dt
import json
import os
from pathlib import Path

from ._codex_oauth import AuthManager

_AUTH: AuthManager | None = None

CODEX_CLI_AUTH_PATH = Path.home() / ".codex" / "auth.json"


def _decode_jwt_exp_ms(access_token: str | None) -> int:
    """Return the access_token JWT's `exp` claim in ms, or 0 if undecodable."""
    if not access_token:
        return 0
    try:
        payload_b64 = access_token.split(".")[1]
        padded = payload_b64 + "=" * (-len(payload_b64) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded))
        exp = payload.get("exp")
        return int(exp) * 1000 if isinstance(exp, (int, float)) else 0
    except Exception:
        return 0


class CodexCliAuthManager(AuthManager):
    """AuthManager that reads/writes codex CLI's ~/.codex/auth.json shape.

    Codex CLI stores auth as:
        {OPENAI_API_KEY, auth_mode, last_refresh,
         tokens: {access_token, refresh_token, id_token, account_id}}

    This proxy's internal shape is:
        {type: "oauth", access, refresh, expires (ms), accountId}

    We translate on every load/save so codex CLI keeps working alongside
    the proxy: shared file, shared rotating refresh_token.
    """

    def _load(self) -> dict:
        try:
            with open(self.path) as f:
                raw = json.load(f)
        except FileNotFoundError:
            return {}

        tokens = raw.get("tokens") or {}
        access_token = tokens.get("access_token")
        refresh_token = tokens.get("refresh_token")
        if not access_token or not refresh_token:
            return {}

        data: dict = {
            "type": "oauth",
            "access": access_token,
            "refresh": refresh_token,
            "expires": _decode_jwt_exp_ms(access_token),
        }
        if account_id := tokens.get("account_id"):
            data["accountId"] = account_id
        return data

    def _save(self) -> None:
        # Read existing file so we preserve OPENAI_API_KEY, auth_mode, id_token.
        existing: dict = {}
        try:
            with open(self.path) as f:
                existing = json.load(f)
        except FileNotFoundError:
            existing = {}

        existing_tokens = existing.get("tokens") or {}
        merged = {
            "OPENAI_API_KEY": existing.get("OPENAI_API_KEY"),
            "auth_mode": existing.get("auth_mode") or "chatgpt",
            "last_refresh": _dt.datetime.now(_dt.timezone.utc).isoformat().replace("+00:00", "Z"),
            "tokens": {
                "access_token": self.data.get("access"),
                "refresh_token": self.data.get("refresh"),
                # id_token is not refreshed by this proxy; preserve whatever codex CLI wrote.
                "id_token": existing_tokens.get("id_token"),
                "account_id": self.data.get("accountId") or existing_tokens.get("account_id"),
            },
        }

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(merged, f, indent=2, ensure_ascii=False)
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass


def is_codex_cli_path(path: Path) -> bool:
    try:
        return path.resolve() == CODEX_CLI_AUTH_PATH.resolve()
    except OSError:
        return path == CODEX_CLI_AUTH_PATH


def make_auth_manager(auth_path: Path) -> AuthManager:
    """Return the right AuthManager subclass for the given path.

    Use this anywhere a non-singleton manager is needed (e.g. cmd_models).
    For the long-lived server singleton, use init_auth().
    """
    if is_codex_cli_path(Path(auth_path)):
        return CodexCliAuthManager(path=auth_path)
    return AuthManager(path=auth_path)


def init_auth(auth_path: Path) -> AuthManager:
    global _AUTH
    _AUTH = make_auth_manager(auth_path)
    return _AUTH


def get_auth() -> AuthManager:
    if _AUTH is None:
        raise RuntimeError("auth not initialised; call init_auth() at startup")
    return _AUTH
