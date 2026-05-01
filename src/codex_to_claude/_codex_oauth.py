"""Vendored from https://github.com/7shi/codex-oauth (MIT).

Local modifications:
  - AuthManager.path defaults to ~/.config/codex-to-claude/auth.json
    (created on first save) instead of ./auth.json.
  - cmd_login() accepts an explicit auth_path argument so the server CLI can
    write tokens to the same configured location.
  - Print messages stripped from auto_refresh paths (server logs separately).
"""
from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path

import httpx
from openai import AuthenticationError, OpenAI

AUTH_URL = "https://auth.openai.com/oauth/authorize"
TOKEN_URL = "https://auth.openai.com/oauth/token"
BASE_URL = "https://chatgpt.com/backend-api/wham"

# Originally the Codex CLI client ID; OpenCode uses the same value.
CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
CLIENT_NAME = "codex-to-claude"
CLIENT_VER = "0.1.0"

SAFETY_MARGIN = 30  # seconds before expiry to trigger refresh

DEFAULT_AUTH_PATH = Path(
    os.environ.get("CODEX_TO_CLAUDE_AUTH_FILE")
    or (Path.home() / ".config" / "codex-to-claude" / "auth.json")
)

__all__ = ["AuthManager", "cmd_login", "extract_account_id", "DEFAULT_AUTH_PATH",
           "BASE_URL", "CLIENT_VER", "CLIENT_NAME"]


def extract_account_id(id_token: str | None, access_token: str | None) -> str | None:
    """Extract account_id from JWT with 3-level fallback."""
    for token in [id_token, access_token]:
        if not token:
            continue
        try:
            payload_b64 = token.split(".")[1]
            payload_b64 += "=" * (-len(payload_b64) % 4)
            payload = json.loads(base64.urlsafe_b64decode(payload_b64))
        except Exception:
            continue
        if aid := payload.get("chatgpt_account_id"):
            return aid
        if aid := payload.get("https://api.openai.com/auth", {}).get("chatgpt_account_id"):
            return aid
        orgs = payload.get("organizations", [])
        if orgs and (aid := orgs[0].get("id")):
            return aid
    return None


class AuthManager:
    def __init__(self, path: str | os.PathLike | None = None, tokens: dict | None = None):
        self.path = Path(path) if path else DEFAULT_AUTH_PATH
        if tokens is not None:
            self._set_data(tokens)
        else:
            self.data = self._load()

    def _load(self) -> dict:
        try:
            with open(self.path) as f:
                return json.load(f)
        except FileNotFoundError:
            return {}

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    def _set_data(self, tokens: dict, fallback_account_id: str | None = None):
        expires_in = tokens.get("expires_in") or 3600
        expires = int(time.time() * 1000) + expires_in * 1000
        id_token = tokens.get("id_token")
        access_token = tokens.get("access_token")
        account_id = extract_account_id(id_token, access_token) or fallback_account_id
        data = {
            "type": "oauth",
            "access": access_token,
            "refresh": tokens.get("refresh_token"),
            "expires": expires,
        }
        if account_id:
            data["accountId"] = account_id
        self.data = data

    def refresh(self):
        resp = httpx.post(
            TOKEN_URL,
            data={
                "grant_type": "refresh_token",
                "refresh_token": self.data["refresh"],
                "client_id": CLIENT_ID,
            },
        )
        if not (200 <= resp.status_code < 300):
            raise RuntimeError(f"Token refresh failed: {resp.status_code} {resp.text}")
        self._set_data(resp.json(), self.data.get("accountId"))
        self._save()

    def ensure_valid(self):
        now_ms = int(time.time() * 1000)
        if (
            not self.data.get("access")
            or self.data.get("expires", 0) < now_ms + SAFETY_MARGIN * 1000
        ):
            if not self.data.get("refresh"):
                raise RuntimeError(
                    f"No valid auth at {self.path}. Run: codex-to-claude login"
                )
            self.refresh()

    def make_client(self) -> OpenAI:
        headers = {"User-Agent": f"{CLIENT_NAME}/{CLIENT_VER}"}
        if account_id := self.data.get("accountId"):
            headers["ChatGPT-Account-Id"] = account_id
        return OpenAI(
            api_key=self.data["access"],
            base_url=BASE_URL,
            default_headers=headers,
        )

    def auto_refresh(self, f, *args, **kwargs):
        """Pre-validate token, call f, retry once on 401."""
        self.ensure_valid()
        try:
            return f(self, *args, **kwargs)
        except AuthenticationError:
            self.refresh()
            return f(self, *args, **kwargs)


def cmd_login(auth_path: Path | None = None) -> None:
    """Run Authorization Code + PKCE flow and persist tokens to auth_path."""
    import datetime
    import hashlib
    import secrets
    import threading
    import webbrowser
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from urllib.parse import parse_qs, urlparse

    from authlib.integrations.httpx_client import OAuth2Client

    SCOPE = "openid profile email offline_access"
    REDIRECT_URI = "http://localhost:1455/auth/callback"

    code_verifier = secrets.token_urlsafe(96)
    digest = hashlib.sha256(code_verifier.encode()).digest()
    code_challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()

    oauth = OAuth2Client(client_id=CLIENT_ID, redirect_uri=REDIRECT_URI, scope=SCOPE)
    auth_url, state = oauth.create_authorization_url(
        AUTH_URL,
        code_challenge=code_challenge,
        code_challenge_method="S256",
        id_token_add_organizations="true",
        codex_cli_simplified_flow="true",
        originator="opencode",
    )

    class CallbackServer(HTTPServer):
        auth_code: str | None = None
        error: str | None = None
        expected_state: str = ""

    class CallbackHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            srv: CallbackServer = self.server  # type: ignore[assignment]
            parsed = urlparse(self.path)
            if parsed.path == "/auth/callback":
                params = parse_qs(parsed.query)
                received_state = params.get("state", [None])[0]
                error = None
                code = None
                if received_state != srv.expected_state:
                    error = "CSRF error: state mismatch"
                elif "error" in params:
                    error = params.get("error_description", ["Unknown error"])[0]
                else:
                    code = params.get("code", [None])[0]
                srv.auth_code = code
                srv.error = error
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                if srv.auth_code:
                    html = "<html><body><h1>Authentication successful</h1><p>You can close this tab.</p></body></html>"
                else:
                    html = f"<html><body><h1>Authentication failed</h1><p>{srv.error}</p></body></html>"
                self.wfile.write(html.encode())
                threading.Thread(target=srv.shutdown).start()
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, *_args, **_kwargs):
            pass

    server = CallbackServer(("localhost", 1455), CallbackHandler)
    server.expected_state = state

    print("Opening browser for authentication...")
    print(f"If the browser does not open, visit:\n\n{auth_url}\n")
    webbrowser.open(auth_url)
    server.serve_forever()

    if server.error:
        raise RuntimeError(f"Authentication error: {server.error}")

    print("Exchanging tokens...")
    token = oauth.fetch_token(TOKEN_URL, code=server.auth_code, code_verifier=code_verifier)

    am = AuthManager(path=auth_path or DEFAULT_AUTH_PATH, tokens=token)
    am._save()

    expires_dt = datetime.datetime.fromtimestamp(am.data["expires"] / 1000).strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    print("\n=== Authentication Info ===")
    print(f"Access token : {(am.data['access'] or '')[:40]}...")
    print(f"Account ID   : {am.data.get('accountId')}")
    print(f"Expiry       : {expires_dt}")
    print(f"Saved to     : {am.path}")
