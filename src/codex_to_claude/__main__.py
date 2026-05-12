"""CLI: codex-to-claude {login|serve|models}."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import uvicorn

from ._codex_oauth import CLIENT_VER, DEFAULT_AUTH_PATH, cmd_login
from .auth import init_auth, is_codex_cli_path, make_auth_manager
from .config import (
    DEFAULT_MODEL_MAP,
    DEFAULT_REASONING_BUCKETS,
    Settings,
    parse_buckets,
    parse_model_map,
)
from .server import create_app


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="codex-to-claude",
        description="Anthropic Messages API → ChatGPT WHAM Responses API.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    login = sub.add_parser("login", help="Run OAuth login and save tokens.")
    login.add_argument(
        "--auth-file",
        type=Path,
        default=DEFAULT_AUTH_PATH,
        help=f"Where to save tokens (default: {DEFAULT_AUTH_PATH}).",
    )

    serve = sub.add_parser("serve", help="Start the proxy server.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=48065)
    serve.add_argument("--auth-file", type=Path, default=DEFAULT_AUTH_PATH)
    serve.add_argument(
        "--default-model",
        default="gpt-5.5",
        help="WHAM slug to use when an incoming model name doesn't match the map.",
    )
    serve.add_argument(
        "--model-map",
        default=None,
        help='Comma-separated prefix=slug pairs, e.g. "claude-opus=gpt-5.2,claude-haiku=gpt-5.1-codex-mini".',
    )
    serve.add_argument(
        "--reasoning-buckets",
        default=None,
        help='Comma-separated tier:budget pairs, e.g. "low:4096,medium:16384".',
    )
    serve.add_argument("--verbose", action="store_true")

    models = sub.add_parser("models", help="List WHAM models.")
    models.add_argument("--auth-file", type=Path, default=DEFAULT_AUTH_PATH)

    return p


def cmd_models(auth_file: Path) -> int:
    auth = make_auth_manager(auth_file)
    auth.ensure_valid()
    client = auth.make_client()
    raw = client.models.with_raw_response.list(extra_query={"client_version": CLIENT_VER})
    data = json.loads(raw.text)
    for m in data.get("models", []):
        print(m.get("slug"))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    settings = Settings(
        host=args.host,
        port=args.port,
        auth_file=args.auth_file,
        default_model=args.default_model,
        model_map=parse_model_map(args.model_map) if args.model_map else dict(DEFAULT_MODEL_MAP),
        reasoning_buckets=parse_buckets(args.reasoning_buckets)
        if args.reasoning_buckets
        else dict(DEFAULT_REASONING_BUCKETS),
        verbose=args.verbose,
    )

    logging.basicConfig(
        level=logging.INFO if settings.verbose else logging.WARNING,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    auth = init_auth(settings.auth_file)
    if not auth.data.get("refresh"):
        print(
            f"No auth at {settings.auth_file}. Run: codex-to-claude login",
            file=sys.stderr,
        )
        return 1

    print(f"codex-to-claude listening on http://{settings.host}:{settings.port}")
    print(f"  auth file:     {settings.auth_file}")
    print(f"  default model: {settings.default_model}")
    print(f"  model map:     {settings.model_map}")
    print()
    print("Point Claude Code at this server:")
    print(f"  ANTHROPIC_BASE_URL=http://{settings.host}:{settings.port} \\")
    print("  ANTHROPIC_AUTH_TOKEN=dummy \\")
    print("  claude")
    print()

    app = create_app(settings)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "login":
        if is_codex_cli_path(args.auth_file):
            print(
                f"Refusing to overwrite codex CLI's auth file at {args.auth_file}.\n"
                "Use codex CLI's own login (`codex login`) to refresh those tokens,\n"
                "or pass --auth-file with a different path to mint a separate token store.",
                file=sys.stderr,
            )
            return 1
        cmd_login(auth_path=args.auth_file)
        return 0
    if args.command == "models":
        return cmd_models(args.auth_file)
    if args.command == "serve":
        return cmd_serve(args)
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
