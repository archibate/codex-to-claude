"""FastAPI app exposing Anthropic Messages API on top of WHAM."""
from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from openai import APIError, AuthenticationError

from .anthropic_types import CountTokensRequest, CountTokensResponse, MessagesRequest
from .auth import get_auth
from .config import Settings
from .from_responses import accumulate_stream
from .stream_bridge import stream_anthropic_events
from .to_responses import translate_request

log = logging.getLogger("codex_to_claude")


def create_app(settings: Settings) -> FastAPI:
    app = FastAPI(title="codex-to-claude", version="0.1.0")
    app.state.settings = settings

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/messages")
    async def messages(request: Request) -> Any:
        body = await request.json()
        try:
            req = MessagesRequest.model_validate(body)
        except Exception as e:
            log.error("Request validation failed: %s", e)
            if settings.verbose:
                # Body may contain user prompts / code — only dumped when
                # the operator explicitly opted in to verbose logging.
                log.error("Body keys=%s", sorted(body.keys()) if isinstance(body, dict) else type(body).__name__)
            raise HTTPException(status_code=400, detail=f"Invalid request: {e}")

        payload, extra_headers, _session_id = translate_request(req, settings)
        if settings.verbose:
            log.info("→ Responses payload\n%s", json.dumps(payload, indent=2, ensure_ascii=False))

        auth = get_auth()
        auth.ensure_valid()

        # WHAM rejects stream=False, so we always stream upstream.
        # If the client wanted SSE, bridge it; otherwise accumulate and reply once.
        def _open_stream():
            client = auth.make_client()
            return client.responses.create(**payload, extra_headers=extra_headers)

        try:
            try:
                stream_cm = _open_stream()
            except AuthenticationError:
                auth.refresh()
                stream_cm = _open_stream()
        except APIError as e:
            log.exception("upstream error")
            raise HTTPException(status_code=getattr(e, "status_code", 502), detail=str(e))

        if req.stream:
            return StreamingResponse(
                stream_anthropic_events(stream_cm, req.model, settings.verbose),
                media_type="text/event-stream",
            )

        try:
            anthropic = accumulate_stream(stream_cm, req.model)
        except APIError as e:
            log.exception("upstream error during accumulation")
            raise HTTPException(status_code=getattr(e, "status_code", 502), detail=str(e))
        return JSONResponse(anthropic.model_dump(exclude_none=True))

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request) -> CountTokensResponse:
        body = await request.json()
        try:
            req = CountTokensRequest.model_validate(body)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid request: {e}")
        # Heuristic: WHAM doesn't expose tokenisation, and Claude Code only uses
        # this to decide context-window margin. Approx 4 chars/token.
        approx_chars = len(json.dumps(body, ensure_ascii=False))
        return CountTokensResponse(input_tokens=max(1, approx_chars // 4))

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        from ._codex_oauth import CLIENT_VER

        auth = get_auth()
        auth.ensure_valid()
        client = auth.make_client()
        raw = client.models.with_raw_response.list(extra_query={"client_version": CLIENT_VER})
        data = json.loads(raw.text)
        out = []
        for m in data.get("models", []):
            slug = m.get("slug")
            if not slug:
                continue
            out.append(
                {
                    "type": "model",
                    "id": slug,
                    "display_name": m.get("display_name") or slug,
                    "created_at": m.get("created_at") or "1970-01-01T00:00:00Z",
                }
            )
        return {"data": out, "has_more": False, "first_id": out[0]["id"] if out else None,
                "last_id": out[-1]["id"] if out else None}

    return app
