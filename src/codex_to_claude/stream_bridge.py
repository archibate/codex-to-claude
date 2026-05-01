"""Translate Responses API SSE events into Anthropic Messages SSE events.

Anthropic event sequence per request:
  message_start
    content_block_start (index=0)
    content_block_delta * N
    content_block_stop
    content_block_start (index=1)
    ...
  message_delta (with stop_reason, usage)
  message_stop

We accumulate one Anthropic content block per Responses output item, keyed by
the item's index in `output[]`. We open the block on `output_item.added` and
close it on `output_item.done`.
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Any, AsyncGenerator

log = logging.getLogger("codex_to_claude.stream")


def _sse(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


def _msg_id() -> str:
    return f"msg_{uuid.uuid4().hex[:24]}"


async def stream_anthropic_events(
    stream_obj: Any, model: str, verbose: bool = False
) -> AsyncGenerator[bytes, None]:
    """Consume an openai Responses stream and yield Anthropic SSE bytes.

    `stream_obj` is whatever client.responses.create(stream=True) returned —
    in openai SDK 2.x this is a Stream object with a sync __iter__.
    We pump it from a thread so we don't block the event loop.
    """
    msg_id = _msg_id()

    # Maps Responses output_index -> our Anthropic content_block index.
    # (They happen to coincide today, but we don't rely on it.)
    item_index_map: dict[int, int] = {}
    item_kind: dict[int, str] = {}  # "text" | "tool_use" | "thinking"
    next_block_index = 0

    started = False
    final_stop_reason = "end_turn"
    final_usage = {"input_tokens": 0, "output_tokens": 0}

    queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=256)
    SENTINEL = object()

    def _pump() -> None:
        try:
            with stream_obj as stream:
                for event in stream:
                    queue.put_nowait(event)
        except Exception as e:  # noqa: BLE001
            queue.put_nowait(e)
        finally:
            queue.put_nowait(SENTINEL)

    pump_task = asyncio.create_task(asyncio.to_thread(_pump))

    try:
        while True:
            event = await queue.get()
            if event is SENTINEL:
                break
            if isinstance(event, Exception):
                log.exception("upstream stream error", exc_info=event)
                yield _sse("error", {"type": "error", "error": {"type": "api_error", "message": str(event)}})
                break

            etype = getattr(event, "type", "") or ""
            if verbose:
                log.info("← %s", etype)

            if etype == "response.created":
                if not started:
                    yield _sse(
                        "message_start",
                        {
                            "type": "message_start",
                            "message": {
                                "id": msg_id,
                                "type": "message",
                                "role": "assistant",
                                "model": model,
                                "content": [],
                                "stop_reason": None,
                                "stop_sequence": None,
                                "usage": {"input_tokens": 0, "output_tokens": 0},
                            },
                        },
                    )
                    started = True

            elif etype == "response.output_item.added":
                item = getattr(event, "item", None)
                output_index = getattr(event, "output_index", 0) or 0
                itype = getattr(item, "type", "") if item else ""

                if itype == "message":
                    # The actual text block_start happens on content_part.added.
                    continue

                if itype == "function_call":
                    block_index = next_block_index
                    next_block_index += 1
                    item_index_map[output_index] = block_index
                    item_kind[output_index] = "tool_use"
                    yield _sse(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": block_index,
                            "content_block": {
                                "type": "tool_use",
                                "id": getattr(item, "call_id", "") or "",
                                "name": getattr(item, "name", "") or "",
                                "input": {},
                            },
                        },
                    )
                    final_stop_reason = "tool_use"

                elif itype == "reasoning":
                    block_index = next_block_index
                    next_block_index += 1
                    item_index_map[output_index] = block_index
                    item_kind[output_index] = "thinking"
                    yield _sse(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": block_index,
                            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                        },
                    )

            elif etype == "response.content_part.added":
                # A text part inside a `message` item — open a text block.
                part = getattr(event, "part", None)
                if getattr(part, "type", "") == "output_text":
                    output_index = getattr(event, "output_index", 0) or 0
                    block_index = next_block_index
                    next_block_index += 1
                    item_index_map[output_index] = block_index
                    item_kind[output_index] = "text"
                    yield _sse(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": block_index,
                            "content_block": {"type": "text", "text": ""},
                        },
                    )

            elif etype == "response.output_text.delta":
                output_index = getattr(event, "output_index", 0) or 0
                block_index = item_index_map.get(output_index)
                if block_index is None:
                    continue
                delta_text = getattr(event, "delta", "") or ""
                yield _sse(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": block_index,
                        "delta": {"type": "text_delta", "text": delta_text},
                    },
                )

            elif etype == "response.function_call_arguments.delta":
                output_index = getattr(event, "output_index", 0) or 0
                block_index = item_index_map.get(output_index)
                if block_index is None:
                    continue
                delta_text = getattr(event, "delta", "") or ""
                yield _sse(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": block_index,
                        "delta": {"type": "input_json_delta", "partial_json": delta_text},
                    },
                )

            elif etype == "response.reasoning_summary_text.delta":
                output_index = getattr(event, "output_index", 0) or 0
                block_index = item_index_map.get(output_index)
                if block_index is None:
                    continue
                delta_text = getattr(event, "delta", "") or ""
                yield _sse(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": block_index,
                        "delta": {"type": "thinking_delta", "thinking": delta_text},
                    },
                )

            elif etype == "response.content_part.done":
                # Close text block when its content part is done.
                output_index = getattr(event, "output_index", 0) or 0
                kind = item_kind.get(output_index)
                if kind != "text":
                    continue
                block_index = item_index_map.pop(output_index, None)
                item_kind.pop(output_index, None)
                if block_index is not None:
                    yield _sse(
                        "content_block_stop",
                        {"type": "content_block_stop", "index": block_index},
                    )

            elif etype == "response.output_item.done":
                # Close tool_use / thinking blocks (text was already closed by content_part.done).
                output_index = getattr(event, "output_index", 0) or 0
                kind = item_kind.get(output_index)
                if kind not in ("tool_use", "thinking"):
                    continue
                block_index = item_index_map.pop(output_index, None)
                item_kind.pop(output_index, None)
                if block_index is None:
                    continue

                # For thinking: emit a final signature if encrypted_content present.
                if kind == "thinking":
                    item = getattr(event, "item", None)
                    sig = getattr(item, "encrypted_content", None) if item else None
                    if sig:
                        yield _sse(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": block_index,
                                "delta": {"type": "signature_delta", "signature": sig},
                            },
                        )

                yield _sse(
                    "content_block_stop",
                    {"type": "content_block_stop", "index": block_index},
                )

            elif etype == "response.completed":
                response = getattr(event, "response", None)
                if response is not None:
                    incomplete = getattr(response, "incomplete_details", None)
                    if incomplete:
                        reason = getattr(incomplete, "reason", None) or (
                            incomplete.get("reason") if isinstance(incomplete, dict) else None
                        )
                        if reason == "max_output_tokens":
                            final_stop_reason = "max_tokens"
                    u = getattr(response, "usage", None)
                    if u is not None:
                        final_usage["input_tokens"] = int(getattr(u, "input_tokens", 0) or 0)
                        final_usage["output_tokens"] = int(getattr(u, "output_tokens", 0) or 0)

            elif etype == "response.failed" or etype == "error":
                err = getattr(event, "error", None) or getattr(event, "response", None)
                msg = str(err) if err else "upstream failed"
                yield _sse("error", {"type": "error", "error": {"type": "api_error", "message": msg}})
                break

        # Tail: close any blocks the upstream forgot, then send message_delta + stop.
        for output_index, block_index in list(item_index_map.items()):
            yield _sse(
                "content_block_stop",
                {"type": "content_block_stop", "index": block_index},
            )
            item_index_map.pop(output_index, None)

        if started:
            yield _sse(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": final_stop_reason, "stop_sequence": None},
                    "usage": final_usage,
                },
            )
            yield _sse("message_stop", {"type": "message_stop"})
    finally:
        if not pump_task.done():
            pump_task.cancel()
            try:
                await pump_task
            except (asyncio.CancelledError, Exception):
                pass
