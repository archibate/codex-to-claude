"""Translate a Responses API result into an Anthropic MessageResponse.

WHAM forces stream=True upstream, so the proxy always consumes a stream. We
provide two converters: `translate_response` for an already-assembled
Responses object (used by tests), and `accumulate_stream` for the live path
that walks the SSE stream and builds the same MessageResponse.
"""
from __future__ import annotations

import json
import uuid
from typing import Any

from .anthropic_types import (
    ContentBlock,
    MessageResponse,
    StopReason,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
    Usage,
)


def _stop_reason(response: Any, has_tool_use: bool) -> StopReason:
    """Map Responses status / incomplete_details to an Anthropic stop_reason."""
    if has_tool_use:
        return "tool_use"
    incomplete = getattr(response, "incomplete_details", None)
    if incomplete:
        reason = getattr(incomplete, "reason", None) or (
            incomplete.get("reason") if isinstance(incomplete, dict) else None
        )
        if reason == "max_output_tokens":
            return "max_tokens"
    return "end_turn"


def _usage(response: Any) -> Usage:
    u = getattr(response, "usage", None)
    if u is None:
        return Usage()

    def g(name: str) -> int:
        v = getattr(u, name, None)
        if v is None and isinstance(u, dict):
            v = u.get(name)
        return int(v or 0)

    cached = 0
    in_details = getattr(u, "input_tokens_details", None)
    if in_details is not None:
        cached = int(getattr(in_details, "cached_tokens", 0) or 0)

    return Usage(
        input_tokens=g("input_tokens"),
        output_tokens=g("output_tokens"),
        cache_read_input_tokens=cached,
    )


def _summary_text(item: Any) -> str:
    """A reasoning item carries a list of summary parts; concatenate them."""
    summary = getattr(item, "summary", None) or []
    parts: list[str] = []
    for p in summary:
        text = getattr(p, "text", None) or (p.get("text") if isinstance(p, dict) else None)
        if text:
            parts.append(text)
    return "\n".join(parts)


def translate_response(response: Any, request_model: str) -> MessageResponse:
    blocks: list[ContentBlock] = []
    has_tool_use = False

    for item in getattr(response, "output", []) or []:
        item_type = getattr(item, "type", None)

        if item_type == "message":
            for c in getattr(item, "content", []) or []:
                ctype = getattr(c, "type", None)
                if ctype == "output_text":
                    text = getattr(c, "text", "") or ""
                    if text:
                        blocks.append(TextBlock(text=text))
                # refusals come through as output_refusal — surface as text for now
                elif ctype == "refusal":
                    refusal = getattr(c, "refusal", "") or ""
                    if refusal:
                        blocks.append(TextBlock(text=f"[refusal] {refusal}"))

        elif item_type == "function_call":
            has_tool_use = True
            args_raw = getattr(item, "arguments", "") or "{}"
            try:
                args = json.loads(args_raw) if args_raw else {}
            except json.JSONDecodeError:
                args = {"_raw": args_raw}
            blocks.append(
                ToolUseBlock(
                    id=getattr(item, "call_id", "") or getattr(item, "id", "") or "",
                    name=getattr(item, "name", "") or "",
                    input=args,
                )
            )

        elif item_type == "reasoning":
            text = _summary_text(item)
            signature = getattr(item, "encrypted_content", None)
            if text or signature:
                blocks.append(ThinkingBlock(thinking=text or "", signature=signature))

    return MessageResponse(
        id=getattr(response, "id", "") or "",
        model=request_model,
        content=blocks,
        stop_reason=_stop_reason(response, has_tool_use),
        usage=_usage(response),
    )


def accumulate_stream(stream_obj: Any, request_model: str) -> MessageResponse:
    """Walk a Responses SSE stream and assemble a single MessageResponse.

    Used when the Anthropic client asked for stream=False but WHAM only
    serves SSE. We accumulate text/tool_use/thinking blocks from the events.
    """
    msg_id = ""
    text_buffers: dict[int, list[str]] = {}      # output_index -> text chunks
    tool_calls: dict[int, dict[str, Any]] = {}   # output_index -> {id, name, args_buf}
    thinking: dict[int, dict[str, Any]] = {}     # output_index -> {summary, signature}
    item_order: list[tuple[int, str]] = []       # (output_index, kind)
    has_tool_use = False
    stop_reason: StopReason = "end_turn"
    usage = Usage()

    with stream_obj as stream:
        for event in stream:
            etype = getattr(event, "type", "") or ""

            if etype == "response.created":
                response = getattr(event, "response", None)
                if response is not None:
                    msg_id = getattr(response, "id", "") or msg_id

            elif etype == "response.output_item.added":
                item = getattr(event, "item", None)
                output_index = getattr(event, "output_index", 0) or 0
                itype = getattr(item, "type", "") if item else ""
                if itype == "function_call":
                    has_tool_use = True
                    tool_calls[output_index] = {
                        "id": getattr(item, "call_id", "") or "",
                        "name": getattr(item, "name", "") or "",
                        "args_buf": [],
                    }
                    item_order.append((output_index, "tool_use"))
                elif itype == "reasoning":
                    thinking[output_index] = {"summary": [], "signature": None}
                    item_order.append((output_index, "thinking"))

            elif etype == "response.content_part.added":
                part = getattr(event, "part", None)
                if getattr(part, "type", "") == "output_text":
                    output_index = getattr(event, "output_index", 0) or 0
                    text_buffers.setdefault(output_index, [])
                    item_order.append((output_index, "text"))

            elif etype == "response.output_text.delta":
                output_index = getattr(event, "output_index", 0) or 0
                text_buffers.setdefault(output_index, []).append(getattr(event, "delta", "") or "")

            elif etype == "response.function_call_arguments.delta":
                output_index = getattr(event, "output_index", 0) or 0
                if output_index in tool_calls:
                    tool_calls[output_index]["args_buf"].append(getattr(event, "delta", "") or "")

            elif etype == "response.reasoning_summary_text.delta":
                output_index = getattr(event, "output_index", 0) or 0
                if output_index in thinking:
                    thinking[output_index]["summary"].append(getattr(event, "delta", "") or "")

            elif etype == "response.output_item.done":
                output_index = getattr(event, "output_index", 0) or 0
                item = getattr(event, "item", None)
                if output_index in thinking and item is not None:
                    sig = getattr(item, "encrypted_content", None)
                    if sig:
                        thinking[output_index]["signature"] = sig

            elif etype == "response.completed":
                response = getattr(event, "response", None)
                if response is not None:
                    incomplete = getattr(response, "incomplete_details", None)
                    if incomplete:
                        reason = getattr(incomplete, "reason", None) or (
                            incomplete.get("reason") if isinstance(incomplete, dict) else None
                        )
                        if reason == "max_output_tokens":
                            stop_reason = "max_tokens"
                    usage = _usage(response)

    if has_tool_use:
        stop_reason = "tool_use"

    blocks: list[ContentBlock] = []
    seen: set[tuple[int, str]] = set()
    for output_index, kind in item_order:
        key = (output_index, kind)
        if key in seen:
            continue
        seen.add(key)
        if kind == "text":
            text = "".join(text_buffers.get(output_index, []))
            if text:
                blocks.append(TextBlock(text=text))
        elif kind == "tool_use":
            tc = tool_calls.get(output_index)
            if not tc:
                continue
            args_raw = "".join(tc["args_buf"]) or "{}"
            try:
                args = json.loads(args_raw) if args_raw else {}
            except json.JSONDecodeError:
                args = {"_raw": args_raw}
            blocks.append(ToolUseBlock(id=tc["id"], name=tc["name"], input=args))
        elif kind == "thinking":
            t = thinking.get(output_index)
            if not t:
                continue
            text = "".join(t["summary"])
            if text or t["signature"]:
                blocks.append(ThinkingBlock(thinking=text or "", signature=t["signature"]))

    return MessageResponse(
        id=msg_id or f"msg_{uuid.uuid4().hex[:24]}",
        model=request_model,
        content=blocks,
        stop_reason=stop_reason,
        usage=usage,
    )
