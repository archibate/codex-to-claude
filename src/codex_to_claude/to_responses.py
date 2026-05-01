"""Translate an Anthropic MessagesRequest into kwargs for client.responses.create()."""
from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any

from .anthropic_types import (
    ImageBlock,
    Message,
    MessagesRequest,
    RedactedThinkingBlock,
    TextBlock,
    ThinkingBlock,
    ThinkingConfigAdaptive,
    ThinkingConfigEnabled,
    ToolResultBlock,
    ToolUseBlock,
)
from .config import Settings, bucket_effort, map_model


def _join_system(system: str | list[TextBlock] | None) -> str:
    if system is None:
        return ""
    if isinstance(system, str):
        return system
    return "\n\n".join(b.text for b in system if b.text)


def _image_url_from_block(block: ImageBlock) -> str:
    src = block.source
    if src.type == "url":
        return src.url
    return f"data:{src.media_type};base64,{src.data}"


def _tool_result_to_text(block: ToolResultBlock) -> str:
    """Flatten a ToolResultBlock's content into a single string for function_call_output."""
    c = block.content
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    parts: list[str] = []
    for item in c:
        if not isinstance(item, dict):
            parts.append(str(item))
            continue
        t = item.get("type")
        if t == "text":
            parts.append(str(item.get("text", "")))
        elif t == "image":
            # Responses function_call_output is text-only; note the image presence.
            parts.append("[image attached in tool result was dropped]")
        else:
            parts.append(json.dumps(item, ensure_ascii=False))
    return "\n".join(parts)


def _convert_message(msg: Message) -> list[dict[str, Any]]:
    """A single Anthropic message can become multiple Responses input items
    (e.g. an assistant turn with text + tool_use produces a message + function_call)."""
    out: list[dict[str, Any]] = []

    if isinstance(msg.content, str):
        out.append(
            {
                "role": msg.role,
                "content": [
                    {
                        "type": "input_text" if msg.role == "user" else "output_text",
                        "text": msg.content,
                    }
                ],
            }
        )
        return out

    text_parts: list[dict[str, Any]] = []
    pending_assistant_text: list[str] = []

    for block in msg.content:
        if isinstance(block, TextBlock):
            if msg.role == "user":
                text_parts.append({"type": "input_text", "text": block.text})
            else:
                pending_assistant_text.append(block.text)

        elif isinstance(block, ImageBlock):
            text_parts.append(
                {"type": "input_image", "image_url": _image_url_from_block(block)}
            )

        elif isinstance(block, ToolUseBlock):
            # Flush any pending assistant text first so ordering is preserved.
            if pending_assistant_text:
                out.append(
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "output_text", "text": "\n".join(pending_assistant_text)}
                        ],
                    }
                )
                pending_assistant_text = []
            out.append(
                {
                    "type": "function_call",
                    "call_id": block.id,
                    "name": block.name,
                    "arguments": json.dumps(block.input, ensure_ascii=False),
                }
            )

        elif isinstance(block, ToolResultBlock):
            # Anthropic puts tool_results inside a user message; in Responses
            # they're top-level function_call_output items.
            out.append(
                {
                    "type": "function_call_output",
                    "call_id": block.tool_use_id,
                    "output": _tool_result_to_text(block),
                }
            )

        elif isinstance(block, ThinkingBlock):
            # Echo a prior reasoning item back so WHAM can resume context.
            # Anthropic's `signature` carries WHAM's encrypted_content blob.
            item: dict[str, Any] = {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": block.thinking}],
            }
            if block.signature:
                item["encrypted_content"] = block.signature
            out.append(item)

        elif isinstance(block, RedactedThinkingBlock):
            out.append({"type": "reasoning", "encrypted_content": block.data, "summary": []})

    # Flush trailing message-style content.
    if text_parts:
        out.append({"role": msg.role, "content": text_parts})
    if pending_assistant_text:
        out.append(
            {
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "\n".join(pending_assistant_text)}
                ],
            }
        )
    return out


def _convert_tools(tools: list) -> list[dict[str, Any]]:
    out = []
    for t in tools:
        if not t.name:
            continue
        out.append(
            {
                "type": "function",
                "name": t.name,
                "description": t.description or "",
                "parameters": t.input_schema or {"type": "object"},
            }
        )
    return out


def _convert_tool_choice(tc) -> Any:
    if tc is None:
        return "auto"
    if tc.type == "auto":
        return "auto"
    if tc.type == "any":
        return "required"
    if tc.type == "none":
        return "none"
    if tc.type == "tool" and tc.name:
        return {"type": "function", "name": tc.name}
    return "auto"


def _session_key(instructions: str, messages: list[Message]) -> str:
    """Derive a stable UUID per logical conversation so WHAM's prompt cache hits
    across multi-turn requests. Hash (instructions, first user message)."""
    first_user_text = ""
    for m in messages:
        if m.role != "user":
            continue
        if isinstance(m.content, str):
            first_user_text = m.content
        else:
            for b in m.content:
                if isinstance(b, TextBlock):
                    first_user_text = b.text
                    break
        break
    seed = f"{instructions}\x00{first_user_text}".encode()
    digest = hashlib.sha256(seed).digest()
    return str(uuid.UUID(bytes=digest[:16], version=4))


def translate_request(
    req: MessagesRequest, settings: Settings
) -> tuple[dict[str, Any], dict[str, str], str]:
    """Return (responses_kwargs, extra_headers, session_id).

    `responses_kwargs` is what gets passed to client.responses.create().
    """
    instructions = _join_system(req.system) or "You are a helpful assistant."

    input_items: list[dict[str, Any]] = []
    for msg in req.messages:
        input_items.extend(_convert_message(msg))

    model = map_model(req.model, settings.model_map, settings.default_model)

    payload: dict[str, Any] = {
        "model": model,
        "instructions": instructions,
        "input": input_items,
        "store": False,  # WHAM requires this
        "stream": True,  # WHAM rejects stream=False; we accumulate downstream if the client wanted non-streaming
    }

    # WHAM rejects `max_output_tokens` ("Unsupported parameter") — silently drop
    # the Anthropic `max_tokens` rather than fail the request.
    if req.temperature is not None:
        payload["temperature"] = req.temperature
    if req.top_p is not None:
        payload["top_p"] = req.top_p

    if req.tools:
        payload["tools"] = _convert_tools(req.tools)
        payload["tool_choice"] = _convert_tool_choice(req.tool_choice)
        payload["parallel_tool_calls"] = (
            not (req.tool_choice and req.tool_choice.disable_parallel_tool_use)
        )

    # Reasoning: only when Anthropic asked for thinking.
    include: list[str] = []
    if isinstance(req.thinking, ThinkingConfigEnabled):
        effort = bucket_effort(req.thinking.budget_tokens, settings.reasoning_buckets)
        payload["reasoning"] = {"effort": effort, "summary": "auto"}
        include.append("reasoning.encrypted_content")
    elif isinstance(req.thinking, ThinkingConfigAdaptive):
        # Anthropic's "adaptive" leaves the budget to the client's discretion.
        # We have no per-request signal, so default to medium effort.
        payload["reasoning"] = {"effort": "medium", "summary": "auto"}
        include.append("reasoning.encrypted_content")
    if include:
        payload["include"] = include

    session_id = _session_key(instructions, req.messages)
    payload["prompt_cache_key"] = session_id

    extra_headers = {
        "session_id": session_id,
        "OpenAI-Beta": "responses=experimental",
    }
    return payload, extra_headers, session_id
