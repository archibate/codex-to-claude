"""Pydantic models for the Anthropic Messages API surface we accept and emit.

Permissive on input (extra="allow") because Anthropic adds fields frequently
and we want unknown blocks to pass through harmlessly rather than reject.
"""
from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# ─── content blocks ──────────────────────────────────────────────────────────

class _Block(BaseModel):
    model_config = ConfigDict(extra="allow")


class TextBlock(_Block):
    type: Literal["text"] = "text"
    text: str


class ImageSourceBase64(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: Literal["base64"]
    media_type: str
    data: str


class ImageSourceUrl(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: Literal["url"]
    url: str


class ImageBlock(_Block):
    type: Literal["image"] = "image"
    source: ImageSourceBase64 | ImageSourceUrl


class ToolUseBlock(_Block):
    type: Literal["tool_use"] = "tool_use"
    id: str
    name: str
    input: dict[str, Any]


class ToolResultBlock(_Block):
    type: Literal["tool_result"] = "tool_result"
    tool_use_id: str
    content: str | list[dict[str, Any]] | None = None
    is_error: bool | None = None


class ThinkingBlock(_Block):
    type: Literal["thinking"] = "thinking"
    thinking: str
    signature: str | None = None


class RedactedThinkingBlock(_Block):
    type: Literal["redacted_thinking"] = "redacted_thinking"
    data: str


ContentBlock = Annotated[
    TextBlock | ImageBlock | ToolUseBlock | ToolResultBlock | ThinkingBlock | RedactedThinkingBlock,
    Field(discriminator="type"),
]


# ─── messages / request ──────────────────────────────────────────────────────

class Message(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: Literal["user", "assistant"]
    content: str | list[ContentBlock]


class Tool(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: str
    description: str | None = None
    input_schema: dict[str, Any] = Field(default_factory=lambda: {"type": "object"})


class ToolChoice(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: Literal["auto", "any", "tool", "none"]
    name: str | None = None
    disable_parallel_tool_use: bool | None = None


class ThinkingConfigEnabled(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: Literal["enabled"]
    budget_tokens: int


class ThinkingConfigDisabled(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: Literal["disabled"]


class ThinkingConfigAdaptive(BaseModel):
    """Newer Anthropic variant: the model picks the thinking budget itself.
    Sent by Claude Code when launched with --thinking-display summarized."""

    model_config = ConfigDict(extra="allow")
    type: Literal["adaptive"]
    display: str | None = None


ThinkingConfig = Annotated[
    ThinkingConfigEnabled | ThinkingConfigDisabled | ThinkingConfigAdaptive,
    Field(discriminator="type"),
]


class Metadata(BaseModel):
    model_config = ConfigDict(extra="allow")
    user_id: str | None = None


class MessagesRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[Message]
    max_tokens: int

    system: str | list[TextBlock] | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    stop_sequences: list[str] | None = None
    stream: bool = False
    metadata: Metadata | None = None
    tools: list[Tool] | None = None
    tool_choice: ToolChoice | None = None
    thinking: ThinkingConfig | None = None


# ─── response ────────────────────────────────────────────────────────────────

StopReason = Literal["end_turn", "max_tokens", "stop_sequence", "tool_use", "refusal", "pause_turn"]


class Usage(BaseModel):
    model_config = ConfigDict(extra="allow")
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0


class MessageResponse(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    type: Literal["message"] = "message"
    role: Literal["assistant"] = "assistant"
    model: str
    content: list[ContentBlock]
    stop_reason: StopReason | None = None
    stop_sequence: str | None = None
    usage: Usage = Field(default_factory=Usage)


# ─── token counting (Claude Code preflight) ──────────────────────────────────

class CountTokensRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str
    messages: list[Message]
    system: str | list[TextBlock] | None = None
    tools: list[Tool] | None = None


class CountTokensResponse(BaseModel):
    input_tokens: int
