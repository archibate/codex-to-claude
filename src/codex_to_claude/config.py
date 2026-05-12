"""Runtime config: CLI flags, model name routing, reasoning policy."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from ._codex_oauth import DEFAULT_AUTH_PATH


# ─── reasoning ───────────────────────────────────────────────────────────────

# Anthropic's `thinking.budget_tokens` → WHAM `reasoning.effort`.
# Defaults can be overridden via --reasoning-buckets "low:4096,medium:16384".
DEFAULT_REASONING_BUCKETS: dict[str, int] = {"low": 4096, "medium": 16384}


def bucket_effort(budget_tokens: int, buckets: dict[str, int]) -> str:
    """Map a budget_tokens value to a WHAM effort tier (low/medium/high)."""
    if budget_tokens < buckets.get("low", 4096):
        return "low"
    if budget_tokens < buckets.get("medium", 16384):
        return "medium"
    return "high"


def parse_buckets(spec: str | None) -> dict[str, int]:
    if not spec:
        return DEFAULT_REASONING_BUCKETS
    out = dict(DEFAULT_REASONING_BUCKETS)
    for piece in spec.split(","):
        if ":" not in piece:
            continue
        k, v = piece.split(":", 1)
        out[k.strip()] = int(v.strip())
    return out


# ─── model name routing ──────────────────────────────────────────────────────

# claude-* family → WHAM slug. Pass-through if input already looks like a WHAM slug.
DEFAULT_MODEL_MAP: dict[str, str] = {
    "claude-opus": "gpt-5.5",
    "claude-sonnet": "gpt-5.4",
    # gpt-5.2-codex is blocked for ChatGPT accounts; gpt-5.3-codex is the
    # nearest available codex variant. Override with --model-map if needed.
    "claude-haiku": "gpt-5.3-codex",
}


def parse_model_map(spec: str | None) -> dict[str, str]:
    if not spec:
        return DEFAULT_MODEL_MAP
    out = dict(DEFAULT_MODEL_MAP)
    for piece in spec.split(","):
        if "=" not in piece:
            continue
        k, v = piece.split("=", 1)
        out[k.strip()] = v.strip()
    return out


_WHAM_SLUG_RE = re.compile(r"^(gpt-|codex-|o\d)")


def map_model(requested: str, model_map: dict[str, str], default: str) -> str:
    """Translate an Anthropic-style model name to a WHAM slug.

    Pass-through if the request already looks like a WHAM slug. Otherwise look
    for the longest matching prefix in model_map; fall back to default.
    """
    if _WHAM_SLUG_RE.match(requested):
        return requested
    for prefix in sorted(model_map, key=len, reverse=True):
        if requested.startswith(prefix):
            return model_map[prefix]
    return default


# ─── settings ────────────────────────────────────────────────────────────────

@dataclass
class Settings:
    host: str = "127.0.0.1"
    port: int = 48065
    auth_file: Path = DEFAULT_AUTH_PATH
    default_model: str = "gpt-5.5"
    model_map: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_MODEL_MAP))
    reasoning_buckets: dict[str, int] = field(
        default_factory=lambda: dict(DEFAULT_REASONING_BUCKETS)
    )
    verbose: bool = False

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            host=os.environ.get("CODEX_TO_CLAUDE_HOST", cls.host),
            port=int(os.environ.get("CODEX_TO_CLAUDE_PORT", cls.port)),
            auth_file=Path(
                os.environ.get("CODEX_TO_CLAUDE_AUTH_FILE", str(DEFAULT_AUTH_PATH))
            ),
            default_model=os.environ.get("CODEX_TO_CLAUDE_DEFAULT_MODEL", cls.default_model),
            model_map=parse_model_map(os.environ.get("CODEX_TO_CLAUDE_MODEL_MAP")),
            reasoning_buckets=parse_buckets(
                os.environ.get("CODEX_TO_CLAUDE_REASONING_BUCKETS")
            ),
            verbose=bool(os.environ.get("CODEX_TO_CLAUDE_VERBOSE")),
        )
