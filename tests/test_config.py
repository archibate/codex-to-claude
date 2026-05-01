from codex_to_claude.config import (
    DEFAULT_MODEL_MAP,
    DEFAULT_REASONING_BUCKETS,
    bucket_effort,
    map_model,
    parse_buckets,
    parse_model_map,
)


def test_bucket_effort_thresholds():
    b = DEFAULT_REASONING_BUCKETS
    assert bucket_effort(1024, b) == "low"
    assert bucket_effort(4095, b) == "low"
    assert bucket_effort(4096, b) == "medium"
    assert bucket_effort(16383, b) == "medium"
    assert bucket_effort(16384, b) == "high"
    assert bucket_effort(99999, b) == "high"


def test_map_model_passthrough_for_wham_slugs():
    m = DEFAULT_MODEL_MAP
    assert map_model("gpt-5.1-codex", m, "default") == "gpt-5.1-codex"
    assert map_model("gpt-5.2", m, "default") == "gpt-5.2"
    assert map_model("codex-mini-latest", m, "default") == "codex-mini-latest"
    assert map_model("o1-preview", m, "default") == "o1-preview"


def test_map_model_uses_longest_prefix():
    m = {"claude": "default-claude", "claude-opus": "gpt-5.1-codex-max"}
    assert map_model("claude-opus-4-7", m, "fallback") == "gpt-5.1-codex-max"
    assert map_model("claude-sonnet-4-6", m, "fallback") == "default-claude"


def test_map_model_falls_back_when_unknown():
    assert map_model("anthropic-foo", {}, "FB") == "FB"


def test_parse_model_map():
    out = parse_model_map("claude-opus=gpt-5.2,claude-haiku=gpt-5.1-codex-mini")
    assert out["claude-opus"] == "gpt-5.2"
    assert out["claude-haiku"] == "gpt-5.1-codex-mini"
    # defaults preserved for unspecified prefixes
    assert out["claude-sonnet"] == DEFAULT_MODEL_MAP["claude-sonnet"]


def test_parse_buckets():
    out = parse_buckets("low:2048,medium:8192")
    assert out["low"] == 2048
    assert out["medium"] == 8192


def test_parse_buckets_none():
    assert parse_buckets(None) == DEFAULT_REASONING_BUCKETS
