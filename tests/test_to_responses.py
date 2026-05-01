import json

from codex_to_claude.anthropic_types import MessagesRequest
from codex_to_claude.config import Settings
from codex_to_claude.to_responses import translate_request


def _build(req_dict: dict) -> tuple[dict, dict, str]:
    req = MessagesRequest.model_validate(req_dict)
    return translate_request(req, Settings())


def test_minimal_request():
    payload, headers, sid = _build({
        "model": "claude-sonnet-4-6",
        "max_tokens": 100,
        "messages": [{"role": "user", "content": "hello"}],
    })
    assert payload["model"] == "gpt-5.4"
    assert payload["instructions"] == "You are a helpful assistant."
    assert payload["store"] is False
    # We always stream upstream — WHAM rejects stream=False.
    assert payload["stream"] is True
    # WHAM rejects max_output_tokens, so we drop it.
    assert "max_output_tokens" not in payload
    assert payload["input"] == [
        {"role": "user", "content": [{"type": "input_text", "text": "hello"}]}
    ]
    assert payload["prompt_cache_key"] == sid
    assert headers["session_id"] == sid
    assert headers["OpenAI-Beta"] == "responses=experimental"
    # No reasoning unless thinking is enabled
    assert "reasoning" not in payload


def test_system_prompt_text_blocks_are_joined():
    payload, _, _ = _build({
        "model": "gpt-5.1-codex",
        "max_tokens": 10,
        "system": [{"type": "text", "text": "Be concise."},
                   {"type": "text", "text": "Be polite."}],
        "messages": [{"role": "user", "content": "hi"}],
    })
    assert payload["instructions"] == "Be concise.\n\nBe polite."


def test_thinking_enabled_emits_reasoning():
    payload, _, _ = _build({
        "model": "claude-sonnet-4-6",
        "max_tokens": 10,
        "thinking": {"type": "enabled", "budget_tokens": 8192},
        "messages": [{"role": "user", "content": "x"}],
    })
    assert payload["reasoning"] == {"effort": "medium", "summary": "auto"}
    assert "reasoning.encrypted_content" in payload["include"]


def test_thinking_adaptive_emits_medium_reasoning():
    payload, _, _ = _build({
        "model": "claude-sonnet-4-6",
        "max_tokens": 10,
        "thinking": {"type": "adaptive", "display": "summarized"},
        "messages": [{"role": "user", "content": "x"}],
    })
    # Adaptive has no budget signal, so the proxy hardcodes medium effort.
    assert payload["reasoning"] == {"effort": "medium", "summary": "auto"}
    assert "reasoning.encrypted_content" in payload["include"]


def test_thinking_disabled_omits_reasoning():
    payload, _, _ = _build({
        "model": "claude-sonnet-4-6",
        "max_tokens": 10,
        "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": "x"}],
    })
    assert "reasoning" not in payload
    assert "include" not in payload


def test_image_block_becomes_input_image_data_url():
    payload, _, _ = _build({
        "model": "claude-sonnet-4-6",
        "max_tokens": 10,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "what's this?"},
                {"type": "image", "source": {
                    "type": "base64", "media_type": "image/png", "data": "iVBOR..."
                }},
            ],
        }],
    })
    parts = payload["input"][0]["content"]
    assert parts[0] == {"type": "input_text", "text": "what's this?"}
    assert parts[1]["type"] == "input_image"
    assert parts[1]["image_url"].startswith("data:image/png;base64,")


def test_tool_use_and_tool_result_round_trip():
    payload, _, _ = _build({
        "model": "claude-sonnet-4-6",
        "max_tokens": 100,
        "messages": [
            {"role": "user", "content": "list /tmp"},
            {"role": "assistant", "content": [
                {"type": "text", "text": "ok"},
                {"type": "tool_use", "id": "tu_1", "name": "bash",
                 "input": {"cmd": "ls /tmp"}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "tu_1", "content": "a\nb"},
            ]},
        ],
        "tools": [{"name": "bash", "description": "shell",
                   "input_schema": {"type": "object"}}],
    })

    items = payload["input"]
    # user message → assistant text → function_call → function_call_output
    types = [(i.get("role") or i.get("type")) for i in items]
    assert types == ["user", "assistant", "function_call", "function_call_output"]

    fc = items[2]
    assert fc["call_id"] == "tu_1"
    assert fc["name"] == "bash"
    assert json.loads(fc["arguments"]) == {"cmd": "ls /tmp"}

    fco = items[3]
    assert fco["call_id"] == "tu_1"
    assert fco["output"] == "a\nb"

    assert payload["tool_choice"] == "auto"
    assert payload["parallel_tool_calls"] is True


def test_tool_choice_any_maps_to_required():
    payload, _, _ = _build({
        "model": "claude-sonnet-4-6",
        "max_tokens": 10,
        "messages": [{"role": "user", "content": "x"}],
        "tools": [{"name": "f", "input_schema": {"type": "object"}}],
        "tool_choice": {"type": "any"},
    })
    assert payload["tool_choice"] == "required"


def test_tool_choice_specific_tool():
    payload, _, _ = _build({
        "model": "claude-sonnet-4-6",
        "max_tokens": 10,
        "messages": [{"role": "user", "content": "x"}],
        "tools": [{"name": "f", "input_schema": {"type": "object"}}],
        "tool_choice": {"type": "tool", "name": "f"},
    })
    assert payload["tool_choice"] == {"type": "function", "name": "f"}


def test_tool_choice_disable_parallel():
    payload, _, _ = _build({
        "model": "claude-sonnet-4-6",
        "max_tokens": 10,
        "messages": [{"role": "user", "content": "x"}],
        "tools": [{"name": "f", "input_schema": {"type": "object"}}],
        "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
    })
    assert payload["parallel_tool_calls"] is False


def test_thinking_block_echoed_back_with_signature_as_encrypted_content():
    payload, _, _ = _build({
        "model": "claude-sonnet-4-6",
        "max_tokens": 10,
        "messages": [
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "hmm", "signature": "ENC_BLOB"},
                {"type": "text", "text": "ok"},
            ]},
            {"role": "user", "content": "go on"},
        ],
    })
    items = payload["input"]
    reasoning = next(i for i in items if i.get("type") == "reasoning")
    assert reasoning["encrypted_content"] == "ENC_BLOB"
    assert reasoning["summary"] == [{"type": "summary_text", "text": "hmm"}]


def test_session_id_stable_for_same_conversation_seed():
    payload1, _, sid1 = _build({
        "model": "claude-sonnet-4-6", "max_tokens": 10,
        "system": "be brief",
        "messages": [{"role": "user", "content": "hello world"}],
    })
    payload2, _, sid2 = _build({
        "model": "claude-sonnet-4-6", "max_tokens": 10,
        "system": "be brief",
        "messages": [
            {"role": "user", "content": "hello world"},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "different follow-up"},
        ],
    })
    # Same system + same first user message → same cache key across the conversation
    assert sid1 == sid2
    assert payload1["prompt_cache_key"] == payload2["prompt_cache_key"]


def test_session_id_differs_for_different_first_message():
    _, _, sid1 = _build({
        "model": "claude-sonnet-4-6", "max_tokens": 10,
        "messages": [{"role": "user", "content": "alpha"}],
    })
    _, _, sid2 = _build({
        "model": "claude-sonnet-4-6", "max_tokens": 10,
        "messages": [{"role": "user", "content": "beta"}],
    })
    assert sid1 != sid2
