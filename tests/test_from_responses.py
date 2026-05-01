"""Translate a non-streaming Responses object back into Anthropic shape."""
from types import SimpleNamespace as NS

from codex_to_claude.from_responses import translate_response


def _resp(output, *, usage=None, incomplete=None, rid="r_1"):
    return NS(id=rid, output=output, usage=usage, incomplete_details=incomplete)


def test_text_only():
    r = _resp(
        [NS(type="message", content=[NS(type="output_text", text="Hello")])],
        usage=NS(input_tokens=10, output_tokens=2, input_tokens_details=NS(cached_tokens=4)),
    )
    out = translate_response(r, "claude-sonnet-4-6")
    assert out.id == "r_1"
    assert out.model == "claude-sonnet-4-6"
    assert out.stop_reason == "end_turn"
    assert len(out.content) == 1
    assert out.content[0].type == "text"
    assert out.content[0].text == "Hello"
    assert out.usage.input_tokens == 10
    assert out.usage.output_tokens == 2
    assert out.usage.cache_read_input_tokens == 4


def test_tool_use_sets_stop_reason():
    r = _resp([
        NS(type="message", content=[NS(type="output_text", text="calling")]),
        NS(type="function_call", call_id="tu_1", name="bash",
           arguments='{"cmd":"ls"}'),
    ])
    out = translate_response(r, "claude-sonnet-4-6")
    assert out.stop_reason == "tool_use"
    assert out.content[0].type == "text"
    assert out.content[1].type == "tool_use"
    assert out.content[1].id == "tu_1"
    assert out.content[1].name == "bash"
    assert out.content[1].input == {"cmd": "ls"}


def test_reasoning_becomes_thinking_block():
    r = _resp([
        NS(type="reasoning",
           summary=[NS(type="summary_text", text="thinking aloud")],
           encrypted_content="ENC"),
        NS(type="message", content=[NS(type="output_text", text="answer")]),
    ])
    out = translate_response(r, "claude-sonnet-4-6")
    assert out.content[0].type == "thinking"
    assert out.content[0].thinking == "thinking aloud"
    assert out.content[0].signature == "ENC"
    assert out.content[1].type == "text"


def test_max_output_tokens_maps_to_max_tokens():
    r = _resp(
        [NS(type="message", content=[NS(type="output_text", text="...")])],
        incomplete=NS(reason="max_output_tokens"),
    )
    assert translate_response(r, "x").stop_reason == "max_tokens"


def test_malformed_tool_arguments_dont_crash():
    r = _resp([
        NS(type="function_call", call_id="tu_1", name="f", arguments="not-json"),
    ])
    out = translate_response(r, "x")
    assert out.content[0].type == "tool_use"
    assert out.content[0].input == {"_raw": "not-json"}
