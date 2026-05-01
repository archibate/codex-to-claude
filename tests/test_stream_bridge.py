"""Stream bridge: Responses SSE events → Anthropic SSE events."""
import json
from types import SimpleNamespace as NS

from codex_to_claude.stream_bridge import stream_anthropic_events


class _MockStream:
    def __init__(self, events):
        self.events = events

    def __enter__(self):
        return iter(self.events)

    def __exit__(self, *_):
        return False


def _parse_sse(blob: bytes) -> list[tuple[str, dict]]:
    """Split an SSE byte stream into [(event_name, data_dict), ...]."""
    text = blob.decode()
    out = []
    for chunk in text.split("\n\n"):
        chunk = chunk.strip()
        if not chunk:
            continue
        ev, data = None, None
        for line in chunk.splitlines():
            if line.startswith("event: "):
                ev = line[7:].strip()
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        if ev:
            out.append((ev, data))
    return out


async def _run(events):
    chunks = []
    async for c in stream_anthropic_events(_MockStream(events), "gpt-5.1-codex"):
        chunks.append(c)
    return _parse_sse(b"".join(chunks))


async def test_text_only_stream_shape():
    events = [
        NS(type="response.created", response=NS(id="r1")),
        NS(type="response.output_item.added", output_index=0,
           item=NS(type="message", role="assistant", content=[])),
        NS(type="response.content_part.added", output_index=0, content_index=0,
           part=NS(type="output_text", text="")),
        NS(type="response.output_text.delta", output_index=0, content_index=0, delta="Hi "),
        NS(type="response.output_text.delta", output_index=0, content_index=0, delta="there"),
        NS(type="response.content_part.done", output_index=0, content_index=0,
           part=NS(type="output_text", text="Hi there")),
        NS(type="response.output_item.done", output_index=0, item=NS(type="message")),
        NS(type="response.completed",
           response=NS(usage=NS(input_tokens=5, output_tokens=2), incomplete_details=None)),
    ]
    seq = await _run(events)
    names = [n for n, _ in seq]
    assert names == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    # Concatenated text
    deltas = [d["delta"]["text"] for n, d in seq if n == "content_block_delta"]
    assert "".join(deltas) == "Hi there"
    # Stop reason + usage
    msg_delta = next(d for n, d in seq if n == "message_delta")
    assert msg_delta["delta"]["stop_reason"] == "end_turn"
    assert msg_delta["usage"] == {"input_tokens": 5, "output_tokens": 2}


async def test_tool_use_stream_emits_input_json_delta_and_tool_use_stop_reason():
    events = [
        NS(type="response.created", response=NS(id="r2")),
        NS(type="response.output_item.added", output_index=0,
           item=NS(type="function_call", call_id="tu_x", name="bash", arguments="")),
        NS(type="response.function_call_arguments.delta", output_index=0, delta='{"cmd"'),
        NS(type="response.function_call_arguments.delta", output_index=0, delta=':"ls"}'),
        NS(type="response.output_item.done", output_index=0,
           item=NS(type="function_call", call_id="tu_x", name="bash", arguments='{"cmd":"ls"}')),
        NS(type="response.completed",
           response=NS(usage=NS(input_tokens=1, output_tokens=1), incomplete_details=None)),
    ]
    seq = await _run(events)
    start = next(d for n, d in seq if n == "content_block_start")
    assert start["content_block"] == {"type": "tool_use", "id": "tu_x", "name": "bash", "input": {}}
    deltas = [d["delta"] for n, d in seq if n == "content_block_delta"]
    assert all(d["type"] == "input_json_delta" for d in deltas)
    assert "".join(d["partial_json"] for d in deltas) == '{"cmd":"ls"}'
    assert next(d for n, d in seq if n == "message_delta")["delta"]["stop_reason"] == "tool_use"


async def test_thinking_stream_includes_signature_delta():
    events = [
        NS(type="response.created", response=NS(id="r3")),
        NS(type="response.output_item.added", output_index=0,
           item=NS(type="reasoning", summary=[])),
        NS(type="response.reasoning_summary_text.delta", output_index=0, delta="Step 1: "),
        NS(type="response.reasoning_summary_text.delta", output_index=0, delta="check files"),
        NS(type="response.output_item.done", output_index=0,
           item=NS(type="reasoning", encrypted_content="ENC_BLOB")),
        NS(type="response.output_item.added", output_index=1,
           item=NS(type="message", role="assistant", content=[])),
        NS(type="response.content_part.added", output_index=1, content_index=0,
           part=NS(type="output_text", text="")),
        NS(type="response.output_text.delta", output_index=1, content_index=0, delta="ok"),
        NS(type="response.content_part.done", output_index=1, content_index=0,
           part=NS(type="output_text", text="ok")),
        NS(type="response.output_item.done", output_index=1, item=NS(type="message")),
        NS(type="response.completed",
           response=NS(usage=NS(input_tokens=3, output_tokens=2), incomplete_details=None)),
    ]
    seq = await _run(events)
    starts = [d for n, d in seq if n == "content_block_start"]
    assert starts[0]["content_block"]["type"] == "thinking"
    assert starts[1]["content_block"]["type"] == "text"
    # Thinking block should receive thinking_delta + a final signature_delta
    thinking_idx = starts[0]["index"]
    thinking_deltas = [
        d["delta"] for n, d in seq
        if n == "content_block_delta" and d["index"] == thinking_idx
    ]
    assert any(d["type"] == "thinking_delta" for d in thinking_deltas)
    sig = next(d for d in thinking_deltas if d["type"] == "signature_delta")
    assert sig["signature"] == "ENC_BLOB"


async def test_max_tokens_stop_reason():
    events = [
        NS(type="response.created", response=NS(id="r4")),
        NS(type="response.output_item.added", output_index=0,
           item=NS(type="message", role="assistant", content=[])),
        NS(type="response.content_part.added", output_index=0, content_index=0,
           part=NS(type="output_text", text="")),
        NS(type="response.output_text.delta", output_index=0, content_index=0, delta="abc"),
        NS(type="response.content_part.done", output_index=0, content_index=0,
           part=NS(type="output_text", text="abc")),
        NS(type="response.output_item.done", output_index=0, item=NS(type="message")),
        NS(type="response.completed",
           response=NS(usage=NS(input_tokens=2, output_tokens=3),
                       incomplete_details=NS(reason="max_output_tokens"))),
    ]
    seq = await _run(events)
    md = next(d for n, d in seq if n == "message_delta")
    assert md["delta"]["stop_reason"] == "max_tokens"


async def test_upstream_exception_yields_error_event():
    class BoomStream:
        def __enter__(self):
            return self

        def __iter__(self):
            yield NS(type="response.created", response=NS(id="rE"))
            raise RuntimeError("upstream blew up")

        def __exit__(self, *_):
            return False

    chunks = []
    async for c in stream_anthropic_events(BoomStream(), "gpt-5.1-codex"):
        chunks.append(c)
    seq = _parse_sse(b"".join(chunks))
    names = [n for n, _ in seq]
    assert "error" in names
    err = next(d for n, d in seq if n == "error")
    assert "upstream blew up" in err["error"]["message"]
