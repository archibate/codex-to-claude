# codex-to-claude

A local proxy that exposes the **Anthropic Messages API** on top of OpenAI's
internal **WHAM** Responses backend, authenticated via your ChatGPT
Pro/Plus account's OAuth tokens (the same path used by the Codex CLI and
OpenCode).

The point: you keep using **Claude Code** as your harness, but the model
calls are served by your **ChatGPT subscription's GPT-5.x family** instead of
Anthropic's API.

> ⚠️ **USE AT YOUR OWN RISK.** WHAM endpoints are reverse-engineered. OpenAI
> does not officially document or support third-party OAuth clients, and
> exposing your subscription via a generic API endpoint may violate ChatGPT's
> Terms of Service. **Personal, local use only.** Don't expose this on a
> network or share the proxy.

## Quick start

If you already have Codex CLI login:

```bash
uvx --from git+https://github.com/archibate/codex-to-claude codex-to-claude serve --auth-file ~/.codex/auth.json
```

Otherwise:

```bash
# One-line install and login
uvx --from git+https://github.com/archibate/codex-to-claude codex-to-claude login

# Start the proxy
uvx --from git+https://github.com/archibate/codex-to-claude codex-to-claude serve
```

Or if you prefer to clone:

```bash
git clone https://github.com/archibate/codex-to-claude
cd codex-to-claude
uv sync
source .venv/bin/activate
codex-to-claude login
```

Tokens are saved to `~/.config/codex-to-claude/auth.json` (mode 600).

### Sharing tokens with the Codex CLI

If you already use the Codex CLI in ChatGPT mode, you can re-use its
existing OAuth tokens at `~/.codex/auth.json` instead of running this
proxy's `login` separately:

```bash
codex-to-claude serve --auth-file ~/.codex/auth.json
codex-to-claude models --auth-file ~/.codex/auth.json
```

The proxy auto-detects that path and reads/writes Codex CLI's nested
`{tokens: {access_token, refresh_token, id_token, account_id}, OPENAI_API_KEY,
auth_mode, last_refresh}` shape, preserving Codex CLI's surrounding fields on
every refresh so both clients stay in sync via one token file.

Token *refreshes* (using the existing `refresh_token`) happen automatically
and are written back through the same adapter, so Codex CLI continues to
work after the proxy refreshes. The `login` subcommand — which mints fresh
tokens through a full browser OAuth flow — is deliberately refused against
`~/.codex/auth.json` to avoid clobbering Codex CLI's auth file shape. If
the refresh token itself expires (full re-login required), run `codex
login` instead.

## Run the proxy

```bash
codex-to-claude serve              # listens on http://127.0.0.1:48065
codex-to-claude serve --port 8000  # custom port
codex-to-claude serve --verbose    # log every Responses payload + SSE event
```

## Point Claude Code at it

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:48065 \
ANTHROPIC_AUTH_TOKEN=dummy \
claude
```

`ANTHROPIC_AUTH_TOKEN` can be any non-empty string — the proxy doesn't check
it. Authentication to OpenAI happens via the saved OAuth tokens.

## Model name routing

Claude Code sends a `model` field like `claude-sonnet-4-6`. The proxy maps
prefixes to WHAM slugs:

| Anthropic prefix    | Default WHAM slug |
|---------------------|-------------------|
| `claude-opus`       | `gpt-5.5`         |
| `claude-sonnet`     | `gpt-5.4`         |
| `claude-haiku`      | `gpt-5.3-codex`   |
| anything else       | `--default-model` (defaults to `gpt-5.5`) |

`/v1/models` is not exhaustive — your account may accept slugs that don't
appear in the list, and some listed slugs may be gated. Probe a slug
directly before relying on it:

```bash
curl -s http://127.0.0.1:48065/v1/messages \
  -H 'content-type: application/json' \
  -d '{"model":"<slug>","max_tokens":8,"messages":[{"role":"user","content":"OK"}]}'
```

A 400 with *"not supported when using Codex with a ChatGPT account"* means
your tier is gated out of that slug; pick another and override the map
with `--model-map` or `--default-model`.

Override:

```bash
codex-to-claude serve \
  --default-model gpt-5.2 \
  --model-map "claude-opus=gpt-5.2,claude-sonnet=gpt-5.2,claude-haiku=gpt-5.2"
```

If the requested model already looks like a WHAM slug (`gpt-*`, `codex-*`,
`o*`), it passes through untouched.

List the slugs your account can see:

```bash
codex-to-claude models
```

## Reasoning / thinking

When Claude Code includes a `thinking: {type: "enabled", budget_tokens: N}`
block in the request, the proxy forwards it as
`reasoning: {effort: <tier>, summary: "auto"}` to WHAM. Buckets:

| `budget_tokens` | WHAM effort |
|----------------:|-------------|
| `< 4096`        | `low`       |
| `< 16384`       | `medium`    |
| otherwise       | `high`      |

Override with `--reasoning-buckets "low:2048,medium:8192"`.

Claude Code launched with `--thinking-display summarized` sends
`thinking: {type: "adaptive", display: "summarized"}` instead. Adaptive
carries no budget signal, so the proxy maps it to a fixed `effort:
"medium"`.

WHAM streams `response.reasoning_summary_text.delta` events, which the proxy
translates into Anthropic `thinking_delta` events so Claude Code can render
the chain-of-thought summary live. The encrypted reasoning blob is preserved
across turns via the `signature` field.

## What's translated

| Anthropic Messages API                        | WHAM Responses API                  |
|-----------------------------------------------|-------------------------------------|
| `system`                                      | `instructions`                      |
| user `text` block                             | `input_text`                        |
| user `image` block                            | `input_image`                       |
| assistant `tool_use`                          | `function_call` item                |
| user `tool_result`                            | `function_call_output` item         |
| assistant `thinking` (signed)                 | `reasoning` item w/ encrypted_content |
| `tools[]`, `tool_choice`                      | `tools[]`, `tool_choice`            |
| `max_tokens`                                  | dropped (WHAM rejects `max_output_tokens`) |
| `thinking: enabled`                           | `reasoning: {effort, summary}`      |
| `cache_control` markers                       | dropped (replaced by `prompt_cache_key`) |
| `stop_sequences`                              | not supported by WHAM (ignored)     |

A stable `prompt_cache_key` and `session_id` header are derived per logical
conversation (hash of system prompt + first user message) so multi-turn
prompt caching actually hits.

## Endpoints

- `POST /v1/messages` — main translator (streaming + non-streaming)
- `POST /v1/messages/count_tokens` — heuristic estimate (Claude Code preflights this)
- `GET /v1/models` — list available WHAM slugs in Anthropic models shape
- `GET /health`

## Smoke test

After `login` and `serve`:

```bash
# Non-streaming hello
curl -s http://127.0.0.1:48065/v1/messages \
  -H 'content-type: application/json' \
  -d '{
    "model":"claude-sonnet-4-6",
    "max_tokens":64,
    "messages":[{"role":"user","content":"Say hi in one short sentence."}]
  }' | jq .

# Streaming
curl -N http://127.0.0.1:48065/v1/messages \
  -H 'content-type: application/json' \
  -d '{
    "model":"claude-sonnet-4-6",
    "max_tokens":64,
    "stream":true,
    "messages":[{"role":"user","content":"Count to five."}]
  }'

# Then connect Claude Code:
ANTHROPIC_BASE_URL=http://127.0.0.1:48065 ANTHROPIC_AUTH_TOKEN=dummy claude
```

## Tests

```bash
uv sync       # installs dev deps (pytest, pytest-asyncio)
uv run pytest # 32 offline tests; no live WHAM call
```

The suite covers the request translator, non-stream response translator,
streaming SSE bridge (with mocked Responses events), and the FastAPI app's
`/health`, `/v1/messages/count_tokens`, and validation paths. Live
WHAM-backed tests are not included — the only way to exercise that path
is `codex-to-claude login && codex-to-claude serve` and pointing a real
client at it.

## Troubleshooting

- **`No auth at ...` on serve** — run `codex-to-claude login` first.
- **HTTP 401 from WHAM** — the proxy auto-refreshes once on 401; if it
  persists, the refresh token is dead, run `login` again.
- **`stop_sequences` stops working** — WHAM doesn't support stop sequences;
  the field is silently dropped.
- **Reasoning summary missing** — check that Claude Code is sending
  `thinking: {type: "enabled", budget_tokens: N}`. Without it, the proxy
  doesn't request reasoning.
- **Browser doesn't open on login** — copy the URL printed to the terminal
  into a browser manually. The callback hits `http://localhost:1455/auth/callback`.

## Layout

```
src/codex_to_claude/
  _codex_oauth.py     # vendored from 7shi/codex-oauth (MIT)
  anthropic_types.py  # Pydantic models for Anthropic Messages API
  config.py           # CLI flags, model & reasoning routing
  auth.py             # process-wide AuthManager
  to_responses.py     # request: Anthropic → Responses
  from_responses.py   # response: Responses → Anthropic (non-stream)
  stream_bridge.py    # SSE: Responses → Anthropic
  server.py           # FastAPI app
  __main__.py         # CLI entrypoint
```

## Credits

OAuth flow vendored from [7shi/codex-oauth](https://github.com/7shi/codex-oauth) (MIT).
WHAM API behaviour reverse-engineered by the
[Codex CLI](https://github.com/openai/codex),
[OpenCode](https://github.com/anomalyco/opencode), and
[ChatMock](https://github.com/RayBytes/ChatMock) projects.
