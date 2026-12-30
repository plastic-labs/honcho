# Changelog

All notable changes to `honcho-mcp` will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/)
and this project adheres to [Semantic Versioning](http://semver.org/).

This package versions independently of the Honcho API, `@honcho-ai/sdk`, and host plugins.

## [Unreleased]

### Added

- The HTTP host is published as a Docker image, `ghcr.io/plastic-labs/honcho-mcp`,
  for `linux/amd64` and `linux/arm64`. Its tags follow Honcho server releases:
  `:vX.Y.Z`, `:latest` for the newest release and `:main` for the last push to
  `main` (#1813)
- The Worker serves OpenAI's domain-verification token at
  `/.well-known/openai-apps-challenge` when `OPENAI_APPS_CHALLENGE` is set, and
  `plugin/` holds the package for OpenAI's plugin directory (#1271)

### Changed

- Every tool states `destructiveHint` and `openWorldHint`. Clients assume a tool
  that omits `openWorldHint` reaches outside systems, and ChatGPT labelled every
  Honcho tool that way (#1271)
- `delete_session` and `delete_conclusion` take `confirm`. Without `confirm: true`
  they delete nothing and return how many messages and conclusions would go, or say
  that the server is too old to tell. Their descriptions name the conclusions a
  delete removes

### Fixed

- The HTTP host sends the headers of a session's GET stream as soon as it opens.
  Bun held them back until the first event, so clients that wait for them,
  such as the Antigravity CLI and Go reverse proxies, hung while connecting
  (#1632)

## [3.5.1] - 2026-12-23

### Fixed

- Read-only tools work with a read-only OAuth sign-in. Most of them failed with
  "Access token scope 'read' cannot write", because the client behind them
  get-or-created the workspace, peer or session before reading it (#1510)
- Read-only tools other than `chat` no longer create the workspace, peer or
  session they are asked about. A mistyped ID used to leave an empty one behind;
  now `get_metadata` and `inspect_workspace` say it was not found, and other
  tools return what the server says about an ID that doesn't exist. `chat` still
  creates a missing peer, and its workspace, because the server does (#1510)

### Added

- `get_workspace_outline` returns a short text map of a workspace: its recently
  active peers, scopes and sessions, with counts and times and no message
  content. It takes about 500 tokens, so an agent can read it first to learn
  which IDs to ask about. Needs a workspace or admin key and a Honcho server
  with workspace outlines; on an older one the tool says to upgrade (#1792)

## [3.5.0] - 2026-12-14

### Added

- `get_receipt` reads the write receipt of an `add_messages_to_session` call:
  one entry per representation and session-summary tier the write queued, each
  with its status, and an overall `pending`, `applied`, `failed` or `erased`.
  `applied` means stored, not necessarily searchable yet. Needs a Honcho server
  with write receipts (#1720)
- `add_messages_to_session` returns the write's `receipt_id` to pass to
  `get_receipt`, next to its result. Surfaces once `@honcho-ai/sdk` carries
  `Message.receiptId`; earlier SDKs report null (#1720)

### Fixed

- The HTTP host checks an initialize request's bearer token with Honcho before
  the session takes a slot, and answers 401 if Honcho refuses it. Before, made-up
  tokens could fill the session table and lock new clients out for up to 30
  minutes. Named-scope keys pass the check. A new `MCP_SESSION_MAX_PER_KEY`
  (default 32) caps sessions per token: a key at its cap gives up its least
  recently used idle session, and answers 429 only when all of them are busy.

### Changed

- `get_queue_status` says that it covers all of the workspace's background
  work, dreams included, and that `get_receipt` is the precise check for one's
  own write (#1720)
- `get_queue_status` says that failed work units are counted apart from completed ones, and that processing has finished when pending and in-progress are both 0 (#1702)

## [3.4.0] - 2026-11-10

### Added

- `list_dreams` and `get_dream` read Representation History: the dreams that
  changed a workspace's representations, newest first and filterable by
  `observed_id` and `observer_id`, and one dream's created conclusions with
  their sources, removed conclusions, and peer card before and after.
  `get_dream` returns at most 50 created and 50 removed conclusions and counts
  the rest. Both need a workspace or admin key and a Honcho server with
  Representation History.

### Changed

- Requires `@honcho-ai/sdk` 2.9.0 or later, the first release with `dreams()`
  and `getDream()`

## [3.3.0] - 2026-10-29

### Added

- `source_message_ids` on every conclusion the tools return: the messages an
  explicit conclusion cites as evidence (Honcho v3.5.0+, null for derived levels
  and on older servers). `list_conclusions` filters accept
  `{"source_message_ids": {"contains": "<message id>"}}` to find the
  conclusions that cite a message as evidence. Surfaces once `@honcho-ai/sdk`
  carries the field; earlier SDKs report null

### Security

- The Docker image now builds on Bun 1.4.4 (was 1.2), the first Bun that
  rejects certificates from the compromised eMudhra intermediates. Rebuild
  self-hosted images and run the stdio host on Bun 1.4.4 or newer.
  mcp.honcho.dev runs on Cloudflare Workers and is unaffected.

## [3.2.0] - 2026-10-20

### Added

- A caller-set `X-Honcho-Plugin` header is forwarded to the Honcho API as the
  plugin identity, with the host appended in parentheses
  (`cursor-honcho/0.2.0 (Cursor/1.0.0)`). Integrations that configure a
  connection, and the per-client configs in the docs, can now name themselves;
  before, the Worker discarded the header and recorded only the `User-Agent`.
- `X-Honcho-Plugin` is allowed through CORS on the Worker and the HTTP server.

Nothing is required: a connection that sends neither header is recorded exactly
as before.

### Fixed

- An expired or revoked OAuth token now returns HTTP 401 (`invalid_token`)
  instead of a tool error, so clients refresh it rather than showing Honcho as
  signed out after an hour. Tool calls now respond with a single JSON body
  instead of an SSE stream. API key errors are unchanged.
- A request carrying an expired or unknown `mcp-session-id` returns HTTP 404
  instead of 400, the Streamable HTTP signal for a client to start a new
  session. A request with no session header at all still returns 400.
- `bun run deploy` and `bun run deploy:staging` reinstall from the lockfile and
  typecheck before deploying. wrangler bundles whatever is in `node_modules`, so a
  checkout with a stale install shipped the Worker against `@honcho-ai/sdk` 2.2.0.
  `workspace_chat`, the scope tools, `get_conclusions` and `get_derived_conclusions`
  failed; `chat` with `include_evidence` returned `{"content":"None"}`; and `scope` /
  `sessions` recall bounds and conclusion attribution were silently dropped.
- `chat` with `include_evidence` reports an error when the server's Honcho SDK
  is older than 2.5.0, instead of answering `{"content":"None"}`. An older SDK
  drops the option and returns the bare answer.

## [3.1.0] - 2026-10-07

### Added

- Optional Sentry error reporting for the Worker, HTTP, and stdio hosts, enabled by
  setting `SENTRY_DSN`. Unset, it is a no-op.

### Fixed

- Every tool that writes sets `readOnlyHint: false` explicitly. Leaving it unset let
  clients that default a missing hint to read-only treat write tools as reads (#1262)

## [3.0.2] - 2026-09-29

### Added

- The remaining read tools take the scope options the API and SDKs accept
  (Honcho v3.1.0+), so a client can use scopes end to end over MCP.
  `create_session` takes `scopes`, `get_representation` takes `scope` or
  `sessions`, and `search` takes `scope` (rejected alongside `session_id`).
  `get_session_context` takes `peer_target`, `peer_perspective`, `scope`, and
  `limit_to_session`, and returns `peer_representation` and `peer_card` when a
  target is given.

## [3.0.1] - 2026-09-22

### Added

- `list_peers` takes `page`, `size` (max 100) and `reverse`, so a client can
  walk past the first page of peers.
- Every tool carries MCP annotations: a title, and `readOnlyHint` or
  `destructiveHint`, so hosts can label tools and tell reads from writes.

### Changed

- The server instructions describe two modes. Recall mode only reads
  (`chat`, `workspace_chat`, `search`, and the other read tools) and is the
  default. Memory-store mode sets up sessions and records messages, and agents
  are told to use it only when the user asks for the conversation to be
  recorded. The per-tool listings are gone, since tool descriptions already
  carry them.

### Fixed

- `chat` and `workspace_chat` no longer fail when the answer takes more than
  10 seconds on the HTTP host (Bun's idle timeout dropped the connection) or
  more than 60 seconds on any host (the SDK timed out and retried the chat).
  Honcho API requests now time out after 5 minutes, configurable with
  `HONCHO_TIMEOUT_MS`.

## [0.2.0] - 2026-09-17

### Added

- Conclusion attribution (Honcho v3.2.0+). `list_conclusions` and
  `query_conclusions` now return `level`, `source_ids` and `times_derived`
  alongside the content the server was already sending, so a client can tell an
  extracted fact from a dreamed one and see what a derived conclusion rests on.
- `get_conclusions` fetches conclusions by ID from anywhere in the workspace,
  with no observer/observed pair required, and reports which of the requested
  IDs no longer exist. Feed it a conclusion's `source_ids` to walk a reasoning
  chain down to the explicit facts underneath it.
- `get_derived_conclusions` walks the same edge upward, listing what was built
  on top of a given conclusion — worth checking before deleting or correcting
  one.
- `include_evidence` on `chat` and `workspace_chat` (Honcho v3.2.0+). Opting in
  returns the answer together with the conclusions and messages the agent read
  and the tools it called, for auditing what an answer was built from. Evidence
  is collated from what the agent accessed rather than reported by the model, so
  it over-reports and costs no extra model tokens. Without the flag both tools
  return the bare answer exactly as before.
- Paging and filtering on `list_conclusions`: `page`, `size`, `reverse`,
  `session_id`, and a `filters` passthrough. Previously it always returned the
  first page of 50 with no way to narrow it.

### Changed

- Requires `@honcho-ai/sdk` 2.5.0 (was 2.4.0), which carries the attribution
  fields and the evidence-bearing chat response.

## [0.1.1] - 2026-09-11

### Added

- Scope membership tools: `create_scope`, `add_sessions_to_scope`,
  `remove_session_from_scope`, and `get_scope_status` (Honcho v3.1.0+), so
  clients can provision recall boundaries instead of only reading them.

## [0.1.0] - 2026-09-09

### Added

- Scopes: `list_scopes`, `get_scope_sessions`, and `scope`/`sessions` on `chat` (Honcho v3.1.0+)
- Pagination on `list_sessions` and `get_session_messages`
- `workspace_chat` for reasoned questions across all peers (Honcho v3.1.0+)
- Every Honcho request carries `X-Honcho-Host: honcho-mcp/<version>`.
  `X-Honcho-Plugin` is the caller's `User-Agent`, verbatim (absent on stdio
  and when the caller sends none). `X-Honcho-Agent-Model` is never sent.
