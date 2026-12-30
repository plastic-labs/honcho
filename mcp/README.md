# Honcho MCP Server

A [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) server for [Honcho](https://honcho.dev). The hosted path is a Cloudflare Worker; the same tools also run over stdio and over Streamable HTTP (`bun src/http.ts`) for Docker and other long-lived process hosts.

## Quickstart: Use the Hosted Server

1. Get an API key at <https://app.honcho.dev>
2. Add Honcho to your Claude Desktop config:

```json
{
  "mcpServers": {
    "honcho": {
      "command": "bunx",
      "args": [
        "mcp-remote",
        "https://mcp.honcho.dev",
        "--header",
        "Authorization:${AUTH_HEADER}"
      ],
      "env": {
        "AUTH_HEADER": "Bearer <your-honcho-key>"
      }
    }
  }
}
```

Every workspace-scoped tool takes a `workspace_id` argument. If you set `X-Honcho-Workspace-ID` on the connection, that value fills `workspace_id` when the argument is omitted. Use `list_workspaces` to discover IDs.

## Naming your client

Set `X-Honcho-Plugin` on the connection to name whatever configured it: `<name>/<version>` for an integration (`cursor-honcho/0.2.0`), or a short slug for a hand-written config (`cursor`). Without it, the server records the caller's `User-Agent`. Optional; nothing changes without it.

## Available Tools

**Workspace:** `list_workspaces` (id, metadata, created_at), `create_workspace` (get-or-create with optional metadata), `inspect_workspace` (aggregates metadata, configuration, and peer/session IDs), `get_workspace_outline` (short text map of the recently active peers, scopes and sessions; workspace or admin key), `search` (semantic search scoped by optional peer/session/scope params), `workspace_chat` (reasoned answer across all peers; optional session / scope recall bounds), `get_metadata`, `set_metadata`

**Peers:** `create_peer`, `list_peers`, `chat` (reasoned answer about one peer; optional session / scope / sessions recall bounds), `get_peer_card`, `set_peer_card`, `get_peer_context`, `get_representation` (optional session / scope / sessions recall bounds)

**Sessions:** `create_session` (optional `scopes` to join at creation), `list_sessions`, `delete_session`, `clone_session`, `add_peers_to_session`, `remove_peers_from_session`, `get_session_peers`, `inspect_session`, `add_messages_to_session` (returns the write's `receipt_id`), `get_receipt` (whether a write's background work has been stored), `get_session_messages`, `get_session_message`, `get_session_context` (optional `peer_target` with `peer_perspective` / `scope` / `limit_to_session` to include a peer's representation and card)

**Scopes:** `list_scopes`, `get_scope_sessions`, `create_scope` (get-or-create with optional metadata), `add_sessions_to_scope`, `remove_session_from_scope`, `get_scope_status` (backfill progress per session)

**Conclusions:** `list_conclusions`, `query_conclusions`, `create_conclusions`, `delete_conclusion`

`delete_session` and `delete_conclusion` take `confirm`. Without `confirm: true` they delete nothing and return how much would be deleted. Call them again with `confirm: true` to delete.

**System:** `schedule_dream`, `list_dreams` and `get_dream` (what each dream changed: created and removed conclusions and the peer card before and after; workspace or admin key), `get_queue_status`

## Architecture

```
src/
  index.ts              # Worker entry point — parse config, delegate to MCP handler
  stdio.ts              # Local stdio host (bun src/stdio.ts)
  http.ts               # Streamable HTTP host (bun src/http.ts / Docker)
  server.ts             # createServer() — registers all tools on an McpServer
  config.ts             # HonchoConfig, parseConfig(), Honcho clients + X-Honcho-* headers
  reader.ts             # HonchoReader, the client read-only tools use: creates nothing
  types.ts              # ToolContext, result helpers
  tools/
    workspace.ts        # inspect, outline, list, search, workspace_chat, metadata
    peers.ts            # CRUD, chat (session / scope / sessions recall bounds), card, context, representation
    scopes.ts           # list/create scopes, scope membership, backfill status
    sessions.ts         # CRUD, peers, messages, inspect, context, clone
    conclusions.ts      # list, query, create, delete
    system.ts           # dreams (schedule, list, inspect), queue status
```

Built on:

- **[agents](https://www.npmjs.com/package/agents)** — `createMcpHandler` for Cloudflare Workers
- **[@modelcontextprotocol/sdk](https://www.npmjs.com/package/@modelcontextprotocol/sdk)** — `McpServer` for tool registration
- **[@honcho-ai/sdk](https://www.npmjs.com/package/@honcho-ai/sdk)** v2 — Honcho TypeScript SDK

## Self-Hosted Honcho

If you run Honcho yourself, point this server at it with `HONCHO_API_URL`.
When unset, requests go to `https://api.honcho.dev`.

`HONCHO_TIMEOUT_MS` caps each Honcho API request (default 300000, 5 minutes).
Raise it if `chat` runs longer than that on your model. A reverse proxy in
front of the HTTP host needs a read timeout at least this long.

**Cloudflare Worker (`bun run dev` / `bun run deploy`):** create `mcp/.dev.vars`:

```
HONCHO_API_URL=http://127.0.0.1:28000
```

For a deployed Worker: `wrangler secret put HONCHO_API_URL`.

To report errors to Sentry, set `SENTRY_DSN` the same way
(`wrangler secret put SENTRY_DSN`). The HTTP and stdio hosts read `SENTRY_DSN`
from the environment. Without it, error reporting is a no-op on every host.

## HTTP host

For Docker or any platform that runs a long-lived process, use the Streamable
HTTP entry instead of the Worker. Clients keep the same `mcp-remote` shape as
`https://mcp.honcho.dev`. Sessions live in process memory — run one instance.

```bash
cd mcp && bun install
HONCHO_API_URL=http://127.0.0.1:8000 bun run http
```

```bash
bunx mcp-remote http://127.0.0.1:3000 \
  --header "Authorization:Bearer <key>"
```

Auth is the `Authorization: Bearer` header (same as the Worker). Established
sessions still require that same bearer. Optional `X-Honcho-Workspace-ID`
fills `workspace_id` when the tool argument is omitted, and optional
`X-Honcho-Plugin` names the caller (see [Naming your client](#naming-your-client)).

`HOST` defaults to `0.0.0.0`, `PORT` to `3000`. `GET /health` is unauthenticated.
MCP is served at `/` and `/mcp`. Idle sessions expire after
`MCP_SESSION_IDLE_MS` (default 30 minutes); `MCP_SESSION_MAX` (default 128)
caps concurrent sessions, and `MCP_SESSION_MAX_PER_KEY` (default 32) caps them
per bearer token. A key at its cap gives up its least recently used idle
session for the new one (that client gets 404 and reinitializes), and gets 429
only when every one of its sessions is busy. Before a session takes a slot, the host checks its token with
`GET /v3/experimental` and answers 401 if Honcho refuses it. A self-hosted
Honcho older than 3.8.0 has no such route, so there the check lets every token
through.

A platform start command is `bun src/http.ts` (or `bun run http` from `mcp/`).
This repo does not ship a `vercel.json`; serverless replicas do not share the
in-memory session map.

### Docker

```bash
docker run --rm -p 3000:3000 \
  -e HONCHO_API_URL=http://host.docker.internal:8000 \
  ghcr.io/plastic-labs/honcho-mcp:latest
```

The image is published for releases after v3.10.0. Its tags follow Honcho server
releases (`:vX.Y.Z`, `:latest`, `:main`), not this package's version. To build it
from this repo instead, run `docker build -t honcho-mcp mcp`.

`docker-compose.yml.example` includes an `mcp` service beside `api` and
`deriver` (`HONCHO_API_URL=http://api:8000`, port `127.0.0.1:3000`).

## Local stdio

For a local Honcho instance, or any MCP client that spawns a process, run the
stdio host. `--cwd` loads `mcp/bunfig.toml` (Markdown loader) from this package.

```bash
cd mcp && bun install

claude mcp add honcho \
  -e HONCHO_API_KEY=hch-your-key-here \
  -e HONCHO_API_URL=http://127.0.0.1:28000 \
  -e HONCHO_WORKSPACE_ID=my-workspace \
  -- bun --cwd "$(pwd)" src/stdio.ts
```

`HONCHO_API_URL` defaults to `https://api.honcho.dev`. `HONCHO_WORKSPACE_ID` is
optional; without it, pass `workspace_id` on each tool call.

## Development

### Setup

```bash
bun install
```

### Local dev

```bash
bun dev
```

### Type-check

```bash
bun run tsc --noEmit
```

### Test locally

Worker (`bun dev`, port 8787) or HTTP host (`bun run http`, port 3000):

```bash
bunx mcp-remote http://localhost:8787 \
  --header "Authorization:Bearer <key>"
```

### Conformance

CI runs the official [MCP conformance suite](https://github.com/modelcontextprotocol/conformance)
against both HTTP hosts. No Honcho key is needed: a stand-in Honcho answers the
token check. Arguments after the host go to the suite.

```bash
bun run conformance worker    # the Worker, under wrangler dev
bun run conformance http      # src/http.ts
bun run conformance http --scenario tools-list
```

Failures for features this server does not have (prompts, resources, logging,
and so on) are listed in `conformance/expected-failures/`. Remove an entry when
its feature lands: the run fails on a listed failure that starts passing.

### Deploy

```bash
bun run deploy              # production
bun run deploy:staging      # staging
```
