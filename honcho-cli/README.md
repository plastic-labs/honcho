```
██╗  ██╗ ██████╗ ███╗   ██╗ ██████╗██╗  ██╗ ██████╗
██║  ██║██╔═══██╗████╗  ██║██╔════╝██║  ██║██╔═══██╗
███████║██║   ██║██╔██╗ ██║██║     ███████║██║   ██║
██╔══██║██║   ██║██║╚██╗██║██║     ██╔══██║██║   ██║
██║  ██║╚██████╔╝██║ ╚████║╚██████╗██║  ██║╚██████╔╝
╚═╝  ╚═╝ ╚═════╝ ╚═╝  ╚═══╝ ╚═════╝╚═╝  ╚═╝ ╚═════╝
```

# honcho-cli

A terminal for [Honcho](https://honcho.dev) — memory that reasons.

## Install

As a standalone tool (recommended):

```bash
uv tool install honcho-cli
```

## Quick Start

```bash
honcho init                 # confirm/set apiKey + Honcho URL in ~/.honcho/config.json
honcho start --setup basic  # local stack: LLM provider key + Docker
honcho doctor               # verify config + connectivity
honcho install              # find your AI agents and add Honcho to them
honcho                      # show banner + command list
```

`honcho init` writes `apiKey` and `environmentUrl` to the top-level of `~/.honcho/config.json` (the same file other Honcho tools — plugins, host integrations — share) so the CLI can call a Honcho server. If both are present, it confirms them with you; if either is missing (or you decline), it prompts and writes them back. Host-specific entries under `hosts` are left untouched. It does **not** set the LLM provider key the local deriver needs — that is `honcho start --setup` (or `LLM_*_API_KEY` in the environment).

Per-command scoping (workspace / peer / session) is handled via `-w` / `-p` / `-s` flags or `HONCHO_*` env vars — not persisted as CLI defaults.

### Local stack

`honcho start --setup basic` runs a personal Honcho server on your machine (API, deriver, Postgres, Redis) via Docker. The wizard writes the LLM provider key into the profile `.env` — `honcho init` cannot do this; its `apiKey` is for calling a Honcho server, not for deriver/dialectic inference. You can also pass `LLM_OPENAI_API_KEY`, `LLM_ANTHROPIC_API_KEY`, or `LLM_GEMINI_API_KEY` in the environment and skip `--setup`. Stack files live under `~/.honcho/profiles/local/` and are not committed to a project.

On first start, the CLI pulls `ghcr.io/plastic-labs/honcho:latest` and **pins that digest** in `profile.json`, then copies the image's `config.toml.example` to `config.toml` in the same directory. `honcho start` never overwrites `config.toml` after that — including when you re-pin the image. Delete the file yourself if you want a fresh copy from a new image.

Pass `--setup basic` or `--setup advanced` for an interactive wizard that writes curated LLM/feature overrides into the profile `.env` (env wins over `config.toml`). TTY only; re-runnable. `basic` asks provider + chat model; `advanced` also covers embeddings, deriver/dialectic models, dreams, and snappy deriver flush. Everything else stays in `config.toml`.

`honcho start` does **not** change `environmentUrl` in `~/.honcho/config.json` (that file is shared with plugins). To talk to the local stack for one command:

```bash
HONCHO_BASE_URL=http://127.0.0.1:8000 honcho workspace list
```

To make local the default, run `honcho init --base-url http://127.0.0.1:8000`.

```bash
honcho start --setup basic
honcho start --setup advanced
honcho status
honcho stop            # keep data
honcho stop --wipe     # also delete volumes
```

Run the current checkout natively on macOS or Linux with Python 3.13+:

```bash
uv sync --all-packages
uv run --all-packages honcho start --backend native --profile development \
  --dependencies docker
uv run --all-packages honcho status --profile development --json
uv run --all-packages honcho stop --profile development
```

This runs the checkout's API and deriver through `python -m src.runtime`, using
the same interpreter as the CLI. `--source /path/to/honcho` selects a checkout;
the default searches the current directory and its parents. Docker supplies only
PostgreSQL/pgvector and Redis, and migrations run once before services start.
With `--dependencies external` (the initial default), set `DB_CONNECTION_URI` and
any cache settings yourself. External databases are migrated only with `--migrate`.
Provider settings come from the environment, profile `.env`, checkout `.env`,
profile `config.toml`, and checkout `config.toml`, in that order. Native startup
does not rewrite checkout configuration. `--setup basic` also works for native profiles.

Each profile keeps its backend, logs, process ownership, and launch identity.
`status --json` reports the source path, version, commit, dirty state at launch,
Python executable, dependency endpoints, and API/deriver process state. Start is
detached; a failed child stops its siblings, and failed startup cleans up owned
processes and containers. Stop preserves Docker volumes and leaves external
dependencies running. Use separate profiles for Compose and native stacks.
Native `--mode processes` is the supported topology; `--api-workers` controls API
workers. Embedded mode and installed server wheels follow the lifecycle and
packaging work. The base CLI still supports Python 3.11+ for remote/Compose use.

Use deterministic local providers with either backend:

```bash
uv run --all-packages honcho start --backend native --profile mock-native \
  --dependencies docker --providers mock
honcho start --backend compose --profile mock-compose --providers mock
```

The native backend requires `honcho-mock-provider` in the current environment
(`uv sync --all-packages` in a checkout, or the CLI's `mock` extra). Compose runs
the provider from the selected Honcho image and requires Compose 2.30+ for raw
environment files. An immutable local image ID (`--image sha256:...`) can be used
to verify a locally built image.

The preset replaces reasoning, embedding, and fallback credentials and endpoints,
uses PostgreSQL vector storage, and disables telemetry, Sentry, and Langfuse.
Startup validates these settings before the API and deriver run. The mock only
generates synthetic content and hash-derived embeddings; use lexical assertions
when checking recall. Live profile credentials are preserved. Stop before
changing `--providers`; subsequent starts remember the selected preset.

## Commands

### Onboarding

| Command | Description |
|---------|-------------|
| `honcho init` | Confirm/set `apiKey` + `environmentUrl` in `~/.honcho/config.json`. |
| `honcho start` | Start a local Honcho stack (API, deriver, Postgres, Redis). Requires Docker and a cloud LLM key. `--setup basic` / `--setup advanced` runs an interactive config wizard (TTY only). Does not change `environmentUrl`. |
| `honcho stop` | Stop the local stack. `--wipe` also deletes volumes. |
| `honcho status` | Show every local stack (or `--profile` for one). |
| `honcho doctor` | Health check: config, connectivity, workspace, peer, queue |
| `honcho install` | Find the AI agents on this machine, show which already have Honcho, and pick which to add it to. Claude Code, Hermes, OpenClaw and Pi get their Honcho plugin and Codex the Honcho MCP server, each through the agent's own commands and the API key in `~/.honcho/config.json`. Other agents link to their setup guide; `honcho install grok-bot` copies a prompt to paste into a Grok Bot. `honcho install all` or `honcho install <id>...` skips the picker; `--list` only reports. |

### Workspaces

| Command | Description |
|---------|-------------|
| `honcho workspace list` | List accessible workspaces |
| `honcho workspace create <id>` | Create or get a workspace |
| `honcho workspace inspect` | Peers, sessions, config for a workspace |
| `honcho workspace outline` | A short text map of the workspace: recent peers, scopes and sessions, ready to paste into a prompt. `--full` lists every one, with exact times |
| `honcho workspace chat <query>` | Query the dialectic across all peers (optional `-s` / `--scope` / `--reasoning`) |
| `honcho workspace search <query>` | Search messages across workspace |
| `honcho workspace queue-status` | Deriver queue status (filter with `--observer` / `--sender`) |
| `honcho workspace replay --from <id> --to <id>` | Copy a workspace by re-sending its messages, so the destination derives its own memory. `--to-url` / `--from-url` for another instance, `--num-sessions N` for the N most recently active sessions, `--dry-run` to preview |
| `honcho workspace delete <id>` | Delete a workspace. Use `--dry-run` to preview, `--cascade` to also delete sessions, `--yes` to skip the confirm prompt |

### Peers

| Command | Description |
|---------|-------------|
| `honcho peer list` | List peers in the workspace |
| `honcho peer create <id>` | Create or get a peer |
| `honcho peer inspect <id>` | Card, session count, recent conclusions |
| `honcho peer card <id>` | Raw peer card content |
| `honcho peer chat <query>` | Query the dialectic about a peer (peer via `-p` / `HONCHO_PEER_ID`; optional `--scope` / `--sessions`) |
| `honcho peer representation <id>` | Formatted representation |
| `honcho peer search <query>` | Search a peer's messages (peer via `-p` / `HONCHO_PEER_ID`) |
| `honcho peer get-metadata <id>` / `set-metadata` | Metadata operations |

### Sessions

| Command | Description |
|---------|-------------|
| `honcho session list` | List sessions in the workspace (filter with `--peer/-p`) |
| `honcho session create <id>` | Create or get a session (optionally `--peers` to add peers, `--metadata`) |
| `honcho session inspect <id>` | Peers, message count, summaries, config |
| `honcho session view <id>` | Transcript table (`--last N`, `--page N --size M`, `--all`, `--reverse`, `--ids`, `-p`) |
| `honcho session context <id>` | What an agent would see |
| `honcho session summaries <id>` | Short + long summaries |
| `honcho session receipt <receipt-id> <id>` | A message write's receipt: whether its background work is done (`--wait SECONDS` to wait for it) |
| `honcho session peers <id>` / `add-peers` / `remove-peers` | Peer management |
| `honcho session search <id> <query>` | Search messages in a session |
| `honcho session representation <id>` | Peer representation in a session |
| `honcho session get-metadata <id>` / `set-metadata` | Metadata operations |
| `honcho session delete <id>` | Destructive; requires `--yes`. `--dry-run` shows what would be deleted and deletes nothing |

### Scopes

| Command | Description |
|---------|-------------|
| `honcho scope list` | List scopes in the workspace |
| `honcho scope create <name>` | Create or get a scope (`--sessions id,...` to add members, `--metadata`) |
| `honcho scope inspect <name>` | Metadata, member sessions, backfill summary. Never creates a missing scope |
| `honcho scope sessions <name>` | Member sessions, longest-standing first |
| `honcho scope add-sessions <name> <ids...>` / `remove-session <name> <id>` | Membership; history backfills asynchronously |
| `honcho scope status <name>` | Per-session backfill state — recall is complete once nothing is `pending` |

### Messages

| Command | Description |
|---------|-------------|
| `honcho message list` | List messages in a session (session via `-s` / `HONCHO_SESSION_ID`) |
| `honcho message create <content>` | Create a message (requires `--peer/-p`, session via `-s`) |
| `honcho message get <id>` | Get a single message (session via `-s` / `HONCHO_SESSION_ID`) |

### Conclusions (observations)

| Command | Description |
|---------|-------------|
| `honcho conclusion list` | List conclusions (filter with `--observer` / `--observed`) |
| `honcho conclusion search <query>` | Semantic search (filter with `--observer` / `--observed`) |
| `honcho conclusion create` | Create a conclusion |
| `honcho conclusion delete <id>` | Delete a conclusion. `--dry-run` shows what would be deleted and deletes nothing |

### Dreams (Representation History)

| Command | Description |
|---------|-------------|
| `honcho dream list` | Dreams in the workspace, newest first (`-p` for dreams about one peer, `--observer` for one representation) |
| `honcho dream inspect <id>` | What one dream changed: conclusions created (with what each was derived from), conclusions removed, and the peer card before and after |

### Ingest (auto workspaces, experimental)

Import a connector's export, review what it became, and fix it before anything is derived. Exclusions made before `ingest derive` apply to what is derived; after it, they only affect records released later.

These commands are experimental: they may change or stop working without notice, and aren't ready for production use. They're off by default and run only with `HONCHO_EXPERIMENTAL=1` set; without it they exit 1 and say how to turn them on.

```bash
export HONCHO_EXPERIMENTAL=1
honcho workspace create acme --auto
honcho ingest import records.jsonl -w acme      # stored, not derived
honcho ingest status -w acme                     # numbered peers and sessions
honcho ingest suggestions -w acme                # accounts that look like one person, with why
honcho ingest suggestions accept 1 --reset -w acme   # accept one: reset and link,
honcho ingest import records.jsonl -w acme       #   then import again
honcho ingest link 1 2 --reset -w acme          # or link two peers yourself: reset and link,
honcho ingest import records.jsonl -w acme       #   then import again
honcho ingest status -w acme                     # numbers change after a reset
honcho peer exclude "Usage Stats" -w acme        # a bot the source didn't flag
honcho session exclude 12 -w acme                # a noisy channel (a reset deletes sessions, so exclude after it)
honcho ingest derive -w acme --watch
```

| Command | Description |
|---------|-------------|
| `honcho workspace create <id> --auto` | Create an auto workspace, which ingest writes to (only a new workspace can be made auto) |
| `honcho ingest import <file>` | Import ingest records, one per line (`-` for stdin); not derived unless `--derive now` (`--derive auto`: not during the dry run, then as they arrive). Safe to run again: stored records come back as duplicates. During the dry run, a record sent again with a later `revised_at` replaces it, and a line `{"op": "delete", ...}` deletes one. Bot records no person replied to or mentioned the bot about are held back (`--bots interacted`, the default; `--bots all` imports them). `--check` validates every line and sends nothing, with no workspace or credentials needed |
| `honcho ingest from [<source> ...]` | Run an installed connector and import what it reads, as `import` does (deriving later, holding back unanswered bot records per container, unless the source sets its own `--bots` default, as granola does). With no source, lists the installed ones; `honcho ingest from <source> --help` shows a source's own options. `--follow` (discord, slack, github, linear, granola) catches up from the position saved in Honcho, then follows the source live until stopped, deriving `auto`; `--bot-window` sets how many minutes a bot record waits for a person (60). Connectors register under the `honcho.ingest_sources` entry point: see [Writing an Exporter](https://docs.honcho.dev/v3/contributing/experimental/ingest-exporters) |
| `honcho ingest status` | Records by derivation state, tokens waiting, and the peers and sessions the import created, numbered, most records first; and the sources connectors follow, with each one's last sync |
| `honcho ingest derive` | Release every deferred record for derivation; `--watch` follows the queue until it finishes |
| `honcho peer exclude/include <ref>` | Stop (or resume) deriving about an imported peer: `observe_me` off. `<ref>` is a number from `ingest status`, an ID, or a display name |
| `honcho session exclude/include <ref>` | Stop (or resume) deriving from an imported session; it is still summarized |
| `honcho ingest reset` | Delete the imported sessions and their messages, to import again; peers, exclusions and links stay. Asks first (`--yes` to skip) and waits for the deletion |
| `honcho ingest link <ref> <ref>...` | Treat several imported peers as one, from the next import on: every account of the others maps to the first (`--keep <peer-id>` keeps any peer). Nothing imported moves, so `--reset` resets the import first, finding the peers before the reset so their numbers stay right |
| `honcho ingest unlink <peer> <account>` | Take a linked account back out (`<account>` = its ID, display name, or `SOURCE:ID`); `--reset` as for link |
| `honcho ingest release <ref>...` | After the dry run, write a held peer's records: a new account the workspace hadn't seen, waiting for review. To put a held account on someone already there, `ingest link` them instead |
| `honcho ingest discard <ref>...` | Drop a held peer's records, and every later record from those accounts |
| `honcho ingest suggestions` | Refresh and list, numbered, the accounts that look like one person, with the evidence (the same email, "I'm X on GitHub", names only they share, linking their own work). Each has a label, the stage that made it and its confidence: `rules:high` ones can be accepted at a glance; `rules:low` ones need a look. `--no-refresh` lists without refreshing; `--only <label>`, `--status` filter. Run it after importing, before a reset |
| `honcho ingest suggestions accept <n or label>...` | Accept suggestions: link each one's accounts, as `ingest link` does. A label, such as `rules:high`, takes every open one with it; `--keep` the peer to keep. `--reset` resets the import first, then import again |
| `honcho ingest suggestions dismiss <n>...` | Dismiss suggestions; a refresh never brings them back |

### Config

| Command | Description |
|---------|-------------|
| `honcho config` | Show current config (API key redacted) |

## Agent Usage

All commands output JSON when stdout isn't a TTY, or when `--json` is forced.
Collection commands emit JSON arrays, and single-resource commands emit JSON objects:

```bash
honcho peer list --json
honcho workspace inspect --json | jq '.peers'
honcho doctor --json              # machine-parseable health checklist
```

Errors are structured:

```json
{
  "error": {
    "code": "PEER_NOT_FOUND",
    "message": "Peer 'abc' not found in workspace 'my-ws'",
    "details": {"workspace_id": "my-ws", "peer_id": "abc"}
  }
}
```

Non-interactive onboarding:

```bash
# Pre-seed via flags / env vars; init still prompts for anything missing
HONCHO_API_KEY=hch-v3-xxx honcho init --base-url https://api.honcho.dev
```

## Agent skill

`honcho-cli` ships with a skill that teaches agents the right commands and conventions for inspecting and debugging a Honcho deployment. Install it anywhere skills are accepted (Claude Code, other skill-aware agents):

```bash
npx skills add plastic-labs/honcho
```

The picker lists every skill for Honcho — select `honcho-cli` .

## Environment Variables

All `HONCHO_*` env vars work at runtime — no config file required.

Precedence (highest first): **flag → env var → config file → default**.

| Variable | Flag | Description |
|----------|------|-------------|
| `HONCHO_API_KEY` | `--api-key` (init) | Admin JWT |
| `HONCHO_BASE_URL` | `--base-url` (init) | API URL |
| `HONCHO_WORKSPACE_ID` | `-w` / `--workspace` | Workspace scope |
| `HONCHO_PEER_ID` | `-p` / `--peer` | Peer scope |
| `HONCHO_SESSION_ID` | `-s` / `--session` | Session scope |
| `HONCHO_JSON` | `--json` | Force JSON output (`1` / `true`) |
| `HONCHO_NO_UPDATE_CHECK` | — | Disable the once-a-day upgrade notice (`1` / `true`) |
| `HONCHO_PROFILE` | `--profile` (start/stop/status) | Local stack profile (default: `local`) |
| `HONCHO_FROM_URL` / `HONCHO_FROM_API_KEY` | `--from-url` (workspace replay); the key has no flag | Source instance, when it is not the configured one |
| `HONCHO_TO_URL` / `HONCHO_TO_API_KEY` | `--to-url` (workspace replay); the key has no flag | Destination instance, when it is not the configured one |
| `LLM_OPENAI_API_KEY` | — | Provider key for `honcho start` (also `LLM_ANTHROPIC_API_KEY`, `LLM_GEMINI_API_KEY`) |

```bash
# Per-command flags
honcho peer card -w prod -p user

# Or export once per shell
export HONCHO_WORKSPACE_ID=prod
export HONCHO_PEER_ID=user
honcho peer card

# One-off against a different server
HONCHO_BASE_URL=http://localhost:8000 honcho workspace list

# CI/CD — env vars only, no config file needed
export HONCHO_API_KEY=hch-v3-xxx
export HONCHO_BASE_URL=https://api.honcho.dev
honcho workspace list
```

## Configuration

The CLI shares `~/.honcho/config.json` with sibling Honcho tools. It owns two
top-level keys: `apiKey` and `environmentUrl` (the full Honcho API URL, e.g.
`https://api.honcho.dev` or `http://localhost:8000`). Everything else at the
top level — `hosts`, `sessions`, `saveMessages`, `sessionStrategy`, etc. —
is left untouched.

```json
{
  "apiKey": "hch-v3-...",
  "environmentUrl": "https://api.honcho.dev",
  "hosts": { "claude_code": { "...": "..." } }
}
```

`workspace_id` / `peer_id` / `session_id` are per-command only — never
persisted to the config file.

## Development

Install from source in editable mode so changes are picked up live:

```bash
git clone https://github.com/plastic-labs/honcho
cd honcho
uv tool install --force --editable --from ./honcho-cli honcho-cli
```

Re-run any time — changes to `honcho-cli/src/` are reflected immediately without reinstalling.

## License

MIT
