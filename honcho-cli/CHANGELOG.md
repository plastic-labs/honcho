# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/)
and this project adheres to [Semantic Versioning](http://semver.org/).

## [Unreleased]

### Added

- `honcho workspace outline` prints a short text map of the workspace: its recently active peers, scopes and sessions, with counts and times. `--full` lists every one, with exact times, and `--json` prints the rows as data. A server without workspace outlines is an `UNSUPPORTED_SERVER` error. Raise the `honcho-ai` minimum with the release that adds `Honcho.outline()` (#1792)
- `honcho ingest status` lists the peers held for review in a section of their own, with their accounts, held records and how long they've been held, and says how to link, release or discard them: the peers list shows only the 50 with the most records, which can leave a held peer out. `--json` adds `held_peers`. (#1773)
- `honcho install` finds Google Antigravity and links to its setup guide, a community plugin (#1812)
- `--dry-run` on `honcho session delete` and `honcho conclusion delete` shows how many messages and conclusions would go, and their confirmation prompts show it too. `honcho workspace delete --dry-run` adds the counts, and says when active sessions would block the delete without `--cascade`. A server too old for `dry_run` is never sent one: `--dry-run` is an error there, and `workspace delete --dry-run` lists the sessions as before. Raise the `honcho-ai` minimum with the release that adds `delete(dry_run=True)`
- The `session delete` and `conclusion delete` prompts, and every `--dry-run` (`workspace delete` too), stop with `DELETED_WITHOUT_CONFIRMATION` and exit 1 when the server ignored the dry run and deleted, instead of asking to confirm a delete that already happened or printing a preview

### Changed

- `honcho ingest derive` names the dry runs it ends, from the estimate, instead of warning that any derive ends the dry run of the whole workspace: with `--source`, that source's instances, and the other sources stay in theirs. `honcho ingest status` shows which sources are still in their dry run
- `honcho ingest suggestions` and the status count leave out open same-peer suggestions whose accounts are already one peer, on a server that does; `--include-linked` lists them. (#1773)
- The ingest commands list imported peers through `ingest_peers()` (`GET /ingest/peers`), so the CLI needs the honcho-ai release that renames `ingest_people()` and a server with `/ingest/peers`; raise its `honcho-ai` minimum with that release. `honcho ingest status` lists peers rather than people (its `--json` key is `peers`), and a reference that names no imported peer is `PEER_NOT_FOUND` (was `PERSON_NOT_FOUND`); run `honcho ingest status` again after upgrading so `link 1 2` numbers resolve. `honcho ingest decisions --person` is `--peer`, as the API calls it (#1759)
- `honcho ingest status` shows derived and failed records next to queued ones, and `honcho ingest derive --watch` follows the workspace's released records ("48 derived · 10 to go") instead of every queued work unit, ending with how many were derived and failed once the queue is empty too. Against a server that doesn't report derived records it follows the queue as before (#1762)
- `honcho ingest` says same peer for the same-person suggestion kind: `ingest status` lists "2 same peer (1 high)", `--kind same_peer` replaces `--kind same_person`, and suggestion and decision output use the new kind (#1765)

### Fixed

- Commands that only read or delete no longer create the workspace they're pointed at. The SDK get-or-creates the workspace before its first request, so `honcho workspace chat`, `peer list` or any other read with a mistyped `-w` created an empty workspace and answered from it. A missing workspace is now a `WORKSPACE_NOT_FOUND` error. `honcho message list` and `get`, `honcho conclusion list`, `search` and `delete`, and `honcho session remove-peers` no longer create a missing session or peer either, and `honcho doctor` reports a missing workspace or peer instead of creating it. A key that can't list workspaces skips the check and gets the server's answer; with one, `honcho workspace inspect` can still create its own workspace, and `honcho peer chat` a missing peer

## [0.8.0] - 2026-12-14

### Added

- `honcho session receipt RECEIPT_ID [SESSION_ID]` shows a message write's receipt: its overall status (`pending`, `applied`, `failed` or `erased`) and how each representation and summary tier its work covers ended. `--wait SECONDS` waits for the work to end first, and prints the receipt as last read, still `pending` if the time ran out. `applied` means stored, not necessarily searchable yet. A receipt the session doesn't have, or one past retention, is a `RECEIPT_NOT_FOUND` error (#1720)
- `honcho message create` prints the write's `receipt_id`, for `honcho session receipt` (#1720)
- `honcho ingest decisions --record ID` lists the decisions about the account that wrote one record, which say why it is on its person. An ID that isn't in the workspace is a `RECORD_NOT_FOUND` error. The log shows `promoted` and `dropped` entries, and a dropped link shows the person its accounts went back to (#1667)
- `honcho ingest estimate` shows the tokens deriving will use, per source: the first import (records and tokens waiting to be derived) and tokens per month at the pace of the last 7 and 30 days (`--days` to change the windows), marked `*` when a source has less history than the window. Only what will be modeled is counted. `--source` and `--source-instance` narrow it; `--json` prints the server's response (#1703)
- `honcho ingest derive --source NAME` (with `--source-instance`) derives one source: every session holding its waiting records, whole (#1703)
- `honcho ingest release REF...` and `honcho ingest discard REF...`: after the dry run, a new account's records are held for review; release writes a held person's records, discard drops them now and later. `honcho ingest status` says how many records are held and adds a `held` column to the people table (#1684)
- `honcho doctor`'s queue health line and `honcho ingest derive`'s progress line show failed work units, which the server no longer counts as done (#1702)
- A source for `honcho ingest from` can set `bots`, its own `--bots` default, for a source whose bot records are its content rather than noise nobody answered, such as a meeting notetaker's summaries. `--bots` given on the command line still wins (#1694)
- `honcho peer list` shows each peer's `merged_into`, the peer an ingest link merged it into (a table column only when some peer was merged), and `honcho peer inspect` shows it too (#1691)

### Changed

- Requires `honcho-ai>=2.12.0`, the SDK release with the ingest estimate, release and discard methods the new commands call
- `honcho ingest derive` shows the estimate and asks `Derive N records (T tokens)?` before releasing anything, warning while the dry run is on that any derive ends it for the whole workspace. It releases only what the estimate counted, so records arriving while you read it wait for the next derive. `--yes` skips the question; with `--json` or without a terminal it is required (`CONFIRMATION_REQUIRED` otherwise), so a script that ran `honcho ingest derive` adds `--yes`. Experimental commands may change like this (#1703)
- `honcho ingest status` says `First import: T tokens to derive` with the tokens that will be modeled, from the estimate, instead of every waiting token. Against a server without the estimate it shows the old line (#1703)

### Fixed

- `honcho session delete` and the read-only session and peer commands (`session inspect`, `view`, `context`, `summaries`, `peers`, `search`, `representation`, `get-metadata`, `session list --peer`, and `peer inspect`, `card`, `chat`, `search`, `get-metadata`, `representation`) no longer create a session or peer that does not exist. A missing one is a not-found error (`SESSION_NOT_FOUND`, `PEER_NOT_FOUND`), raised before `session delete` asks for confirmation. A key scoped to a peer or session, which cannot list them, is not checked and gets the server's answer (#1734)
- `honcho workspace delete` no longer creates a workspace that does not exist, which it did before asking for confirmation and on `--dry-run`. A missing workspace is a `WORKSPACE_NOT_FOUND` error and nothing is created. With a key that cannot list workspaces, the dry run says it could not confirm the workspace exists (#1685, #1732)

### Fixed

- `honcho init`, `honcho install` and a token refresh no longer overwrite `~/.honcho/config.json` when it isn't valid JSON. The file also holds every Honcho plugin's settings and credentials (`hosts.*`), and the CLI used to read a broken file as empty and write its own keys over it, which erased them. `init` and `install` now exit 1 with a `config_unreadable` error naming the line and column, and change nothing. A token refresh warns and keeps the new token for the current command only. The CLI also writes the file through a temp file and a rename, so a crash can't leave it half-written

## [0.7.0] - 2026-12-04

### Added

- Experimental, off unless `HONCHO_EXPERIMENTAL=1` is set: the `honcho ingest` commands, `peer`/`session` `exclude` and `include`, and `workspace create --auto` below. They're labeled "Experimental" in help, may change or stop working without notice, and without the variable exit 1 with an `EXPERIMENTAL` error
- `honcho ingest import FILE`, `honcho ingest status` and `honcho ingest derive`: import a connector's export (`records.jsonl`, one ingest record per line, or `-` for stdin) into an auto workspace, review what it became, and derive it. `import` stores records without deriving them unless `--derive now` is passed, reports created, duplicate and rejected records, and can be run again safely. `status` shows records by derivation state and the tokens waiting to be derived, and numbers the people and sessions the import created, most records first, with each person's source accounts and whether each is modeled. `derive` releases every deferred record; `--watch` follows the queue until derivation finishes. Needs a workspace or admin key and an auto workspace
- `honcho ingest from <source>`: runs an installed connector (registered under the `honcho.ingest_sources` entry point) and imports what it reads the way `ingest import` does, one container at a time. With no source it lists the installed ones; `honcho ingest from <source> --help` shows the source's own options. It checks the workspace is an auto workspace before reading
- `honcho ingest import FILE --check`: validates every line against the ingest record format and reports the invalid ones, counts by source, containers and authors, and how many bot records an import would hold back. Sends nothing and needs no workspace or credentials
- `honcho ingest import` holds back bot records no person interacted with: kept only when a person replied in their reply chain or @-mentioned the bot in the same conversation (`--bots interacted`, the default). `--bots all` imports every record, `--bots none` no bot records; the summary reports how many were held back
- `honcho peer exclude/include` and `honcho session exclude/include`: before `ingest derive`, stop deriving about an imported person (`observe_me` off) or from an imported session (reasoning off; it is still summarized). They take a number from the last `ingest status`, an ID, or a display name that matches one imported person or session; a name that matches none is an error, never a new peer or session
- `honcho ingest link`, `honcho ingest unlink` and `honcho ingest reset`: when one person shows up as several accounts in a dry run, `honcho ingest link 1 24 --reset` resets the import (deleting the imported sessions and waiting; people, exclusions and links stay), maps every account of the others to the first, and asks you to import again. A link never moves what was already imported. People are found before the reset, so the numbers from `ingest status` stay right. `--keep <peer-id>` keeps any peer, `unlink` takes one account back out the same way, and `reset` runs on its own
- `honcho workspace create NAME --auto` creates an auto workspace. An existing workspace that isn't auto can't be made auto, and the command says so
- `honcho doctor` shows the server's experimental features that are on, from `GET /v3/experimental`; a server without that listing fails no check
- A server's 405 (a feature it has off, such as an experimental one) is a `FEATURE_DISABLED` error carrying the server's message, which names the setting that turns it on, rather than a generic `API_ERROR`
- `honcho ingest suggestions`: refreshes and lists, numbered, the accounts across sources that look like one person, with the evidence. Each is labelled with the stage that made it and its confidence (`rules:high`, `rules:low`, and `model:high` for a pair the organizer's model groups, or `model:low` when its two accounts are in one source; `--only` filters by label). `accept` links each suggestion's accounts the way `ingest link` does, by number or by label (`accept rules:high`), with `--reset` and `--keep`, and `dismiss` keeps them apart for good. The table shows the person accepting keeps (`keeps`), and with `--status all`, each suggestion's status (#1630, #1670)
- `honcho ingest suggestions` also lists accounts that look like bots their source didn't flag and sessions whose records come mostly from bots, with a `kind` column, and `--kind` lists one kind. Accepting one by number stops modeling it, as `peer exclude` or `session exclude` does, with no reset. A label such as `rules:high` accepts same-person suggestions only unless `--kind` says otherwise. `honcho ingest status` shows the open suggestions by kind (#1630)
- `honcho ingest import` takes edits and deletes during the dry run (before the workspace first derives): a record sent again with a later `revised_at` replaces it, a line `{"op": "delete", ...}` removes it for good, and the summary counts updated and deleted records; `--check` validates deletes too. `--derive auto` stores records for later during the dry run and derives them as they arrive after it. `honcho ingest status` lists the sources connectors follow, with each one's last sync, newest record and last error (#1630)
- `honcho ingest from <source> --follow`: for a source that can (`discord`, `github`), catches up from the position it saved in Honcho, then follows the source live until stopped with Ctrl-C or SIGTERM, when it sends what's pending and saves its position. Records are sent with `--derive auto` unless `--derive` says otherwise. A bot record waits up to `--bot-window` minutes (60) for a person to reply to or mention the bot. A second runner on the same source, or a reset that forgot its position, stops it with a `SYNC_CONFLICT` error. Discord follows new messages, edits and deletes over the live connection; GitHub polls every `--interval` seconds (300) (#1630)
- `honcho ingest suggestions undo N` takes back a link the organizer applied or one you accepted, during the dry run, with its records. `honcho ingest decisions` lists who decided who is who and why, newest first, with `--person` for one person. `honcho ingest suggestions --status applied` lists the links the organizer made, and the open list points to them (#1630)

### Changed

- Requires `honcho-ai` 2.11.0 or later
- `honcho ingest link`, `unlink` and `suggestions accept` move the stored records at once during the dry run and say how many moved; `--reset` is needed only after the dry run (#1630)

### Fixed

- `uvx honcho-cli <command>` runs the CLI. The package now also installs a `honcho-cli` executable alongside `honcho`; before, uvx stopped with "An executable named `honcho-cli` is not provided", so the documented `uvx honcho-cli` and a one-line `uvx honcho-cli install` both failed

## [0.6.0] - 2026-11-10

### Added

- `honcho workspace replay --from <id> --to <id>`: copy a workspace by replaying it. Workspace, peer and session metadata and configuration, session membership and scopes are copied, then every message is re-sent in order with its original `created_at`, so the destination derives its own conclusions, summaries and peer cards; nothing derived is copied. `--from-url` / `--to-url` (and `HONCHO_FROM_API_KEY` / `HONCHO_TO_API_KEY`) put either side on another Honcho instance, and the configured credentials are never sent to an instance they were not issued for. `--num-sessions N` replays only the N sessions with the most recent message, `--dry-run` reads both sides without writing and says, for each session, whether a replay will create it, resume it, find it up to date, or skip it as a conflict, and a rerun resumes by skipping messages the destination already has. A destination session whose messages differ from the source is left untouched and reported. In a terminal the command prints a short report and the `queue-status` command that shows derivation on the destination; `--json` prints the same facts as one object. Both reports count the conclusions in the source (`not_copied`), because conclusions and peer cards written through the API have no source message and are not recreated. The destination session has the source's current members from its first message, so a peer that joined late observes the whole session. With a workspace-scoped key, a source that has no sessions and no peers is reported as `NOTHING_TO_REPLAY` and is not created. Per-message configuration is not stored by Honcho and cannot be replayed (#1573)

### Fixed

- `honcho --version`, the update check and the `X-Honcho-Host` header report the installed version. `__version__` was a hardcoded string that the 0.5.0 release did not bump, so a 0.5.0 install reported itself as 0.4.0, and the update check told 0.5.0 users that 0.5.0 was available. The version is now read from the installed package metadata (#1571)

## [0.5.0] - 2026-11-05

### Added

- `honcho dream list` and `honcho dream inspect <id>` (Representation History): list the dreams in a workspace, newest first, or the dreams about one peer with `-p`, and see what a dream changed. `inspect` shows the conclusions it created, each with the conclusions it was derived from and where those stand now (current, removed and by which dream, or unavailable once deleted or removed longer ago than history is kept); the conclusions it removed, as they read when removed; and the peer card before and after. A dream past the retention window shows when it was pruned and keeps only the conclusions it created that still exist. Needs a workspace or admin key, and Honcho v3.6.0+ (#1542)

### Changed

- Requires `honcho-ai` 2.9.0 or newer, the first Python SDK with `dreams()` and `get_dream()`

### Fixed

- `HONCHO_API_KEY` wins over a saved OAuth grant, as the documented flag > env > file order says. Before, `HONCHO_API_KEY=<key> honcho workspace list` quietly ran as the saved OAuth identity. A run with an env key no longer refreshes or writes `~/.honcho/config.json`, and an OAuth refresh under `HONCHO_API_KEY` or `HONCHO_BASE_URL` no longer writes those values into it, which had switched every other tool sharing the file to that key's org. A refreshed grant records the host it was refreshed against, and `honcho doctor` names the env key as the credential in use (#1518)

## [0.4.0] - 2026-10-29

### Added

- `source_message_ids` on conclusion output: the messages an explicit conclusion cites as evidence (Honcho v3.5.0+; a count in table mode, the full list in JSON). `conclusion list --cites <message_id>` narrows to the conclusions that cite a message. Null in JSON on servers or SDKs that predate the field (#935)

### Changed

- Requires `honcho-ai` 2.8.0 or newer, the first Python SDK that carries `source_message_ids`

## [0.3.0] - 2026-10-23

### Added

- `honcho install` finds the AI agents on this machine, shows which already have Honcho, and offers a checkbox picker. Claude Code, Hermes Agent, OpenClaw and Pi get their Honcho plugin and Codex the Honcho MCP server and skill, each through the agent's own commands and the API key in `~/.honcho/config.json`. If that file has no `peerName` yet, it asks what agents should call you (default: your OS username) and saves it there for every agent to share. Other agents it finds link to their setup guide, and `honcho install grok-bot` copies a setup prompt for Grok Bot. Run from inside Claude Code or Codex, it sets up that agent without prompting. `honcho install all` or `honcho install <id>...` skips the picker; `--list` and `--json` only report

### Security

- Requires `certifi` 2026.10.19 or newer, the first CA bundle without the emSign root behind the compromised eMudhra intermediates. Upgrading the CLI now upgrades the bundle it verifies TLS with, including under `pip install -U`, which otherwise leaves dependencies alone
- A local stack keeps the Honcho image it pinned on first `honcho start`, so a stack set up before this release can still be running an image with the old bundle. Move to the patched image with `honcho stop`, then `honcho start --image ghcr.io/plastic-labs/honcho:v3.4.1`; data is kept

## [0.2.1] - 2026-10-20

### Fixed

- `honcho session summaries`, `honcho session inspect`, `honcho session context` and `honcho workspace queue-status` emit nested SDK objects (summaries, context messages, per-session queue status) as JSON objects instead of Python repr strings like `"content='...' message_id='...'"` (#1324)

## [0.2.1] - 2026-10-20

### Fixed

- `honcho session summaries`, `honcho session inspect`, `honcho session context` and `honcho workspace queue-status` emit nested SDK objects (summaries, context messages, per-session queue status) as JSON objects instead of Python repr strings like `"content='...' message_id='...'"` (#1324)

## [0.2.0] - 2026-09-21

### Added

- CLI requests carry `X-Honcho-Host: honcho-cli/<version> (<platform>)` so telemetry counts them as CLI traffic rather than direct SDK use (#1181)
- Conclusion attribution on `honcho conclusion list` and `honcho conclusion search` (Honcho v3.2.0+): every row now carries `level`, `source_ids` and `times_derived`, so an extracted fact is distinguishable from a dreamed one. Table output shows a premise count; `--json` keeps the full id list, ready to pipe into `honcho conclusion get` (#952)
- `honcho conclusion get <id>...` fetches conclusions by ID from anywhere in the workspace, with no observer/observed pair required. Feed it a conclusion's `source_ids` to walk a reasoning chain down to the explicit facts underneath it; IDs that no longer exist are reported rather than failing the command (#952)
- `honcho conclusion derived <id>` lists what was built on top of a conclusion — the same edge walked upward. Worth checking before deleting or correcting a fact (#952)
- `--level` on `honcho conclusion list` and `honcho conclusion search`, and `--derived-from` on `honcho conclusion list` (#952)
- `--evidence` on `honcho peer chat` and `honcho workspace chat` (Honcho v3.2.0+): reports the conclusions and messages the dialectic read and the tools it called. Evidence is collated from what the agent accessed rather than reported by the model, so it over-reports and costs no extra model tokens. Messages are summarised per session, since evidence carries their identity but not their text (#1129)

### Changed

- Requires `honcho-ai` 2.5.0 (was 2.4.0), which carries the attribution fields and the evidence-bearing chat response

## [0.1.5] - 2026-09-09

### Added

- `honcho scope` command group: `list`, `create`, `inspect`, `sessions`, `add-sessions`, `remove-session`, `status` (Honcho v3.1.0+) (#1162)
- `honcho workspace chat` for reasoned questions across all peers (Honcho v3.1.0+) (#1150)
- `--scope` on `honcho workspace chat` and `honcho peer chat`, and `--sessions` on `honcho peer chat`, to confine recall (Honcho v3.1.0+) (#1151)

## [0.1.4] - 2026-08-26

### Added

- A TTY notice when a newer `honcho-cli` is on PyPI (`uv tool upgrade honcho-cli`). Skipped in JSON mode; disable with `HONCHO_NO_UPDATE_CHECK`

### Fixed

- `--setup` for openai-compatible writes `EMBEDDING_MODEL_CONFIG__OVERRIDES__BASE_URL` into the profile `.env` alongside `LLM_OPENAI_BASE_URL` (#1068)
- `--setup` API key prompts echo `*` per character so a paste is visibly received instead of a blank getpass field

## [0.1.3] - 2026-08-25

### Added

- `honcho start`, `honcho stop`, and `honcho status` — run a personal Honcho stack in Docker (API, deriver, Postgres, Redis). Profiles live under `~/.honcho/profiles/`. First start pins `ghcr.io/plastic-labs/honcho:latest` by digest and copies the image `config.toml`. Optional `--setup basic` / `--setup advanced` wizard writes LLM overrides to `.env` (#1029)
- `honcho session view` — session transcript table (`--last N`, `--page N --size M`, `--all`, `--reverse`, `--ids`, peer filter via `-p`). Content is shown verbatim, timestamps are normalized to UTC, and the command is read-only: unlike the other session commands it never get-or-creates the session (#1006)

### Fixed

- `honcho message list --last N` no longer stops at the first page of 50 — it walks pages to fill the requested window (#1006)

## [0.1.2] - 2026-07-20

### Added

- Device-code OAuth login for managed Honcho servers. `honcho init` now offers browser-based login (RFC 8628 device authorization grant) when the host advertises the device grant in its OAuth authorization-server metadata; tokens are persisted to `~/.honcho/config.json` and auto-refreshed (#891)
- `HONCHO_CONFIG_DIR` environment variable for pointing the CLI at an alternate config directory (#891)

### Changed

- An OAuth grant now records the host it was minted against and is ignored — neither used nor refreshed — when `base_url` points elsewhere, so a staging grant is never sent to production. A live OAuth token takes precedence over a stored `apiKey`, and a dead grant degrades to the saved key with a warning instead of aborting. Device login no longer deletes the shared `apiKey`, which sibling tools read from the same config file (#891)

## [0.1.1] - 2026-06-15

### Fixed

- Declare `click` as an explicit dependency. The CLI imported `click` directly but relied on it being pulled in transitively, so installs without it on the path could fail at runtime (#787)

## [0.1.0] - 2026-04-20

### Added

- Initial release of `honcho-cli` — a terminal for inspecting and managing a Honcho deployment (#424)
- `workspace`, `peer`, `session`, `message`, `conclusion`, and `config` command groups for managing resources against any Honcho server
- `init` onboarding flow that prompts for and persists connection settings, with flag/env-var pre-seeding for non-interactive use
- Per-command flags, environment variables, and a config file for pointing the CLI at different servers (local, self-hosted, or hosted)
- Rich terminal output and an agent-usage mode for scripting against the CLI
- Documentation and an agent skill for the CLI (#589)
