# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/)
and this project adheres to [Semantic Versioning](http://semver.org/).

## [Unreleased]

### Added

- `IngestStatusResponse.dry_runs` (`Honcho.ingest_status()`): each source instance and whether its dry run is still on (`IngestSourceDryRun`), and `IngestEstimateSource.dry_run`. Empty and `False` from an older server, where every source shares one dry run
- `Honcho.outline()` (sync and async) returns a `WorkspaceOutline`: `content`, a short text map of the workspace's recently active peers, scopes and sessions to put in an agent's prompt, with `totals` and the same rows as data. `full=True` returns every one, with exact times. Needs a server with workspace outlines; an older one raises `NotFoundError` (#1792)
- `held` on `Honcho.ingest_peers()` (sync and async) lists only the peers with records held for review, and `IngestPeer.held_since` says when each was held. `include_linked` on `ingest_suggestions()` also lists open same-peer suggestions whose accounts are already one peer, which a server with this change leaves out by default. (#1773)
- `since` and `until` on `Honcho.ingest_peers()` (sync and async): each peer's `messages` counts only the records whose message is from that window, and the peers are ranked by that count. A time without a timezone is UTC. Needs a server with the window on `GET /ingest/peers` (#1759)
- `derived` and `failed` on `IngestRecordCounts` (`Honcho.ingest_status().records`): released records whose derivation finished, and those some of whose work failed; `queued` counts only those still in flight on a server that reports them. 0 from an older server (#1762)
- `dry_run=True` on `Session.delete()`, `conclusions.delete()` and `Honcho.delete_workspace()` (sync and async) deletes nothing and returns a `DeletionPreview`: how many sessions, messages and conclusions the delete would remove, and how many peer cards it would clear (`peer_cards`). A self-hosted server too old for `dry_run` would ignore it and delete, so the SDK first reads `/openapi.json` and raises if the option is missing, sending no delete
- `DeletionPerformedError` (a `HonchoError`) is raised when a delete sent with `dry_run` was performed anyway, by a server too old to honor it. It tells a caller the resource is gone, where "`dry_run` unsupported" means nothing was deleted

### Changed

- `filter_bot_records` keeps or holds back a bot's attached file with its message: a record whose `metadata.attachment_of` names another record's `source_id` is no longer judged by itself. Experimental, like the rest of ingest
- `ingest_people()` is `ingest_peers()` (sync and async), and `IngestPerson` is `IngestPeer`, calling `GET /ingest/peers`. `IngestStatus.people`, `people_held` and `people_not_modeled` are `peers`, `peers_held` and `peers_not_modeled`. Rename the calls when upgrading; ingest is experimental (#1759)
- The ingest suggestion and decision kind `same_person` is `same_peer` (`IngestSuggestion.kind`, `IngestDecision.kind`, the `kind` filter of `ingest_suggestions()` and `ingest_accept()`). Needs a server with migration `5ab7c3e19d42` (#1765)

## [2.12.0] - 2026-12-14

### Added

- `as_of` on `peer.chat()`, `peer.chat_stream()`, `Honcho.chat()` and `Honcho.chat_stream()` (sync and async), and on `DialecticParams`: the time the question is asked from, sent as an ISO 8601 string. The answer treats its date as today, so "this week" or "the most recent" count back from it. A time without a timezone is UTC; omitted, it is the current time. It does not limit which messages or conclusions are read (#1710)
- Ingest (experimental): `IngestParticipant.linkable`: `False` for an account that must never be linked with another one (a meeting room's voices), which the server still models. Needs a server that knows the field; an older one ignores it (#1711)
- `QueueStatusResponse.failed_work_units` (and on each session's status): work units that ended in an error, which the server no longer counts as completed. It is 0 from a server that doesn't report it (#1702)
- Ingest (experimental): `ingest_decisions(record_id=...)` lists the decisions about the account that wrote one record, by the `record_id` an ingest result gave it, and `IngestDecision.action` can be `promoted` or `dropped`. Sync and async (#1667)
- Ingest (experimental): `ingest_estimate(days=..., source=..., source_instance=...)` returns the tokens an import will derive, per source instance: the first import (`first_import`) and tokens per month at each window's pace (`pace`), with `as_of` and `dry_run`. `ingest_derive` takes `source`, `source_instance` and `created_before`, sent on every call of its loop; without them it releases everything, as before (sync and async) (#1703)
- Ingest (experimental): `ingest_release(peers)` and `ingest_discard(peers)` (sync and async) write or drop the records of people held for review after the dry run, returning `IngestHoldResult`. `IngestRecordCounts.held` and `.discarded`, `IngestStatusResponse.held_tokens` and `.people_held`, and `IngestPerson.held` count them, and `IngestDecision.action` can be `released` or `discarded`. `OrganizerConfiguration.hold_new_accounts` and `.hold_minutes` set the workspace's hold policy (#1684)
- Ingest (experimental): `Peer.merged_into` (and `PeerResponse.merged_into`) is the ID of the peer a link merged this one into, else `None`, and `peers(exclude_merged=True)` leaves those peers out. Sync and async. `None` on servers that predate it (#1691)
- Write receipts: each `Message` a write returns carries `receipt_id`, and `session.get_receipt(id)` reads the receipt (`WriteReceipt`: an overall `status` of `pending`, `applied`, `failed` or `erased`, and one entry per representation and summary tier the write's work covers). `session.wait_for_receipt(id, timeout=60)` polls it, every 0.5 s backing off to 5 s, until it is no longer pending, and returns the last receipt read, still `pending` if the timeout passed first. `applied` means stored, not necessarily searchable yet. `receipt_id` is `None` on messages read any other way and from a server without receipts. Sync and async (#1720)

### Fixed

- `requires-python` is now `>=3.11`, which is what the SDK already needed: it imports `typing.Self` (3.11+) and its pydantic models use `X | None` annotations (3.10+). Earlier releases claimed `>=3.8` and failed at import on 3.8 to 3.10. Classifiers now list 3.11 to 3.14 (#1692)

## [2.11.0] - 2026-12-04

### Added

- Iterating a list page (`for item in page`, `async for item in page`) reads every page after the first in cursor mode when the server sends `next_cursor`: each request seeks past the last row read and runs no count, so a long walk is faster and does not skip or repeat rows when the list changes during it. Servers that predate cursor mode are still walked by page number, and `get_next_page()` stays in offset mode. Requires Honcho v3.8.0+ for cursor mode (#1619)
- `page.total_kind` says what `page.total` is: `"exact"`, `"estimate"` (a background count past the server's count limit), `"at_least"` or `"at_most"`. Display anything but `"exact"` as approximate. For older servers it is `"at_least"` past 100,000 and `"exact"` otherwise. `page.next_cursor` returns the cursor that reads the rest of the list (#1619)
- `Honcho.experimental_features()` (and `aio.experimental_features()`) lists the server's experimental features, each with its name, description and whether the server has it on. Needs no workspace. Requires a server with `GET /v3/experimental` (#1662)
- Ingest suggestions (experimental): `ingest_refresh_suggestions()`, `ingest_suggestions()`, `ingest_accept_suggestion()` and `ingest_dismiss_suggestion()` refresh, list, accept and dismiss the server's suggestions of which imported accounts are one person. A person on an ingest record takes `handle`, `aliases` (up to 10) and `email`, used only for suggestions. Requires Honcho v3.8.0+ (#1626)
- Ingest (experimental): `ingest_suggestions(kind=...)` lists one kind: `same_person`, `bot` (an account that looks like a bot its source didn't flag) or `noisy_session` (a session whose records come mostly from bots). `IngestSuggestion` gains `excluded`, `keeps` (the person accepting a same-person suggestion keeps) and `session` (`IngestSuggestionSession`), and `IngestSuggestionCounts` gains `bots` and `noisy_sessions`. Accepting a bot or noisy-session suggestion with `ingest_accept_suggestion()` stops modeling it. Sync and async (#1630)
- Ingest (experimental): `ingest_undo_suggestion()` takes back a link the organizer applied or a person accepted during the dry run, returning `IngestSuggestionUndone`, and `ingest_decisions(peer=...)` lists the workspace's decision log as `IngestDecision` items. `IngestLinkResponse` and `IngestUnlinkResponse` gain `moved_records` and `sessions`, `IngestSuggestion.status` can be `applied`, `OrganizerConfiguration.apply` turns the organizer's own links off, and `OrganizerConfiguration.model_enabled` its model work; `ingest_suggestions(status="applied")` lists the links the organizer made. Sync and async (#1630, #1670)

### Fixed

- `filter_bot_records()` counts Slack's labeled mention, `<@U123|name>`, as a mention of the bot, as it does `<@U123>`, so a bot a person mentions that way keeps its answer (#1673)

## [2.10.0] - 2026-11-24

### Added

- Ingest (experimental): `Honcho(auto=True)` creates its workspace as an auto workspace, and `ingest()` sends source records to it, validated with the server's rules and 100 per request, returning one result per record. `ingest_derive()` releases records sent with `derive="later"`, `ingest_status()`, `ingest_people()` and `ingest_sessions()` show what an import became, and `ingest_link()`, `ingest_unlink()` and `ingest_reset()` merge one person's accounts and start an import over. Sync and async. `IngestRecord` and the other ingest types are exported. Requires Honcho v3.7.0+ (#1608, #1622)
- `filter_bot_records(records, keep=...)` holds back bot records no person interacted with. With the default, `"interacted"`, a bot's record is kept only when a person is in its reply chain or @-mentions the bot in the same conversation; `"all"` and `"none"` keep every bot record or none (#1611)
- `SessionPeerConfig.joined_at` sets when a peer joined a session, in `honcho.session(peers=...)`, `session.add_peers()`, `session.set_peers()` and `session.set_peer_configuration()` (sync and async). Set it when importing messages with their original dates: a search with `peer_perspective` only returns messages created at or after the peer's join time. Write-only, so `get_peer_configuration()` does not return it. Requires Honcho v3.7.0+ (#1613)
- `honcho.dreams()` takes `filters`, for example a `started_at` range. Requires Honcho v3.7.0+ (#1604)

## [2.9.0] - 2026-11-05

### Added

- `honcho.dreams()` and `honcho.get_dream()` (sync and async) read Representation History: the dream runs over a workspace's representations, newest first and filterable by `observed` and `observer`, and one run's created conclusions with their sources, removed conclusions, and peer-card change. `pruned_at` marks a run that retention cut down to the created conclusions that still exist. New response types `DreamRunResponse` and `DreamRunDetailResponse`. Requires Honcho v3.6.0+ (#1542)

## [2.8.0] - 2026-10-29

### Added

- `honcho.sessions()` takes `scope`, `in_no_scope` and `include_scopes` (sync and async). `scope` lists only that scope's sessions, `in_no_scope=True` only sessions in no scope, and `include_scopes=True` sets `Session.scopes` (and `SessionResponse.scopes`) to the names of the scopes each listed session is in. Requires Honcho v3.5.0+ (#1477)
- `honcho.scopes()` takes `filters` (e.g. `{"id": {"icontains": "sup"}}`, matching the scope name) and `include_session_count` (sync and async). With `include_session_count=True`, `Scope.session_count` (and `ScopeResponse.session_count`) holds each listed scope's member session count. Requires Honcho v3.5.0+ (#1478)
- `Scope.remove_sessions()` (sync and async) removes up to 100 sessions from a scope in one request. All-or-nothing if any session doesn't exist; sessions that aren't members are ignored. Requires Honcho v3.5.0+ (#1480)
- `Conclusion.source_message_ids`: the messages the deriver cited as evidence for an explicit conclusion (Honcho v3.5.0+). None for derived levels, and for conclusions recorded before citations existed until a later derivation of the same conclusion merges citations into them. Filter with `{"source_message_ids": {"contains": "<message_id>"}}` to find the conclusions that cite a message as evidence (#935)

### Changed

- `set_configuration()` on the client replaces the whole workspace configuration (Honcho v3.5.0+), so `set_configuration(WorkspaceConfiguration())` clears explicit settings and uses system defaults; settings left out are removed. `refresh()` on the client reloads its typed configuration along with metadata (#1458)

### Security

- Requires `certifi` 2026.10.19 or newer, the first CA bundle without the emSign root behind the compromised eMudhra intermediates. The client verifies TLS with httpx's default, which reads certifi, so upgrading the SDK now upgrades the bundle in the app's environment too. An app that pins an older `certifi` must raise that pin to upgrade (#1453)

## [2.7.0] - 2026-10-20

### Added

- `uid` on `Peer`, `Session` and the `Honcho` client (the workspace), plus on `PeerResponse`, `SessionResponse` and `WorkspaceResponse`: the immutable identifier the server assigns, next to the client-chosen `id`. Set from any API response that returns the object, and `None` before the first fetch or against servers that don't return it (#1394)

### Fixed

- The async client (`.aio`) builds a new `httpx.AsyncClient` when the running event loop changes, instead of reusing the first loop's client on every later loop. A `Honcho` kept across `asyncio.run()` calls (a module-level client in a Lambda handler, a sync view or a CLI) no longer fails its first request on a new loop with `ConnectionError: Event loop is closed` when the previous loop left a pooled connection, sometimes after the write had been stored. A client set directly on `_async_http` is still used as is, and each thread running its own loop should use its own `Honcho` (#1357)

## [2.6.0] - 2026-10-07

### Added

- `custom_instructions` on `WorkspaceConfiguration` and `SessionConfiguration` (the shared fallback) and on `SummaryConfiguration`, `DreamConfiguration`, and `PeerCardConfiguration`, plus a new `DialecticConfiguration` type under the `dialectic` key. Requires Honcho v3.3.0+ (#1303)

## [2.5.1] - 2026-09-22

### Added

- `observer_id` and `observed_id` on `EvidenceObservation`, so evidence from workspace chat says which peer pair each conclusion belongs to. Previously the SDK dropped these fields. Requires Honcho v3.2.1+ (#1220)

### Changed

- `Conclusion.source_ids` is `[]` rather than `None` for explicit conclusions when talking to Honcho v3.2.1+. The type still admits `None` for older servers (#1193)

## [2.5.0] - 2026-09-15

### Added

- `honcho.get_scope(id)` (sync and async) fetches an existing scope by ID and raises `NotFoundError` when it does not exist. Unlike `honcho.scope()`, it never creates the scope, so lookups cannot provision a recall boundary by accident (#1163)
- Optional per-call `timeout` on synchronous and asynchronous `Peer.chat()`. It overrides the timeout for each HTTP attempt; when omitted or set to `None`, the client-wide timeout configured on `Honcho` remains in effect (#1098)
- `include_evidence` on peer and workspace chat (sync, async, and streaming). Opting in returns a `ChatResponse` carrying the answer plus the conclusions, messages, and tool calls the dialectic read; leaving it out returns the answer on its own, so existing callers are unaffected. Streaming exposes `.evidence` once the stream is drained. Requires a Honcho server with the matching API support (Honcho v3.2.0+) (#1130)
- `source_ids` and `times_derived` on `Conclusion`. `ConclusionsView.get(id)` / `get_many(ids)` / `derived(id)` and the workspace-level `honcho.conclusions.get` / `get_many` fetch a conclusion with attribution or walk the reasoning tree upward (source → derived). Requires a Honcho server with the matching API support (Honcho v3.2.0+) (#952)
- SDK requests send `X-Honcho-Host: honcho-python/<version> (platform)` so CloudEvents can split harness vs direct SDK vs raw REST traffic. A caller-supplied `X-Honcho-Host` still wins (#1182)

## [2.4.0] - 2026-08-25

### Added

- Scopes: `Honcho.scope()` / `HonchoAio.scope()` get-or-create a named visibility boundary, `Honcho.scopes()` lists them, and a `Scope` object adds/removes sessions, lists membership, and reads backfill `status()`. `Honcho.session(..., scopes=[...])` joins a new session to scopes at creation. Requires a Honcho server with the matching API support (Honcho v3.1.0+).
- `scope` option on `Peer.chat()` / `chat_stream()`, representation, session context, and workspace search. A single scope answers from that scope's collection and card; a list of scopes restricts recall to the union of their member sessions (explicit-only). Mutually exclusive with `session` / `sessions` / `filters`.
- Workspace-level chat: `Honcho.chat()` / `HonchoAio.chat()` and `chat_stream()` ask a question across every peer in the workspace, with the same `session`, `scope`, `reasoning_level`, and `response_format` options as `Peer.chat()`. Requires a Honcho server with the matching API support (Honcho v3.1.0+).

### Changed

- `ConclusionScope` is renamed to `ConclusionsView`. The old name remains as a deprecated alias for one more minor version. "Scope" now means a named set of sessions (`Scope`); these objects are views over one observer/observed pair.

## [2.3.0] - 2026-08-10

### Added

- `response_format` on `Peer.chat()` / `PeerAio.chat()` and `Peer.chat_stream()` / `PeerAio.chat_stream()`, for constraining a dialectic answer to a schema. Pass a Pydantic model class to get a validated instance back (parsed via `model_validate_json`), or a raw JSON Schema dict to get the JSON string as-is. Overloads type the return precisely, so a model class narrows to that model and a dict narrows to `str`. On the streaming variants, chunks stay raw text that accumulates to a JSON string — parse it after the stream completes. Requires a Honcho server with the matching API support (Honcho v3.0.12+).
- `response_format` field on `DialecticParams`.

## [2.2.0] - 2026-07-02

### Added

- `ConclusionLevel` type (`explicit`, `deductive`, `inductive`, `contradiction`) and a `level` field on `Conclusion`, exposing the reasoning level the server already tracked but previously stripped from responses.
- `filters` parameter on `ConclusionScope.list()` and `ConclusionScope.query()` (sync and async), passed through to the same dynamic server-side filter logic as `peers()`/`sessions()`/`messages()`. Filter explicit-only conclusions with `filters={"level": "explicit"}`, or by any other supported field/operator. Requires a Honcho server with the matching API support (Honcho v3.0.11+).

### Fixed

- Scope-managed filter keys (`observer`, `observed`, `session`) are now rejected with a clear `ValueError` if passed in `filters`, instead of silently overriding the scope and returning conclusions from a different peer pair. Use `peer.conclusions` / `conclusions_of(target)` and the `session=` parameter instead. `session_id` remains a valid filter on `query()`.

## [2.1.2] - 2026-05-21

### Added

- `page`, `size`, and `reverse` pagination parameters on `Honcho.workspaces()` and `HonchoAio.workspaces()`, closing the gap from 2.1.0 which added these to `peers()`, `sessions()`, `messages()`, and `conclusions.list()` but not to `workspaces()`. Honoring `reverse` on the workspace/peer/session list routes also requires a Honcho server with the matching API fix; older servers silently ignore the parameter.
- `peers` parameter on `Honcho.session()` and `HonchoAio.session()` — attach peers to a session at creation time instead of needing a follow-up `session.add_peers()` call. Accepts the same shapes as `Session.add_peers` (peer ID string, `Peer` object, list of either, or tuples with `SessionPeerConfig`).

### Changed

- `WorkspaceCreateParams`, `PeerCreateParams`, and `SessionCreateParams` now accept IDs up to 512 characters (was 100), matching the server-side schema change in Honcho v3.0.7.

## [2.1.1] - 2026-04-01

### Fixed

- Broadened HTTP retry logic to cover `httpx.NetworkError` and `httpx.RemoteProtocolError` in addition to `httpx.TimeoutException` and `httpx.ConnectError`, improving resilience against transient network failures

## [2.1.0] - 2026-03-25

### Added

- `created_at` property on `Peer` and `Session` objects
- `is_active` property on `Session` objects
- `get_message(message_id)` method on `Session` (sync and async) to fetch a single message by ID
- `page`, `size`, and `reverse` pagination parameters on all list methods: `peers()`, `sessions()`, `messages()`, and `conclusions.list()`

### Changed

- **Breaking**: `peer()` and `session()` now always make a get-or-create API call. Previously, calling without metadata/configuration returned a lazy object with no API call. All Peer/Session objects now have `created_at` populated immediately.
- Response configuration models (`WorkspaceConfigurationResponse`, `SessionConfigurationResponse`) now tolerate unknown fields from newer servers for forward compatibility

### Fixed

- Sync and async `Session.get_metadata()`, `get_configuration()`, and `refresh()` now refresh cached `created_at` and `is_active` values along with metadata and configuration.
- `honcho.__version__` now derives from package metadata, with a `pyproject.toml` fallback in source checkouts, so it stays aligned with SDK releases.

## [2.0.2] - 2026-03-10

### Changed

- All input models now reject unknown fields via `extra="forbid"` Pydantic validation. Previously, misspelled or extraneous fields were silently ignored. Now a `ValidationError` is raised with the unrecognized field name.

## [2.0.1] - 2026-02-09

### Added

- `set_peer_card` method

### Changed

- `card` is now `get_card` with `card` kept for backwards compatibility and marked as deprecated

## [2.0.0] - 2026-01-13

### Added

- `ConclusionScope` object for CRUD operations on conclusions (renamed from observations)
- Representation configuration support

### Changed

- Observations renamed to Conclusions across the SDK
- Major SDK refactoring and cleanup
- Simplified method signatures throughout
- Representation endpoints now return `string` instead of old Representation object

### Removed

- Standalone types module (now uses honcho-core types)
- Representation object

## [1.6.0] - 2025-12-03

### Added

- metadata and configuration fields to Workspace, Peer, Session, and Message objects
- Session Clone methods
- Peer level get_context method
- `ObservationScope` object to perform CRUD operations on observations
- Representation object for WorkingRepresentations

### Changed

- methods that take IDs, can all optionally take an object of the same type

## [1.5.0] - 2025-10-09

### Added

- Delete workspace method

### Changed

- message_id of `Summary` model is a string nanoid
- Get Context can return Peer Card & Peer Representation

## [1.4.1] — 2025-10-01

### Added

- Get Peer Card method
- Update Message metadata method
- Session level deriver status methods
- Delete session message

### Fixed

- Dialectic Stream returns Iterators
- Type warnings

### Changed

- Pagination class to match core implementation

## [1.4.0] — 2025-08-12

### Added

- getSummaries API returning structured summaries
- Webhook support

### Changed

- Messages can take an optional `created_at` value, defaulting to the current
  time (UTC ISO 8601)

## [1.3.0] - 2025-08-04

### Added

- Added get_peer_config to sessions module

### Changed

- Summaries are now included in `toOpenAI` and `toAnthropic` functions
- `SessionContext.__len__` now counts the summary in its total
- `filter` keyword changed to `filters`

### Fixed

- Added missing metadata inputs in many places
- Better documentation all over

## [1.2.2] - 2025-07-21

### Added

- Filter parameter to various endpoints

## [1.2.1] - 2025-07-17

### Fixed

- honcho utils import path

## [1.2.0] - 2025-07-16

### Added

- Get/poll deriver queue status endpoints added to workspace
- Added endpoint to upload files as messages

### Removed

- Removed peer messages in accordance with Honcho 2.1.0

### Changed

- Updated chat endpoint to use singular `query` in accordance with Honcho 2.1.0

## [1.1.0] - 2025-07-08

### Fixed

- Properly handle AsyncClient
