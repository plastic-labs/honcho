# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/)
and this project adheres to [Semantic Versioning](http://semver.org/).

## [Unreleased]

### Added

- `IngestStatus.dryRuns` (`honcho.ingestStatus()`): each source instance and whether its dry run is still on (`IngestSourceDryRun`), and `IngestEstimateSource.dryRun`. Empty and `false` from an older server, where every source shares one dry run
- `honcho.outline()` returns a `WorkspaceOutline`: `content`, a short text map of the workspace's recently active peers, scopes and sessions to put in an agent's prompt, with `totals` and the same rows as data (`lastMessageAt` is a `Date`, missing when there are no messages). `outline({ full: true })` returns every one, with exact times. Needs a server with workspace outlines; an older one throws `NotFoundError` (#1792)
- `held` on `honcho.ingestPeers()` lists only the peers with records held for review, and `IngestPeer.heldSince` says when each was held. `includeLinked` on `ingestSuggestions()` also lists open same-peer suggestions whose accounts are already one peer, which a server with this change leaves out by default. (#1773)
- `since` and `until` on `honcho.ingestPeers()`, each a `Date` or an ISO 8601 string: each peer's `messages` counts only the records whose message is from that window, and the peers are ranked by that count. Needs a server with the window on `GET /ingest/peers` (#1759)
- `derived` and `failed` in `(await honcho.ingestStatus()).records`: released records whose derivation finished, and those some of whose work failed; `queued` counts only those still in flight on a server that reports them. 0 from an older server (#1762)
- `{ dryRun: true }` on `session.delete()`, `conclusions.delete()` and `honcho.deleteWorkspace()` deletes nothing and returns a `DeletionPreview`: how many sessions, messages and conclusions the delete would remove, and how many peer cards it would clear (`peerCards`). A self-hosted server too old for `dry_run` would ignore it and delete, so the SDK first reads `/openapi.json` and throws if the option is missing, sending no delete

### Changed

- `ingestPeople()` is `ingestPeers()`, and `IngestPerson` / `IngestPersonResponse` are `IngestPeer` / `IngestPeerResponse`, calling `GET /ingest/peers`. `IngestStatus.people`, `peopleHeld` and `peopleNotModeled` are `peers`, `peersHeld` and `peersNotModeled`. Rename the calls when upgrading; ingest is experimental (#1759)
- The ingest suggestion and decision kind `same_person` is `same_peer` (`IngestSuggestion.kind`, `IngestDecision.kind`, and the `kind` options that take it). Needs a server with migration `5ab7c3e19d42` (#1765)

## [2.12.0] - 2026-12-14

### Added

- `asOf` on `peer.chat()`, `peer.chatStream()`, `honcho.chat()` and `honcho.chatStream()`: the time the question is asked from, a `Date` (sent as its ISO string) or an ISO 8601 string (sent as given). The answer treats its date as today, so "this week" or "the most recent" count back from it. A time without a timezone is UTC; omitted, it is the current time. It does not limit which messages or conclusions are read. `PeerChatParams` and `WorkspaceChatParams` gain `as_of` (#1710)
- Ingest (experimental): an author or participant can carry `linkable: false` for an account that must never be linked with another one (a meeting room's voices), which the server still models. Needs a server that knows the field; an older one ignores it (#1711)
- `failedWorkUnits` on queue status (and on each session's status): work units that ended in an error, which the server no longer counts as completed. It is 0 from a server that doesn't report it (#1702)
- Ingest (experimental): `ingestDecisions({ recordId })` lists the decisions about the account that wrote one record, by the `recordId` an ingest result gave it, and `IngestDecisionAction` gains `'promoted'` and `'dropped'` (#1667)
- Ingest (experimental): `ingestEstimate({ days, source, sourceInstance })` returns the tokens an import will derive, per source instance: the first import (`firstImport`) and tokens per month at each window's pace (`pace`), with `asOf` and `dryRun`. `ingestDerive` takes `{ source, sourceInstance, createdBefore }`, sent on every call of its loop; without them it releases everything, as before (#1703)
- Ingest (experimental): `ingestRelease(peers)` and `ingestDiscard(peers)` write or drop the records of people held for review after the dry run, returning `IngestHoldResult`. `IngestStatus.records.held` and `.discarded`, `heldTokens`, `peopleHeld` and `IngestPerson.held` count them, and `IngestDecisionAction` gains `'released'` and `'discarded'`. The organizer configuration takes `holdNewAccounts` and `holdMinutes` (#1684)
- Write receipts: `Message.receiptId` is the receipt of the background work the write that created the message queued, the same for every message of one write and null on messages read any other way. `session.getReceipt(receiptId)` reads it: an overall `status` (`pending`, `applied`, `failed` or `erased`) and one entry per representation and summary tier, each with its own status. `applied` means stored, not necessarily searchable yet. `session.waitForReceipt(receiptId, { timeout })` polls until the receipt is no longer `pending` and returns the last read on timeout (default 60 seconds) without throwing. New types `WriteReceipt` and `WriteReceiptEntry`. `receiptId` is null from servers that predate receipts (#1720)
- Ingest (experimental): `peer.mergedInto` (and `PeerResponse.merged_into`) is the ID of the peer a link merged this one into, else undefined, and `peers({ excludeMerged: true })` leaves those peers out. Undefined on servers that predate it (#1691)

## [2.11.0] - 2026-12-04

### Added

- Iterating a list page (`for await (const item of page)`, `page.toArray()`) reads every page after the first in cursor mode when the server sends `next_cursor`: each request seeks past the last row read and runs no count, so a long walk is faster and does not skip or repeat rows when the list changes during it. Servers that predate cursor mode are still walked by page number, and `getNextPage()` stays in offset mode. Requires Honcho v3.8.0+ for cursor mode (#1619)
- `page.totalKind` says what `page.total` is: `'exact'`, `'estimate'` (a background count past the server's count limit), `'at_least'` or `'at_most'`. Display anything but `'exact'` as approximate. For older servers it is `'at_least'` past 100,000 and `'exact'` otherwise. `page.nextCursor` returns the cursor that reads the rest of the list. New types `TotalKind` and `CursorPageResponse` (#1619)
- `honcho.experimentalFeatures()` lists the server's experimental features, each with its name, description and whether the server has it on. Needs no workspace. Requires a server with `GET /v3/experimental` (#1662)
- Ingest suggestions (experimental): `ingestRefreshSuggestions()`, `ingestSuggestions()`, `ingestAcceptSuggestion()` and `ingestDismissSuggestion()` refresh, list, accept and dismiss the server's suggestions of which imported accounts are one person. A person on an ingest record takes `handle`, `aliases` (up to 10) and `email`, used only for suggestions. Requires Honcho v3.8.0+ (#1626)
- Ingest (experimental): `ingestSuggestions({ kind })` lists one kind: `same_person`, `bot` (an account that looks like a bot its source didn't flag) or `noisy_session` (a session whose records come mostly from bots). `IngestSuggestion` gains `excluded`, `keeps` (the person accepting a same-person suggestion keeps) and `session`, and `IngestSuggestionCounts` gains `bots` and `noisySessions`. New types `IngestSuggestionKind` and `IngestSuggestionSession`. Accepting a bot or noisy-session suggestion with `ingestAcceptSuggestion()` stops modeling it (#1630)
- Ingest (experimental): `ingestUndoSuggestion()` takes back a link the organizer applied or a person accepted during the dry run, and `ingestDecisions({ peer })` lists the workspace's decision log. Link and unlink results gain `movedRecords` and `sessions`, a suggestion's status can be `applied`, `organizer.apply` in the workspace configuration turns the organizer's own links off, and `organizer.modelEnabled` its model work. New types `IngestSuggestionStatus`, `IngestSuggestionUndone`, `IngestDecision` and `IngestDecisionAction` (#1630, #1670)

## [2.10.0] - 2026-11-24

### Added

- Ingest (experimental): `auto: true` on the client creates its workspace as an auto workspace, and `ingest()` sends source records to it, validated and 100 per request, returning one result per record. `ingestDerive()` releases records sent with `derive: 'later'`, `ingestStatus()`, `ingestPeople()` and `ingestSessions()` show what an import became, and `ingestLink()`, `ingestUnlink()` and `ingestReset()` merge one person's accounts and start an import over. Requires Honcho v3.7.0+ (#1608)
- `joinedAt` on a session-peer configuration (an ISO 8601 string) sets when a peer joined a session, in `honcho.session(id, { peers })`, `session.addPeers()`, `session.setPeers()` and `session.setPeerConfiguration()`. Set it when importing messages with their original dates: a search with `peer_perspective` only returns messages created at or after the peer's join time. Write-only, so `getPeerConfiguration()` does not return it. Requires Honcho v3.7.0+ (#1613)
- `honcho.dreams()` takes `filters`, for example a `started_at` range. Requires Honcho v3.7.0+ (#1604)

## [2.9.0] - 2026-11-05

### Added

- `honcho.dreams()` and `honcho.getDream()` read Representation History: the dream runs over a workspace's representations, newest first and filterable by `observed` and `observer`, and one run's created conclusions with their sources, removed conclusions, and peer-card change. `pruned_at` marks a run that retention cut down to the created conclusions that still exist. New types `DreamRun` and `DreamRunDetail`. Requires Honcho v3.6.0+ (#1542)

## [2.8.0] - 2026-10-29

### Added

- `honcho.sessions()` takes `scope`, `inNoScope` and `includeScopes`. `scope` lists only that scope's sessions, `inNoScope: true` only sessions in no scope, and `includeScopes: true` sets `Session.scopes` (and `SessionResponse.scopes`) to the names of the scopes each listed session is in. Requires Honcho v3.5.0+ (#1477)
- `honcho.scopes()` takes `filters` (e.g. `{ id: { icontains: 'sup' } }`, matching the scope name) and `includeSessionCount`. With `includeSessionCount: true`, `Scope.sessionCount` (and `ScopeResponse.session_count`) holds each listed scope's member session count. Requires Honcho v3.5.0+ (#1478)
- `scope.removeSessions()` removes up to 100 sessions from a scope in one request. All-or-nothing if any session doesn't exist; sessions that aren't members are ignored. Requires Honcho v3.5.0+ (#1480)
- `Conclusion.sourceMessageIds`: the messages the deriver cited as evidence for an explicit conclusion (Honcho v3.5.0+). Null for derived levels, and for conclusions recorded before citations existed until a later derivation of the same conclusion merges citations into them. Filter with `{ source_message_ids: { contains: '<message id>' } }` to find the conclusions that cite a message as evidence (#935)

### Changed

- `setConfiguration()` on the client replaces the whole workspace configuration (Honcho v3.5.0+), so `setConfiguration({})` clears explicit settings and uses system defaults; settings left out are removed (#1458)

## [2.7.0] - 2026-10-20

### Added

- `uid` on `Peer`, `Session` and the `Honcho` client (the workspace), plus on `PeerResponse`, `SessionResponse` and `WorkspaceResponse`: the immutable identifier the server assigns, next to the client-chosen `id`. Set from any API response that returns the object, and `undefined` before the first fetch or against servers that don't return it (#1394)

## [2.6.0] - 2026-10-07

### Added

- `customInstructions` on workspace and session configuration (the shared fallback) and on the `summary`, `dream`, and `peerCard` sections, plus a new `dialectic` section (`DialecticConfig`) with its own `customInstructions`. Requires Honcho v3.3.0+ (#1303)

## [2.5.1] - 2026-09-22

### Added

- `observer_id` and `observed_id` on `EvidenceObservation`, so evidence from workspace chat says which peer pair each conclusion belongs to. Requires Honcho v3.2.1+ (#1193)

### Changed

- `Conclusion.sourceIds` is `[]` rather than `null` for explicit conclusions when talking to Honcho v3.2.1+. The type still admits `null` for older servers (#1193)

## [2.5.0] - 2026-09-15

### Added

- `honcho.getScope(id)` fetches an existing scope by ID and rejects with `NotFoundError` when it does not exist. Unlike `honcho.scope()`, it never creates the scope, so lookups cannot provision a recall boundary by accident (#1163)
- `includeEvidence` on peer and workspace `chat()` / `chatStream()`. Opting in returns a `ChatResponse` carrying the answer plus the conclusions, messages, and tool calls the dialectic read; leaving it out returns the answer on its own. Streaming exposes `.evidence` once the stream is drained. Requires a Honcho server with the matching API support (Honcho v3.2.0+) (#1129)
- `sourceIds` and `timesDerived` on `Conclusion`. `ConclusionsView.get(id)` / `getMany(ids)` / `derived(id)` and the workspace-level `honcho.conclusions.get` / `getMany` fetch a conclusion with attribution or walk the reasoning tree upward (source → derived). Requires a Honcho server with the matching API support (Honcho v3.2.0+) (#952)
- SDK requests send `X-Honcho-Host: honcho-typescript/<version> (platform)` so CloudEvents can split harness vs direct SDK vs raw REST traffic. A caller-supplied `X-Honcho-Host` still wins. `VERSION` is exported next to `API_VERSION` (#1182)

## [2.4.0] - 2026-08-25

### Added

- Scopes: `honcho.scope()` get-or-creates a named visibility boundary, `honcho.scopes()` lists them, and a `Scope` object adds/removes sessions, lists membership, and reads backfill `status()`. `honcho.session({ scopes: [...] })` joins a new session to scopes at creation. Requires a Honcho server with the matching API support (Honcho v3.1.0+).
- `scope` option on `peer.chat()` / `chatStream()`, representation, session context, and workspace search. A single scope answers from that scope's collection and card; a list of scopes restricts recall to the union of their member sessions (explicit-only). Mutually exclusive with `session` / `sessions` / `filters`.
- Workspace-level chat: `honcho.chat()` / `honcho.chatStream()` ask a question across every peer in the workspace, with the same `session`, `scope`, `reasoningLevel`, and `responseFormat` options as `peer.chat()`. Requires a Honcho server with the matching API support (Honcho v3.1.0+).

### Changed

- `ConclusionScope` is renamed to `ConclusionsView`. The old name remains as a deprecated alias for one more minor version. "Scope" now means a named set of sessions (`Scope`); these objects are views over one observer/observed pair.

## [2.3.0] - 2026-08-10

### Added

- `responseFormat` option on `peer.chat()` and `peer.chatStream()`, for constraining a dialectic answer to a schema. Pass a Zod schema to get a parsed, validated result back, or a raw JSON Schema object to get the JSON string as-is. Overloads type the return precisely, so a Zod schema narrows to its inferred type and a plain object narrows to `string`. On `chatStream()`, chunks stay raw text that accumulates to a JSON string — parse it after the stream completes. Requires a Honcho server with the matching API support (Honcho v3.0.12+).

## [2.2.0] - 2026-07-02

### Added

- `ConclusionLevel` type (`explicit`, `deductive`, `inductive`, `contradiction`) and a `level` field on `Conclusion`, exposing the reasoning level the server already tracked but previously stripped from responses.
- `filters` option on `conclusions.list()` and `conclusions.query()`, passed through to the same dynamic server-side filter logic as the other list endpoints. Filter explicit-only conclusions with `{ filters: { level: 'explicit' } }`, or by any other supported field/operator. Requires a Honcho server with the matching API support (Honcho v3.0.11+).

### Fixed

- Scope-managed filter keys (`observer`, `observed`, `session`) are now rejected with a clear error if passed in `filters`, instead of silently overriding the scope and returning conclusions from a different peer pair. Use `peer.conclusions` / `peer.conclusionsOf(target)` and the dedicated `session` option instead. `session_id` remains a valid filter on `query()`.

## [2.1.2] - 2026-05-21

### Added

- `peers` option on `Honcho.session()` — attach peers to a session at creation time instead of needing a follow-up `session.addPeers()` call. Accepts the same `PeerAddition` shape as `session.addPeers()` (peer ID strings, `Peer` objects, arrays of either, or a record with per-peer `observe_me`/`observe_others` config).

### Changed

- ID validation in `validation.ts` now accepts workspace, peer, and session IDs up to 512 characters (was 100), matching the server-side schema change in Honcho v3.0.7.

### Fixed

- `Honcho.workspaces()` now actually forwards the `reverse` option to the server. The 2.1.0 changelog listed `workspaces()` among the list methods that gained `reverse`, but `client.ts` was missing the field on the params type and request builder, so the option was silently dropped. Honoring `reverse` on the workspace/peer/session list routes also requires a Honcho server with the matching API fix; older servers silently ignore the parameter.

## [2.1.1] - 2026-04-01

### Fixed

- Broadened fetch error retry logic to catch all `TypeError` network failures (connection resets, DNS errors, etc.) instead of only those with `'fetch'` in the message, improving resilience across runtimes (Node, Bun, browsers)

## [2.1.0] - 2026-03-25

### Added

- `createdAt` property on `Peer` and `Session` wrapper objects
- `isActive` property on `Session` wrapper objects
- `getMessage(messageId)` method on `Session` to fetch a single message by ID
- `Peer.representation()`, `Session.representation()`, and `Session.context()` now accept `Message` objects for `searchQuery` (extracts `.content` automatically)
- `page`, `size`, and `reverse` pagination controls on all list methods: `peers()`, `sessions()`, `messages()`, `workspaces()`, and `conclusions.list()`

### Changed

- **Breaking**: `searchQuery` removed from top-level `context()` options. Use `representationOptions.searchQuery` instead — this eliminates the duplicate parameter and is consistent with the API structure.
- List methods (`peers()`, `sessions()`, `messages()`, `workspaces()`) support both the new options object and the legacy raw-filter form: `peers({ filters, page, size, reverse })` and `peers(filters)`.
- Representation search options now accept strings and content-like objects (including `Message` instances) while rejecting whitespace-only or invalid runtime inputs.
- **Breaking**: `peer()` and `session()` now always make a get-or-create API call. Previously, calling without metadata/configuration returned a lazy object with no API call. All Peer/Session objects now have `createdAt` populated immediately.
- Response configuration models (`WorkspaceConfigurationResponse`, `SessionConfigurationResponse`) now tolerate unknown fields from newer servers for forward compatibility
- Reusable `PeerIdObjectSchema` and `SessionIdObjectSchema` helpers for union validation
- Moved `@types/node` from `dependencies` to `devDependencies`

### Fixed

- `uploadFile()` now rejects unsupported top-level binary/object inputs and only validates inputs the serializer can actually upload.
- `uploadFile()` now serializes message configuration using API field names, matching `addMessages()`.
- Session fetch methods now refresh cached `createdAt` and `isActive` values alongside metadata and configuration.

## [2.0.2] - 2026-03-10

### Changed

- **Breaking**: Client constructor now rejects unknown options via `.strict()` Zod validation. Previously, misspelled options (e.g., `baseUrl` instead of `baseURL`) were silently ignored, causing the SDK to fall back to defaults. Now a `ZodError` is thrown with the unrecognized key name.

## [2.0.1] - 2026-02-09

### Added

- `setPeerCard` method

### Changed

- `card` is now `getCard` with `card` kept for backwards compatibility and marked as deprecated

## [2.0.0] - 2026-01-13

### Added

- `ConclusionScope` object for CRUD operations on conclusions (renamed from observations)
- Representation configuration support

### Changed

- Observations renamed to Conclusions across the SDK
- Major SDK refactoring and cleanup
- Simplified method signatures throughout
- Representation endpoints now return `string` instead of old Representation object

### Fixed

- Pagination `this` binding issue

### Removed

- Representation object
- Stainless "core" SDK -- this SDK is now standalone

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

## [1.4.0] - 2025-08-12

### Added

- getSummaries API returning structured summaries
- Webhook support

### Changed

- Messages can take an optional `created_at` value, defaulting to the current
  time (UTC ISO 8601)

## [1.3.0] - 2025-08-04

### Added

- Zod validation
- Added getPeerConfig to Session object

### Changed

- Moved parameters out of random `opts` dictionaries in many places
- Peer and Session objects now use inner client like python SDK

### Fixed

- Enabled missing `metadata` options in many places
- Proper default behavior for SessionPeerConfig

## [1.2.1] - 2025-07-21

### Fixed

- Order of parameters in `getSessions` endpoint

### Added

- Linting via Biome
- Adding filter parameter to various endpoints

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

- Create default workspace on Honcho client instantiation
- Simplified Honcho client import path
