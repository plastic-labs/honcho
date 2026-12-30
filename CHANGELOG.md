# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/)
and this project adheres to [Semantic Versioning](http://semver.org/).

## [Unreleased]

### Added

- Workspace outlines: `GET /workspaces/{workspace_id}/outline` returns a short text map of a workspace, ready to put in an agent's prompt. It lists the most recently active peers, scopes and sessions in about 500 tokens and counts the rest, and returns the same rows as data. `full=true` returns every one, with every participant and exact times; a workspace with more than 100,000 peers, sessions and scopes in total is a 422. An outline holds IDs, counts and times, never message content, and is made without an LLM call. Workspace and admin keys only (#1792)
- Migration `8c41d7e9a2f6` indexes messages by workspace and time (`ix_messages_tenant_workspace_recent`), which keeps workspace outlines fast on large workspaces. It is built without blocking writes, takes about 80 bytes per message, and can take a while on a large `messages` table. (#1793)
- Discord and Slack connectors (experimental): each message links back to its source in `metadata.url`, with the IDs it's built from (`discord_message_id`; `slack_channel_id` and `slack_ts`). Mentions are written as names (`@Display Name`, `@role`, `#channel`) instead of `<@id>`; the account stays in `participants`. A private channel that isn't being read keeps its ID. Attached Markdown and plain text files up to 1 MB are downloaded and imported as records of their own, each naming its message in `metadata.attachment_of`; other files keep their name only. A file's text isn't taken as its sharer's own words when the organizer looks for accounts of one person. Slack needs the `files:read` scope for this: add it and reinstall the app. Both now need `connectors/common` installed beside them. Messages imported before keep their stored form: importing them again adds their files, and a message with a mention comes back as `content_conflict` and is left as it was
- `GET /workspaces/{workspace_id}/ingest/peers` takes `held=true` to list only the peers with records held for review, and each peer carries `held_since`: when its first held account was held. (#1773)
- Dream deduction and induction can read the messages a conclusion was drawn from (`get_source_messages`): they pass conclusion ids and get the cited messages with the one before and after each. A deductive or inductive conclusion is followed through its sources, and a conclusion with no recorded citations uses the messages of the deriver batch that produced it. The tool reads only sessions the dream's message search can read (#1775)
- `GET /workspaces/{workspace_id}/ingest/peers` takes `since` (inclusive) and `until` (exclusive). With either, each peer's `messages` counts only the records whose message is from that window, by the message's own time, and the list is ranked by that count; peers with none in the window are listed with 0. A time without an offset is UTC, and a window whose `since` is not before its `until` is a 422. Without them the list is unchanged. Experimental, like the rest of ingest (#1759)
- `--since YYYY-MM-DD` on the Discord connector (`honcho ingest from discord` and `honcho-discord export`), as the GitHub, Linear and Granola connectors have: only messages sent since that date (UTC) are read. Without it a server's whole history is read. With `--follow` it bounds each channel's first read; after that the saved position is used (#1761)
- The MCP server is published as a Docker image, `ghcr.io/plastic-labs/honcho-mcp`, with the same tags as the server image (#1813)
- `dry_run=true` on `DELETE` of a session, workspace or conclusion deletes nothing and returns how many sessions, messages and conclusions the request would remove. It fails wherever the delete would; a workspace with active sessions is still a 409, with the counts under `preview`. **A server without this change ignores `dry_run` and performs the delete**, so check the version of a self-hosted server first

### Changed

- Ingest (experimental) has a dry run per source instance: `POST .../ingest/derive` with `source` ends the dry run of that source's instances only (of one with `source_instance`), and a batch sent with `derive: "now"` ends its records' sources' only. The other sources keep theirs: their waiting records can still be edited and deleted, their `derive: "auto"` records still wait, and their new accounts aren't held. A link or unlink moves stored records while every source of the accounts involved is in its dry run. A derive without `source`, a message written through the message routes and a dream scheduled by hand still end every source's dry run at once. `GET .../ingest/status` lists each source instance and whether its dry run is on (`dry_runs`); each `GET .../ingest/estimate` source carries `dry_run`, and the estimate's `dry_run` says whether the derive it is for would end one. Migration `b7e2c4a9d1f3` adds the `ingest_derived_sources` table; a workspace whose dry run had already ended reads as every source having ended it
- An open `same_peer` suggestion whose accounts are already one peer, through other links, leaves nothing to decide: `GET /ingest/suggestions` leaves it out unless `include_linked=true`, and `GET /ingest/status` doesn't count it. It is judged when read, so an unlink that splits the accounts brings it back. (#1773)
- Ingest calls imported peers peers, as the rest of Honcho does: `GET /ingest/status` returns `peers`, `peers_held` and `peers_not_modeled` (were `people`, `people_held`, `people_not_modeled`), and the release and discard body schema is `IngestPeers` (was `IngestPeople`). Experimental, like the rest of ingest (#1759)
- The imported peers list moved from `GET /workspaces/{workspace_id}/ingest/people` to `GET /workspaces/{workspace_id}/ingest/peers`, and its item schema from `IngestPerson` to `IngestPeer`: Honcho calls them peers everywhere else. `/ingest/people` is gone: SDKs before this release can't list imported peers. Experimental, like the rest of ingest (#1759)
- The Docker image's `:latest` tag is now the newest release, and `:main` is the last push to `main`, which `:latest` used to be. A patch for an older line publishes `:vX.Y.Z` alone, so `:latest` never moves to an image without a newer release's migrations. **Upgrading:** `:latest` stays on its last `main` build until the next release. To follow `main`, switch to `:main`. Don't move a database that has run a `main` build to an older release: that image can't start on it (#1813)
- `GET /workspaces/{workspace_id}/ingest/status` tells released records apart by how their derivation went. `records.queued` counts only records whose work is still running; `records.derived` counts records whose work finished, and `records.failed` records some of whose work failed (it isn't retried; other work for the same records may still be running). Each record takes its write receipt's outcome, so a record whose receipt retention deleted (`DERIVER_RECEIPT_RETENTION_SECONDS`) counts as derived. Before, `queued` counted all three. Experimental, like the rest of ingest (#1762)
- The GitHub connector reads a commit from a coding agent's email (`noreply@anthropic.com`, which Claude Code commits with) as a bot's, and on github.com the `claude` account that email links to is a bot wherever it appears. Before, those commits and that account were imported as a person, and ingest modeled it as one. `@claude` in a pull request now names the agent, so under `--bots interacted` a person's mention keeps the agent's commits (#1760)
- The ingest suggestion kind `same_person` is `same_peer`, in `GET /ingest/suggestions`, `POST /ingest/suggestions/{suggestion_id}/accept`, the decision log (`GET /ingest/decisions`) and the organizer's settings descriptions. Migration `5ab7c3e19d42` rewrites stored suggestions and decisions. A decision's `actor` is unchanged (`organizer` or `person`). Experimental, like the rest of ingest. **Upgrading:** stop Honcho before upgrading (`honcho stop` or `docker compose down`), so no older image runs against the new schema: an older organizer sees no open suggestion and would release held people that one names as new peers. Two guards cover an older image still running while the upgrade lands: a trigger stores its `same_person` writes as `same_peer`, and the hold timer of every held account an open suggestion names restarts, so an older organizer releases none of them for one hold window. **Rolling back:** stop this version, run `alembic downgrade 10852279f897` with this image, then start the older one; swapping the image alone leaves it on a schema it can't read (#1765)
- Scope peers are hidden from more of the API, as the peer list already hides them. `POST /workspaces/{workspace_id}/conclusions/list` leaves out conclusions whose observer is a scope peer, which covers the copies a scope keeps of its member sessions' conclusions and what dreams write under a scope, and `POST /workspaces/{workspace_id}/dreams/list` leaves out runs whose observer is a scope peer. Callers that list all conclusions or dream runs get fewer rows, and naming a scope as the observer (`filters.observer`, `observer_id`) returns nothing. There is no option to list them again. `GET /peers/{peer_id}/card` refuses a scope as the peer or the `target`, and `POST /peers/{peer_id}/sessions` refuses a scope as the peer, both with 422, as peer chat, representation and context already do; a scope's sessions are listed through `POST /scopes/{scope_id}/sessions/list`. `GET /conclusions/{conclusion_id}` is unchanged (#1747)
- Deleting a conclusion also deletes the conclusions derived from it, directly or through others, and the copies Representation History kept of them. A derived conclusion goes as soon as any one of its sources does. Deleting a conclusion that is already deleted now succeeds until the reconciler removes its row, and returns 404 after that, so deleting a list works when an earlier delete in it took a later one. A dream's own consolidation is unchanged
- Deleting a session also deletes the conclusions stored elsewhere that cite its messages or are derived from its conclusions. They used to stay in the representation. `dry_run` counts them as `derived`. A key scoped to the session can delete it, so it can now remove and count those conclusions too
- Deleting a session or conclusion clears the peer cards that may state it, and a dream rebuilds them from the conclusions that remain. Cards used to keep what was deleted, and later dreams carried it forward. Entries set through the API stay on the card. **Entries set through the API before this release are cleared too**, since nothing recorded who wrote them. To keep them, set an empty card after upgrading, then set the card again: entries sent again while still on the card are not recorded as yours. Cards are left alone where `peer_card.create` is `false`, and cleared but not rebuilt where dreams are off, except a card last written before this release, which stays (set through the API there, every entry you send counts as yours). Each rebuild is one model run for each card it covers. A rebuild that fails is tried up to three times, at least a minute and then four minutes apart. The dreams' notes and recorded cards for the same peers go too. Removing a session from a scope now clears the scope's cards the same way, where a card could stay stale if no conclusion was left. `dry_run` counts the cards as `peer_cards`
- Workspace chat opens with a smaller overview, read faster. It lists the 5 most recently active peers with last-active dates and their peer cards, and, for a query limited to a set of sessions, the 5 most recently active peers and up to 20 of the most recently active sessions, without cards. Message, peer and session counts and the date range are gone. Before, a query limited to many sessions counted every message in them first, which could delay the answer by tens of seconds on a large workspace. The new `DIALECTIC_WORKSPACE_PREFETCH_STATEMENT_TIMEOUT_MS` (default 3000; `0` disables) is a time budget for all of the overview's queries together. When it runs out, chat answers without the overview, or with the peers and cards read so far (#1660)

### Fixed

- A dream that was running when a peer card was set through the API no longer overwrites it. The dream's card changes are refused, and the next dream starts from the new card
- Message search with an external vector store (turbopuffer, LanceDB, Qdrant, Chroma) no longer comes back short when its filters include a time window, metadata or a peer perspective. The store applies only the session and author filters, and the rest cut down its candidates afterwards, so a narrow window often returned fewer results than `limit`, or none. Search now asks the store again for four times as many candidates, up to four times, until enough pass, the store runs out, or the search's time budget does; the chat agent's date-bounded message search does the same. With pgvector nothing changes
- Slack connector (experimental): a record's content no longer holds Slack's markup. A link is written as its address, or `label (address)` when its label says more, for any scheme (`https:`, `mailto:`, `tel:`, `slack:`), and `&amp;`, `&lt;` and `&gt;` are the characters they stand for. File names, rich-text blocks and names from profiles are kept as written. Messages imported before keep their stored form: importing them again, one with a link or an escaped character comes back as `content_conflict`; `honcho ingest reset` deletes the imported sessions so they can be imported again (#1827)
- Under `MULTI_TENANT`, the in-process lock that serializes conclusion writes for an observer and observed pair is keyed by tenant as well. Two tenants using the same workspace and peer names in one deriver process no longer wait on each other's writes. No data crossed tenants: the lock only ordered the writes
- The ingest organizer no longer suggests as a bot, on how it writes alone, an account whose peer also has an account in another source, and a refresh removes such an account's open `bot` suggestion; one whose name says it's automated is still suggested. Issues filed from a shared tracker template open the same way, so a person's issue-tracker account could be flagged as templated, though accepting it was refused because the peer held other accounts. Experimental, like the rest of ingest
- An ingest batch sent with `derive: "now"` that ended an auto workspace's dry run and then failed to write made its retry a batch after the dry run, so the retry's new accounts were held for review. The failed batch is noted on the workspace, and resending the same batch still counts as the one that ended the dry run. (#1773)
- Surprisal's `random` and `all` sampling strategies no longer return deleted conclusions (#1783)
- The queue cleanup erases the write receipts of deleted sessions that the deletion's own erasure left. That erasure is best effort, and when it failed the entries stayed as written in storage, `pending` ones included, until retention deleted their receipt; reads already reported such a receipt as `erased`. The cleanup skips a receipt another transaction holds and takes it on a later run (#1740)

### Changed

- The `embedding.call.completed` CloudEvents of a deriver batch carry the batch's `run_id`, the one its `representation.completed` and `llm.call.completed` events carry (their `embedding.call.traced` events carry it as `trace_id`, `parent_span_id` and `run_id`), so the cost of embedding a batch's conclusions can be joined to the batch. Before, `run_id` was null on these events and each traced one was its own trace. With `TELEMETRY_HIGH_VOLUME_SAMPLE_RATE` below 1.0, these embedding events are now sampled per run, so they are kept or dropped with the batch's LLM-call events. Embedding calls outside a run (the reconciler's re-embeds, search through the API) still carry no `run_id` (#1741)

## [3.9.0] - 2026-12-14

### Added

- The conclusion graph (experimental) can return part of a graph, or several perspectives in one. `GET /workspaces/{workspace_id}/graph` takes `newest`, a count from 1 to `GRAPH_MAX_CONCLUSIONS`: it returns that many of the newest conclusions and never answers 422 for the graph's size. `session`, repeated for several sessions, keeps only conclusions saved under one of them, and a session that does not exist is a 404. `level`, repeated, keeps only conclusions of those levels (`explicit`, `deductive`, `inductive`, `contradiction`). `created_after` and `created_before` are ISO 8601 times, read as UTC when they carry no offset: a conclusion created exactly at `created_after` is kept and one created exactly at `created_before` is not, so two windows that meet share no conclusion. `created_after` at or past `created_before` is a 422. `perspective`, repeated, names several observer and observed pairs as JSON arrays (`["alice","bob"]`) and returns them as one graph; sending it with `observer` or `observed` is a 422. The size check counts what the filters keep, all of them combine with `newest`, and a source they leave out counts in `unresolved_outside`. A conclusion saved without a session matches no `session` filter. Paging back with `newest` and `created_before` can drop or repeat conclusions that share the `created_at` of the cut. Every graph response, a 304 included, says what it holds in `Graph-Conclusions`, `Graph-Created-First` and `Graph-Created-Last`. The CORS response now exposes those three, `ETag` and `Retry-After`, so a browser on another origin can read them. `GET /workspaces/{workspace_id}/graph/overview` returns the limit as `max_conclusions`, and with `days=true` each perspective lists its conclusions per UTC day as `[day, explicit, derived]`, days with none left out. Graph requests no longer wait without limit for the one build a process runs at a time: `GRAPH_MAX_WAITING` (default 4) is how many may wait, one more is answered 429 with `Retry-After`, and the `graph_busy` counter counts those answers. Without the new parameters both routes answer as before, apart from the added fields and headers and that 429 (#1718)
- Deleting a tenant through the registry (`DELETE /v3/tenants/{id}`) now deletes everything it owns, asynchronously: it returns 202 and the tenant reads 404 once it is gone. Until then the tenant's tokens get 404, none of its queued work runs, and the cross-tenant sweeps skip it. A reconciler task deletes its rows in short batches, then its vector namespaces, cache keys and tenant row, after a settle window (`TENANT_API_PURGE_SETTLE_SECONDS`, default the fence TTL plus the stale-claim timeout). `TENANT_API_PURGE_BATCH_SIZE` (5000) and `TENANT_API_PURGE_FENCE_TTL_SECONDS` (10) tune it. Under `MULTI_TENANT`, a token whose tenant is not registered now gets 404 instead of reaching the database. Migration `ed4b1eb79741` adds `tenants.purge_requested_at`, a partial index and the `tenant_purge_namespaces` table (#1698, #1699)
- Peer and workspace chat take an optional `as_of`, the time the question is asked from: chat treats its date as today, so "this week" or "the most recent" count back from it. Use it for a workspace whose data is from the past, or to replay a question asked earlier. A time without a timezone is UTC, and it defaults to now. It doesn't limit which messages or conclusions chat reads. The LongMemEval bench passes each question's own date (#1710)
- Messages written through the ingest API get write receipts too: each batch the ingest enqueuer queues records one receipt, with the same entries and outcomes as a message write's, and each record it queues names that receipt. Migration `17ff5ef73df5` adds the nullable `ingest_records.receipt_id` column (#1702)
- Ingest (experimental): an author or participant can carry `linkable: false` for an account that must never be linked with another one, such as a meeting room's voices or a notes service. Unlike a `bot` it is still modeled, so memory builds up on it, but the organizer never links it with another account, never puts it in the roster it asks a model about, and never suggests it as a bot. Without the flag, a room account could be linked to whoever said "I'm alexdev on GitHub" in it (#1711)
- Clients can read write receipts. Each message a write returns (`POST /sessions/{session_id}/messages` and `/messages/upload`) carries the write's `receipt_id`, which is `null` on messages read any other way. `GET /workspaces/{workspace_id}/sessions/{session_id}/receipts/{receipt_id}` returns the receipt: an overall `status` (`pending` while any part of the work is; then `applied`, or `failed` if any part failed; `erased` once the session is deleted, when each entry keeps only its kind and status) and one entry per representation and summary tier the write's work covers, with its status, completion time and, for a failed entry, the failure's type (never its message). `applied` means stored, not necessarily searchable yet. A write that queued nothing reads `applied` at once. Any key that can read the session's messages can read its receipts; a receipt is found only through its own session, so a session created later under the same name doesn't inherit them. Ingest doesn't return receipts yet (#1720)
- Ingest suggestions (experimental) refresh on their own: a batch that adds, edits or deletes records marks its auto workspace, and a reconciler task queues one refresh once no batch has come for `ORGANIZER_REFRESH_QUIET_SECONDS` (300), or once changes have kept coming for `ORGANIZER_REFRESH_MAX_WAIT_SECONDS` (3600), so a source followed live still gets one now and then. `ORGANIZER_AUTO_REFRESH=false` turns it off; `POST .../ingest/suggestions/refresh` still queues one at once. During the dry run a refresh takes back a link the organizer applied when its two accounts are found talking to each other, putting them back as undo does and reopening the suggestion as `low` for a person; a link a person accepted is never taken back, nor one a later link into the same person still stands on. The decision log gains `promoted` (a same-person suggestion going from `low` to `high`) and `dropped` (going from `high` to `low`, withdrawn while `high`, or a link taken back), both by the organizer, and `GET .../ingest/decisions` takes `record_id` for the decisions about the account that wrote one record. Migration `d39099b26c52` adds `workspaces.organize_pending_since` and `organize_changed_at`, with a partial index, and the two log actions (#1667, #1684)
- Ingest (experimental) estimates what deriving will use: `GET /workspaces/{workspace_id}/ingest/estimate` returns, per source instance, the deferred records that will be derived and their tokens (`first_import`), and tokens per month at the pace of the last 7 and 30 days (`pace`, windows set with `days`, each ending at the source's newest message and measured by the messages' own times, `partial` when the source's history is shorter). Only what the deriver will model is counted, by its own rules, and these are the tokens hosted Honcho bills for ingestion. The response carries `as_of` and `dry_run`. `POST .../ingest/derive` takes an optional body: `source` (and `source_instance`) releases the deferred records of every session holding a record of that source, whole, and `created_before` releases only records stored before then, such as an estimate's `as_of`; `remaining` counts under the same filters. Any derive still ends the dry run for the whole workspace. Workspace and admin keys only (#1703)
- Ingest (experimental) holds records from new accounts after the dry run: an account first seen once the workspace has derived is held, its records stored for review but not written as messages, and it joins no session until it's linked into a person (its records are written onto them), released as a new person (`POST .../ingest/release`) or discarded (`POST .../ingest/discard`, dropping its records now and later). Each refresh, the organizer links a held account it is confident is someone already in the workspace, keeping that person, and releases one no suggestion names once it has waited the hold window. `ORGANIZER_HOLD_NEW_ACCOUNTS` (on) and `ORGANIZER_HOLD_MINUTES` (60) set the policy, which a workspace overrides with `organizer.hold_new_accounts` and `organizer.hold_minutes`. Status counts held records, their tokens and their people, each person lists its held records, and the decision log adds `released` and `discarded`. Migration `192cbdb1cbc1` adds the columns (#1684)
- Ingest (experimental): peer responses carry `merged_into`, the ID of the peer a link merged this one into, or null for every other peer; an unlink or undo sets it back to null. The peer list (`POST /workspaces/{workspace_id}/peers/list`) takes `exclude_merged: true` to leave those peers out, and lists them by default as before (#1691)
- Granola connector (experimental), `connectors/granola`: `honcho ingest from granola` imports the Granola meeting notes a key can see through the CLI, and `honcho-granola export` writes them to JSONL files or sends them to the ingest API. Each note's AI summary is one record written by Granola's notes account (not a bot, so memory about the meetings builds up on it), never as if the note's owner said it; the meeting's attendees, owner and calendar invitees are its participants, with their emails, so they link to the same people on other sources. Notes with the same meeting title share a session. What was said comes in too, one record per speaker turn, attributed to the owner (the microphone) or the attendee Granola names, else to the meeting series' room (one account per series, modeled, and sent with `linkable: false` so it's never linked to a person; memory about what was said in the meeting builds up on it). Granola's notes account is sent with `linkable: false` too with its speaker label; `--no-transcripts` reads summaries only, and `--shared-account EMAIL` credits a room or shared account's microphone lines to the room. `--folder NAME` (repeatable) keeps only the notes in those Granola folders, so other meetings shared with the workspace stay out. `--follow` polls every five minutes for notes added, edited or deleted; deletes are seen only with a key that reads every workspace note. Private notes are never imported (#1694, #1712)
- Slack connector (experimental): `honcho ingest from slack --follow` follows a workspace live. It catches up each channel from the position saved in Honcho, then takes new messages, thread replies, edits and deletes over Socket Mode, a connection it opens itself with the app's app-level token (`--app-token-file`, `connections:write`), so nothing has to reach the machine it runs on. A public channel the app is added to while it runs is followed from its start. After downtime, new messages come back from history, and so do new replies in threads started up to 7 days before the saved position (#1690)
- Linear connector (experimental), `connectors/linear`: `honcho ingest from linear` imports Linear teams' issues and comments, and their projects' text, project updates and documents with their comments. A team's issues are one session and each project is its own; a project several teams share is read once. `--all-teams` reads public teams only, and a private team must be named. Authors carry their email, so their accounts link to the same people on other sources; app users and integrations are bots. What Linear synced in from GitHub is skipped by default, since the GitHub connector reads the originals with their real authors. An edited project text or document adds a version instead of being refused, and a text over the ingest limit is split at its headings. `--follow` polls each team for what changed since its position, which it saves in Honcho (#1678, #1683)
- Connector follower image (experimental), `connectors/follower`: one container with the CLI and every connector. It runs `honcho ingest from <source> --follow` for each source in `FOLLOW`, restarts one that exits, with backoff, and prefixes each output line with its source. `SECRET_FILE_*` variables are written to `/run/secrets` for the `--token-file` options. With `FOLLOW` empty it idles, so the first imports can run in it by hand (#1709)

### Changed

- Dreamer working memory and the dialectic's budget line and memory brief are now always on, and their switches are removed: `DREAM_BRIEF_ENABLED`, `DREAM_BUDGET_ENABLED`, `DREAM_NOTES_MODE`, `DIALECTIC_BUDGET_ENABLED` and `DIALECTIC_BRIEF_ENABLED`. Self-hosted deployments that left them at their old defaults (off) now get the behaviour described in #1378. Deployments that ran `DREAM_NOTES_MODE=shadow`, which saved notes but never used them, now use the notes they saved. Setting the removed variables is ignored, so existing configs still boot. The tuning settings (`DREAM_BRIEF_MAX_NEW_CONCLUSIONS`, `DREAM_BRIEF_MAX_NEW_CONCLUSION_TOKENS`, `DREAM_NOTES_MAX_TOKENS`, `DREAM_WRITE_WINDOW_ITERATIONS`) are unchanged (#1654)
- The turbopuffer client is upgraded from 1.21.0 to 3.2.2 (`turbopuffer>=3.2.2`), which the Docker image picks up through `uv sync --frozen`. Requests and results are unchanged. The client now serializes with `meteorjson` instead of `orjson`, so the default image no longer installs `orjson` (the `chromadb` extra still does), and uses `httpx2` for its HTTP layer (#1715)

### Fixed

- Chat is told today's date, with the query: asked about "this week" or "the most recent" meeting, peer and workspace chat answered from months earlier, because their date tools had no "now" to count from. The date isn't in the system prompt, so prompt caching is unchanged (#1710)
- Deleting a session or a workspace erases the write receipts of the sessions it removed: each entry gets `erased_at`, whatever its status, which it keeps, and loses its error text. A completion that comes later leaves an erased entry as it is. Before, an entry whose work a deletion removed stayed pending until retention deleted its receipt. Migration `10852279f897` indexes `write_receipts` by tenant, workspace and session (#1714)
- Queue status counted a work unit that ended in an error as completed, so a backlog that failed looked finished. `failed_work_units`, in the response and in each session's breakdown, now counts those units, and `completed_work_units` counts only units that finished without an error. `total_work_units` is the sum of the four. Failed units stay in the count for `DERIVER_QUEUE_ERROR_RETENTION_SECONDS` (30 days by default) (#1236, #1702)
- Reading a page of a large session's messages no longer reads the whole session. Postgres could plan the peer check as a join over the workspace's peers, then read and sort every message of the session to return one page. Message reads now check the workspace and session once, so a page reads the session's ordered index and stops at its limit (#1679)
- Dreams now build a peer card that is empty or was cleared. The deduction and card-refresh prompts left the card out when it was empty, so the model was never told there was a card to build, and a card set to `[]` stayed empty across dreams. The prompts now show the empty card, and deduction is asked to start it from evidence and to leave it empty when there is none (#1704)
- Slack connector: a link preview Slack adds to a message (the linked page's title and description) is no longer recorded as the author's words. The link stays in the text, and an integration's own attachments and shared or forwarded messages are kept. An ordered list in a blocks-only message keeps its numbers (#1675)
- The server now requires `sentry-sdk` below 3.0. Version 3.0 removed `sentry_sdk.ai.monitoring`, so Honcho crashed at import when an install outside the lockfile picked it up (#1643)

## [3.8.1] - 2026-12-13

### Changed

- The Docker image's `:latest` tag now moves only on a push to `main`. A version tag publishes `:vX.Y.Z` only, so a patch cut from a release branch can no longer move `:latest` to an image without main's newer migrations (#1730)

### Fixed

- Cached workspace, session, peer and collection reads no longer join an in-flight read of the same name started by another request in the process. Each request now reads through its own tenant-scoped cache key and lock, and concurrent misses within one tenant still share one read (#1724)

## [3.8.0] - 2026-12-04

### Added

- Each message write records a receipt of the background work it queued: one entry per representation it updates (each observer and observed peer) and per summary tier, each ending `applied` or `failed`. A failure that is retried keeps the entry pending, and a representation saved for some observers but not others fails only theirs. A summary that fell back and saved nothing fails its tier, though its queue item completes. Receipts aren't returned by the API yet. They are kept for `DERIVER_RECEIPT_RETENTION_SECONDS` (default 6 days, so with the 12-hour cleanup pass a receipt is deleted within 7 days of its write). Migration `920fda077c7e` adds the `write_receipts` and `write_receipt_entries` tables and the nullable `queue.receipt_id` column (#1651)
- The conclusion graph, experimental, returns a workspace's conclusions and the links between them, for drawing. `GET /workspaces/{workspace_id}/graph/overview` lists each observer and observed pair with its conclusion count. `GET /workspaces/{workspace_id}/graph`, optionally narrowed by `observer` and `observed`, returns the graph's structure as an Apache Arrow IPC stream (`application/vnd.apache.arrow.stream`) with an `ETag`; a request whose `If-None-Match` matches gets a 304. `POST /workspaces/{workspace_id}/graph/text` returns the text, session and cited message IDs (`source_message_ids`, `null` for a conclusion that cites no message) of up to 20,000 conclusion IDs. Only admin and workspace keys reach them, and a missing workspace or peer is a 404. A graph with more than `GRAPH_MAX_CONCLUSIONS` conclusions (default 150,000) is a 422 before any rows load, and the caller narrows it by observer or observed. Each process builds one graph at a time, and a build delays other requests on that process while it runs, about 280 ms at 150,000 conclusions in a local measurement. The server now depends on `arro3-core` and `arro3-io`. The graph routes may change or stop working without notice (#1625, #1663)
- Dreams edit the peer card one entry at a time. A new `edit_peer_card` tool adds, removes or replaces entries without resending the card, and the deduction specialist is asked, every dream, to check the conclusions it reviewed against the card. Before, the only write was `update_peer_card` with the complete list, and dreams almost never rewrote a long card: a card at the 40-entry limit stayed unchanged. An edit that would take the card past 40 entries is refused, so the dreamer makes room by removing the entries that matter least. `update_peer_card` remains for rewriting the whole card, and a card rebuild still uses it (#1618)
- Card rebuilds read session summaries: the `get_session_summaries` tool lists the summaries of the sessions the peer took part in, newest first, with `offset` to page back. A rebuild surveys summaries, recent conclusions and a search per entry kind before writing the card, with up to 20 tool rounds instead of 6 (#1618)
- Offset list pages carry two new fields. `total_kind` says how to read `total`: `exact`, `estimate` (a full count taken in the background), `at_least` (the `PAGINATION_COUNT_LIMIT` cap of 100,001, or one more than the page's last row while a next page exists) or `at_most`, so a display can show `950,040`, `~950,000` or `100,000+` instead of an exact-looking `100001`. `next_cursor` is the cursor-mode position after the page's last row: send it as `cursor` to read the rest of the list without offsets or counts. A walk that follows it does not skip or repeat rows while the list changes, which an offset walk does without the cache (2.6% of rows skipped in a 47,500-row walk with concurrent writes). Both fields are additive; installed SDKs ignore them (#1619)
- With the cache enabled, a list longer than `PAGINATION_COUNT_LIMIT` reports a full count instead of the limit plus one, so its `total` keeps growing past 100,000. The full count runs in the background after a response, at most once per `CACHE_PAGINATION_ESTIMATE_REFRESH_SECONDS` (default 600) per distinct list query, under a cache lock so one process counts at a time, and is abandoned after 30 seconds. While it is fresh, requests report it without running the capped count: page 1 of a 950,000-conclusion workspace went from a ~30 ms count to 7.9 ms in total in a local measurement (#1619)
- Ingest suggests which imported accounts are one person, experimental. `POST /workspaces/{workspace_id}/ingest/suggestions/refresh` queues a deriver task that scores pairs of imported accounts by their names, their emails, a person saying they are another account ("on GitHub as alexdev") and links to their own work in another source, and stores what it suggests. `GET .../ingest/suggestions` lists the open suggestions strongest first, with each account and the person it maps to now. `POST .../ingest/suggestions/{suggestion_id}/accept` links the accounts the way `POST .../ingest/link` does, and `.../dismiss` keeps them apart for good: a refresh adds and updates open suggestions but never reopens a dismissed one. `GET .../ingest/status` counts the open ones and says when a refresh is running. A person on an ingest record can carry `handle`, `aliases` (up to 10) and `email`, used only to make suggestions; the email is stored as a digest scoped to the tenant and workspace, never as text. Workspace and admin keys only. Migration `b8c2e4f1a9d3` adds the `ingest_suggestions` table (#1626)
- `GET /v3/experimental` lists the server's experimental features, each with its description and whether the server has it on, so a client can tell a feature that is off (405) from one the server doesn't have. Admin, workspace, peer and session keys can read it; a named-scope key cannot (#1662)
- Slack connector (experimental), `connectors/slack`: `honcho ingest from slack` imports a Slack workspace's channels through the CLI, and `honcho-slack export` writes them to JSONL files. It reads the public channels the app is in, or the channels named; a private channel only when named. A thread's replies stay in their channel, merged in by time and linked to the thread's parent (`metadata.reply_to`, `metadata.thread`), and each account carries its profile email, so a Slack account links to the same person on other sources. It doesn't follow a workspace live yet (#1673)
- Ingest suggestions (experimental) have model work past the identity rules: one model call over the workspace's roster (each account's tool, names and handle, an email marker, how much it wrote and a few messages that link elsewhere) groups the accounts that are one person, with `ORGANIZER_MODEL_CONFIG` (Claude Sonnet 5.5). `ORGANIZER_MODEL_ENABLED=false` turns it off for the server, and `{"organizer": {"model_enabled": false}}` for a workspace, leaving the rules alone. The model's pairs go through the rules' conflict check, and two accounts of one source are never linked by a model alone. A model suggestion a later call no longer makes is withdrawn. With no API key and no base URL for the model's transport, the rules run alone. On one team's real data (four sources, 98 known pairs), it linked 74 to 94 of them over five runs, with no wrong link, where the rules alone link 28, for about 8,600 model tokens per million ingested. Every model call's tokens count toward the Prometheus counter `organizer_tokens_processed` (by tenant, decision and token type), so organizer spend is exact per tenant (#1630, #1670)
- Ingest suggestions (experimental) also name accounts that look like bots their source didn't flag (`kind: "bot"`) and sessions whose records come mostly from bots (`kind: "noisy_session"`), with the evidence: a name that says it's automated, templated messages, posting on a fixed schedule, and never replying. Accepting a bot turns `observe_me` off for its person (refused when that person holds other accounts); accepting a noisy session turns its reasoning off. `GET .../ingest/suggestions` takes `kind`; suggestions carry `excluded` and, for a noisy session, `session`; `GET .../ingest/status` counts `bots` and `noisy_sessions`, and `rules` and `model` now count same-person suggestions only. Migration `34f66b471abf` lets `ingest_suggestions.kind` hold the two new kinds (#1630)
- Ingest (experimental): during the dry run a link moves the records already stored for review, with their sessions, so linking needs no reset; `POST .../ingest/link`, `unlink` and accepting a same-person suggestion return `moved_records` and `sessions`, and the dry-run link is refused when a person being merged has messages that aren't stored records. After each suggestion refresh in the dry run, the organizer applies the `high` same-person suggestions on its own (status `applied`); a workspace with `{"organizer": {"apply": false}}` only gets suggestions, and after the dry run the organizer only suggests. Accepting an applied suggestion confirms it, and `POST .../ingest/suggestions/{suggestion_id}/undo` takes back an applied or accepted link made in the dry run, putting every account the link moved back on the person it was on before, with its records, and dismisses the suggestion. `GET .../ingest/decisions` lists the workspace's decision log, newest first, optionally for one person (`peer_id`): each link the organizer applied, each suggestion accepted, dismissed or undone, and each direct link and unlink, with the accounts, evidence and confidence as they were and who decided. A move in the dry run takes the membership lock of each session it touches, brings back a kept person who had left a session the merged one was still in, and an unlink that would take a session past `SESSION_OBSERVERS_LIMIT` is refused. Migration `f56e3a1e49e8` adds the `ingest_decisions` table and the `applied` status (#1630)
- Ingest (experimental) follows a source live. During the dry run (until the workspace first derives, recorded as `workspaces.ingest_derived_at`), a record sent again with a later `revised_at` replaces the stored one, and a record `{"op": "delete", ...}` removes it for good, leaving a tombstone; the results report `updated` and `deleted`. Both are refused after the dry run. `derive: "auto"` stores records for review during the dry run and derives them as they arrive after it. `GET .../ingest/sync` lists the sources connectors follow, and `GET`, `PUT` and `DELETE .../ingest/sync/{source}/{source_instance}` read, save and forget one connector's position and health, so a second runner on the same source is refused. Migration `c4d9e1a7b2f6` adds `workspaces.ingest_derived_at` (backfilled for auto workspaces that already derived), lets `ingest_records` keep tombstones, and adds the `ingest_sync_states` table (#1630)

### Changed

- A page that ends its list (a non-empty page with no next page, or an empty page 1) reports the rows up to its end as `total` without running a count, so page 1 of a list that fits on one page runs one query instead of two (#1619)
- Peer card entries may cover durable work facts: ongoing roles and responsibilities, projects, things the peer owns or maintains, and the tools and environments it works in. The rule was that anything likely to change within six months stayed off the card, which kept rebuilt cards to a few lines. Entries carry no pronouns for the peer, and the dreamer never infers them (#1618)
- Migration `b7c1d9e4a2f6` drops the `tenants.tier` column, which nothing has read since 3.7.0 stopped returning it. Rolling back to 3.7.0 stays safe (#1657)
- Auto workspaces and the ingest API are off unless the server turns them on with `EXPERIMENTAL_AUTO_WORKSPACES_ENABLED` (`AUTO_WORKSPACES_ENABLED` under `[experimental]` in config.toml). Before, any key that could create a workspace could make one auto and use ingest. With the setting off, creating a new auto workspace and every `/workspaces/{workspace_id}/ingest` route answer 405 with the setting's name. An existing auto workspace still answers as a workspace, and its ingest routes work again once the setting is on. A deployment that uses ingest on 3.7.0 sets it when it upgrades. The API logs the experimental features that are on at startup (#1662)
- The deriver's per-tenant fairness metrics (`deriver_claims_total`, `deriver_claim_wait_seconds`, `deriver_inflight_units`) and the `DERIVER_TENANT_FAIRNESS_METRICS` setting that turned them on are removed. They were for load testing and off by default. A deployment that still sets the variable is unaffected (#1563)

### Fixed

- A `total` that is too high (a cached count taken before rows were deleted, or a full count taken in the background) no longer walks SDK clients past the end of a list. The page that ends the list reports the rows up to its end, and an empty page after the first reports at most the rows before it, so a client paging while `page < pages` stops there; before, it fetched empty pages up to the stale `pages` (#1619)
- Listing sessions with `in_no_scope` no longer slows down with the square of the workspace's size. Postgres could plan the filter to read every session membership in the workspace once per session, for both the page and its total, so one request on a large workspace could run for a very long time. The filter now matches each session to the workspace's scope memberships by equality, which Postgres runs as a single hash anti join (#1620)
- Removing many sessions from a scope at once no longer times out. Each removal ran as its own deriver task, and the tasks updated the same rows in parallel, so they waited on each other's locks until statements timed out, and adding sessions back to the scope timed out behind them. All removals from one scope now run in order on one worker (#1658)

## [3.7.0] - 2026-11-24

### Added

- Auto workspaces and the ingest API, both experimental, import history from another system, such as a chat server or a repository, and model the people in it. `auto: true` on `POST /workspaces` creates an auto workspace; only a new workspace can be made auto, and asking for it on an existing workspace that isn't auto is a 409. `POST /workspaces/{workspace_id}/ingest` takes up to 100 source records per request, each with its source identity, container, author and participants, creates the sessions, peers and messages they map to, and reports each record as created, duplicate or rejected, so an import can be sent again safely. Records sent with `derive: "later"` are stored without being derived until `POST /workspaces/{workspace_id}/ingest/derive` releases them. `GET .../ingest/status`, `.../ingest/people` and `.../ingest/sessions` show what an import became before it is derived, and `POST .../ingest/link`, `.../ingest/unlink` and `.../ingest/reset` merge one person's several accounts and start an import over. Nothing is derived about people marked as bots, and imported history is summarized once rather than at every interval. The record format is published as a JSON Schema, `docs/schemas/ingest-record.v0.json`. Migration `7dbf160eb7c9` adds the ingest tables and `workspaces.auto_enabled_at`. Ingest may change or stop working without notice (#1584, #1587, #1588, #1593, #1606, #1608, #1622)
- A webhook endpoint can subscribe to event types. Registering an endpoint accepts `event_types`, and delivery sends it only those types. Without a list it receives every type, so existing endpoints are unchanged. Registering a URL that already exists with `event_types` set replaces its list, `null` resets it to every type, and leaving the field out keeps it as it is. `test.event` reaches every endpoint and can't be subscribed to. An empty list or an unknown type is a 422. Migration `0e32bf9d5a22` adds the nullable `webhook_endpoints.event_types` column (#1581)
- A peer's session join time can be set by the caller. `joined_at` is accepted next to `observe_me` and `observe_others` wherever a session-peer configuration is sent: `peers` on `POST /sessions`, `POST` and `PUT /sessions/{session_id}/peers`, and `PUT /sessions/{session_id}/peers/{peer_id}/config`. A search with `peer_perspective` only returns messages created at or after the peer's join time, and that time was always the moment the peer was added, so messages imported with their original dates were hidden from it. A supplied `joined_at` always applies, including to a peer that is already in the session, which is how an existing import is repaired; without one nothing changes. It is write-only (not stored in the configuration, not returned), a timestamp without a timezone is read as UTC, and a time more than five minutes in the future is a 422. Changing the join time of a peer that is already in a session needs a key that can edit the session (session-level or broader): a peer-scoped key that sends `joined_at` to `POST /sessions` for an existing session gets a 401 (#1613)
- `POST /workspaces/{workspace_id}/dreams/list` takes the shared `filters` object, so a caller can list the dreams that started in a date range, for example `{"filters": {"started_at": {"gte": "...", "lte": "..."}}}`. The filterable fields are `started_at`, `finished_at`, `observer_id` and `observed_id`; any other field is a 422. The filter is ANDed with the top-level `observer_id` and `observed_id`, and `total`, `pages` and cursor paging count only the matching dreams (#1604)
- `DB_SEARCH_STATEMENT_TIMEOUT_MS` (default 60000; `0` disables) is a time budget for each message search, and for each of the dialectic's exact-text message searches. It covers the whole search, not each of its statements: every statement is limited to the time the search has left. A search that runs out fails with a 504 instead of running to completion after its caller has given up, as one with a bad query plan could for many minutes while client retries started more copies. A lower `statement_timeout` already set on the database or role is kept. The limit is set with `SET LOCAL` in a short transaction of the search's own, so it never applies to anything else that later uses the same pooled connection (#1637)

### Changed

- Representation History is kept indefinitely by default. `DREAM_HISTORY_RETENTION_DAYS` now defaults to unset, not 30, and with it unset the reconciler no longer prunes any run; deleting a conclusion, its session or the workspace still removes what history recorded of it. Setting a window keeps the old behavior. Only an unset value means indefinitely: a set value must be 1 to 3650, and an empty value or 0 refuses boot. Setting a peer card through `PUT /peers/{peer_id}/card` now deletes the cards dreams recorded for that observer and peer, so text the new card replaces is no longer readable in history; the runs still report `peer_card_updated` (#1590)
- Tenant responses from `/v3/tenants` no longer carry `tier`. Create still accepts one and ignores it, so existing callers keep working (#1636)
- `deriver_queue_items_processed` also counts the dream and deletion items the deriver finishes. Before, it counted only representation and summary items (#1629)

### Fixed

- Concurrent requests that create the same new peers no longer deadlock. Two requests naming the same new peers in opposite orders (a message batch from alice then bob, and one from bob then alice) could each wait on the other's insert, and the loser got a 500. New peers are now inserted in name order (#1589)
- Concurrent member changes on one session no longer deadlock. Two replaces of a session's members with different sets, or a replace and a remove, locked rows in opposite orders and one got a 500. Replaces and removes of one session now run one at a time (#1594)
- A member removed while another request re-added them no longer ends up with `left_at` earlier than `joined_at`, and a remove that waited while its session was deleted no longer ends the deleted session's memberships (#1616)
- The deriver unwraps a structured-output answer that an OpenAI-compatible proxy returned nested in a tool call (`{"name": "json_tool_call", "arguments": {...}}` and similar). Before, each such answer was rejected and retried, and when every attempt failed the batch's first queue item was marked errored and never derived (#1586)
- A message write that fails no longer leaves a newly created session or new session memberships behind: the session is created in the same transaction as the messages (#1612)
- A message is saved together with the queue work that derives it. `POST /sessions/{session_id}/messages` and `POST /sessions/{session_id}/messages/upload` committed the messages first and queued them afterwards in a background task that logged and dropped any failure, so a message could be saved and never derived. Both now insert the messages and their queue rows in one transaction: if queuing fails, the request fails and nothing is saved, so the client can retry it. A deadlock or serialization failure reruns the write up to twice before failing; a lock or statement timeout fails it at once (#1621)

## [3.6.2] - 2026-11-19

### Fixed

- The check for due dreams no longer fails when many collections are due. It loaded every candidate's workspace and session in one row-value `IN` list, which Postgres rejects with `stack depth limit exceeded` once the list is long enough, and its other lookups bound one parameter per candidate. The deriver metrics poller runs the same check, so a failure also froze the deriver queue metrics and, with `DERIVER_SCHEDULER=api`, stopped due dreams from being enqueued. The lookups now run in batches, and the work-unit and tenant lists are each sent as one array parameter. (#1623)

## [3.6.1] - 2026-11-10

### Changed

- Migration `e5fe7f8bcf62`, the 3.6.0 revision that adds `tenant_id` to every tenant-scoped table, no longer blocks reads and writes while it runs. It did all of its work in one transaction, so every table whose keys it rebuilt stayed locked until the end, which took longer the bigger the database was. It now commits after each statement: the new unique and primary-key indexes build concurrently, the new foreign keys are added `NOT VALID` and then validated, and each primary key is swapped onto its new index in one short statement, so the previous release can keep serving during the upgrade. The index builds and the foreign-key validation run under a 60-minute `statement_timeout` instead of the migrations' 5 minutes. A run that stops part-way can be run again, and each step skips what is already done. The revision id and the resulting schema are unchanged. An instance already on 3.6.0 ran the earlier version and is not affected; an upgrade from 3.5.x or earlier runs this one (#1574)
- The `representation.completed` and `agent.tool.summary.created` CloudEvents carry a `run_id`, and the `llm.call.completed` events of that deriver batch or summary carry the same `run_id` (their `llm.call.traced` events carry it as `trace_id`), so a batch or a summary can be joined to its LLM calls by id instead of by message ids or token counts. Before, `run_id` was null on these LLM-call events. A short and a long summary of the same message get separate ids. With `TELEMETRY_HIGH_VOLUME_SAMPLE_RATE` below 1.0, these LLM-call events are now sampled per run, so a call and its retries are kept or dropped together. Langfuse traces are unchanged (#1576)

### Fixed

- Deleting a session or a workspace no longer deadlocks with a deriver worker that is finishing a batch for it. Deletion removed the work unit's claim row before its queue rows, and a worker marking its batch done writes them in the other order, so Postgres aborted one of the two (`40P01`). Deletion now deletes the queue rows first, then the claim, and both sides lock their queue rows in id order (#1577)
- Session deletion deletes the session's vectors from an external vector store (turbopuffer, LanceDB) after its transaction commits, as workspace deletion already did. Before, it deleted them inside the transaction, so its row locks were held across those network calls, and a transaction that rolled back left live messages and conclusions without vectors (#1577)
- The deriver's other multi-row queue writes can no longer deadlock with a session or workspace deletion over the same rows. Clearing a work unit's retry count and marking a malformed or tenant-less work unit errored now lock their rows in id order, and the reconciler's cleanup of processed queue items skips rows another transaction holds and removes them on its next pass (#1580)

## [3.6.0] - 2026-11-05

### Added

- Multi-tenancy: one deployment can serve many tenants, behind `MULTI_TENANT` (default off). Every tenant-scoped table now carries a `tenant_id` that leads its primary key, unique constraints and foreign keys. With the flag on, Postgres row-level security scopes every read and write to the tenant named by the caller's JWT, which must carry a tenant claim (`tn`); an admin key is admin only within its own tenant. Each tenant's vectors live under their own namespace, keyed by the tenant's `vector_correlation_id`, and a tenant without one is refused rather than given an empty namespace. With the flag off nothing changes: Honcho runs single-tenant on plain Postgres, and the optional `TENANT_ID` names the instance's tenant (default `default`). It is fixed for the life of the database, and boot is refused if the rows carry another tenant (#1264, #1546)
- Tenant registry at `/v3/tenants`, for a control plane that provisions tenants: create (idempotent; the same id with different fields is a 409), get, list, delete, and `PATCH` for `derivation_paused` and a set-once `vector_correlation_id`. It authenticates with `TENANT_API_SECRET`, not a JWT, and is disabled unless both that secret and `MULTI_TENANT` are set (#1264)
- The deriver claims work round-robin across tenants, so one tenant's backlog cannot starve another's, and skips the billable work of a tenant with `derivation_paused` set. Deletion, webhooks and other maintenance keep running, and paused work stays queued and is reported on its own per-tenant gauges. `DERIVER_TENANT_FAIRNESS_METRICS` (default off) adds per-tenant claim counts, claim wait and in-flight units. Under `MULTI_TENANT`, CloudEvents carry a `tenantid` attribute, the attribution counters a `tenant_id` label, and Sentry a `tenant_id` tag (#1264)
- Startup refuses to boot under `MULTI_TENANT` when isolation cannot hold: a transaction-mode pooler (`DB_POOLER_MODE`), RLS not enforced, no RLS-bypassing service role (`DB_SERVICE_CONNECTION_URI`), auth disabled on an API instance, or a tenant role that can read a partition directly. Every deployment, single-tenant included, also refuses to boot when the deriver's `queue_item_batches` table or its triggers are missing (#1264, #1552)
- Representation History: each dream is recorded as a run, readable through `POST /dreams/list` (newest first, filtered by `observed_id` and optionally `observer_id`) and `GET /dreams/{run_id}`. A run lists the conclusions the dream created, each with the conclusions it was derived from; the conclusions it removed, as they read when removed, including ones a near-duplicate from the same dream replaced (`replaced_by`); and the peer card before and after. Each change is recorded in the transaction that makes it, so failed and interrupted runs show what they committed. Created conclusions and their sources are resolved when the run is read: `current`, `removed` (with the text it had and `removed_in_run`), or `unavailable` once deleted. Only removed conclusions' text is copied; deleting their session deletes the copies, and deleting a conclusion through the API deletes its copy, including one a dream already removed; deleting a workspace deletes its history. Changes are kept for `DREAM_HISTORY_RETENTION_DAYS` (default 30); after that a run keeps only the created conclusions that still exist and gets `pruned_at`, and a run with nothing left is deleted. Recording can be turned off with `DREAM_HISTORY_ENABLED=false`. Workspace and admin keys only. DDL-only migration `a7e3c1d9f2b4` adds `dream_runs` and `dream_run_changes` (#1542)
- `DB_OWNER_CONNECTION_URI` (optional) is the connection migrations run on; unset, they use `DB_CONNECTION_URI` as before. When it is set, the migrations grant the app role (and `DB_SERVICE_CONNECTION_URI`'s role, if set) access to the tables and sequences the owner created, so the app can run as a role that owns nothing. Under `MULTI_TENANT` the owner also owns the message-search functions, so it must be able to bypass RLS; the startup validator refuses to boot otherwise (#1264)
- `INSTALL_SURPRISAL` Docker build argument (default `false`) installs the scikit-learn dependencies for surprisal-based dream sampling, independently of `INSTALL_LANCEDB`. Both example Compose services pass it through. Any value other than `true` or `false` fails the build (#1522)

### Changed

- Upgrading runs 14 migrations. `e5fe7f8bcf62` adds `tenant_id` to every tenant-scoped table and rebuilds their primary keys, unique constraints and foreign keys with `tenant_id` first. Adding the column is catalog-only, but the key rebuilds block writes to each table while they run, and take longer the bigger the table is. Each statement runs under the migrations' 5-minute `statement_timeout`, so plan a window for a large database. An upgraded database keeps its tables unpartitioned. The new and replaced indexes (conclusion lists, peer context, session context, session peers, the reconciler claim, message text search) build without a long write lock; to build them ahead of the upgrade, run the steps in `migrations.utils.create_index_online` by hand under the same names, and the revisions find them done. Releases from 3.2.2 on run against the new schema, so they stay safe rollback targets (#1264)
- The deriver caps its concurrent work units at `DERIVER_WORKERS_PER_POOL_CONNECTION` (default 4.0) times its DB pool (`DB_POOL_SIZE` + `DB_MAX_OVERFLOW`), so `DERIVER_WORKERS` can no longer exhaust the pool under load. With the default pool that is 120 units, so it only lowers a deriver that runs a small pool with many workers; the deriver logs the cap at boot when it binds and exports it as `deriver_effective_worker_cap`. Deployments on `DB_POOL_CLASS=null` are not capped. `DERIVER_WORKERS` now accepts up to 512, from 100 (#1264)
- The deriver claims from `queue_item_batches`, a one-row-per-work-unit aggregate that triggers on `queue` keep current, instead of aggregating the queue on every poll. The migration backfills it from unprocessed items, so an instance upgraded mid-backlog claims exactly what was pending (#1264)
- Message search indexes lead with `tenant_id` and `workspace_name`, so a search narrows to the workspace before reading the heap. They need `btree_gin`, which the migrations create; where the migration role can't create it, the old indexes stay and search works as before (#1264)
- The dream-due scan reads per-collection counters of explicit conclusions, which the document writers keep current, instead of grouping every explicit conclusion on each pass (#1264)
- Offset-paginated list totals are counted up to `PAGINATION_COUNT_LIMIT` (default 100,000) and reported as that limit plus one when there are more, so a list call on a large workspace no longer counts every row on every page. Pages still reach the end of the list, and cursor pagination is unchanged (#1500)
- Under `DERIVER_SCHEDULER=api`, one API replica measures the deriver backlog, enqueues due dreams and cleans up stale claims for the fleet, under a lease in Redis, and the others serve its snapshot. Before, every replica ran the same cross-tenant counts. Without Redis, or on any Redis error, each replica measures for itself as before (#1557)
- The reconciler's pending-document gauge counts up to 100,000 instead of running an uncapped count on every pass (#1552)
- Message and conclusion reads (lists, lookups, search, session context, representation, clone) also skip rows under a tombstoned workspace, peer or session, matching parents within the tenant. Representation History does the same: a run about a tombstoned peer or in a tombstoned workspace is not listed and its `GET` is a 404, and conclusions and removed copies from a tombstoned session resolve as `unavailable`. Migration `4f9c2a7e8d31` adds two partial indexes on tombstoned peers and sessions, built online. Nothing sets `deleted_at` yet, so behavior is unchanged (#1474, #1548, #1559)

### Fixed

- A Redis error no longer fails a request that reads a cached workspace, peer, session or collection: the read falls back to the database and logs a warning. `CACHE_MAX_CONNECTIONS` (default 50) sets the Redis pool size per process, or per node with `CACHE_CLUSTER`; before, the cache library's default of 10 applied. When a Redis Cluster client cannot initialize (for example, no startup node answers), the error is now raised as a `ConnectionError`: startup retries and then falls back to the in-memory cache, and a request reads the database. Before, the client was left with no nodes, and its next command raised `IndexError` (#1550)
- `GET /workspaces/{id}/queue/status` counts with one row per session instead of one row per queue item, so a large backlog no longer makes it slow. The response is unchanged (#1550)
- Each process runs at most a quarter of its DB pool (`DB_POOL_SIZE` + `DB_MAX_OVERFLOW`) of message enqueue writes at once, so a burst of enqueues cannot take every connection from request handlers (#1550)
- A tool loop on the Anthropic transport no longer fails with a 400 (`thinking.signature: Input should be a valid string`) after a proxy serves one of its rounds from a non-Anthropic fallback. That round's thinking block has no signature, and Anthropic rejects any request that replays one. When a request holds an unsigned thinking block, the Anthropic backend removes every thinking block from it and keeps the text and tool calls; budget-thinking models (Claude 4.5 and earlier) run that call with thinking off, and adaptive models keep their thinking settings. Requests whose thinking blocks are all signed are unchanged (#1529)
- A tool loop whose fallback model on another provider answered a round no longer fails when the next round goes back to the primary (Anthropic: `Unexpected role "tool"`; OpenAI: rejected Anthropic content blocks). History is kept as typed messages and rendered for each attempt's provider (#1501)
- Message and conclusion creation no longer returns 422 when content quotes a tokenizer special token such as `<|endoftext|>`. The string is tokenized as ordinary text everywhere content is counted or embedded, including the token estimators, which used to fall back silently to a length guess (#1517)
- A queue item with a malformed work-unit key no longer stops the deriver. Before, it leaked the worker's slot, so a one-worker deriver stopped claiming for good. Its pending rows are now marked processed with a sanitized error, and the worker's slot is released even if cleanup fails (#1507)
- A structured-output attempt that fails is recorded in LLM telemetry and Langfuse with the model's raw output, and an attempt whose response the deriver rejects (an empty, truncated, filtered or refused representation) is recorded as an error instead of a success. Langfuse generations carry `outcome` and `error_class` metadata so failed ones can be filtered (#1498)

## [3.5.0] - 2026-10-29

### Added

- The workspace session list can report and filter by scope membership. `?include_scopes=true` gives each session a `scopes` list of the scopes it is in (`[]` for none), fetched in one query per page; without it the response is unchanged. Body `scope` lists only that scope's sessions (404 if the scope doesn't exist) and `in_no_scope: true` lists only sessions in no scope; both combine with `filters` and pagination, and `total` counts the filtered result. Clients no longer need to list every scope's members to show which scopes a session is in (#1477)
- The scope list can filter by name and count each scope's sessions. Body `filters` takes `{"id": {"icontains": "sup"}}` and the other list operators, matching the unprefixed scope name (never the internal `scope.` prefix), plus `created_at` and `metadata`. `?include_session_count=true` gives each scope a `session_count` of its active member sessions, counted the same way `scopes/{id}/sessions/list` lists them, in one query per page; without it the response is unchanged (#1478)
- `POST /scopes/{scope_id}/sessions/remove` removes up to 100 sessions from a scope in one request, mirroring bulk add. The batch is all-or-nothing: if any named session doesn't exist it returns 404 and no membership changes. Sessions that aren't members are ignored, and only sessions whose membership actually ended get a `scope_removal` reconciliation task, so a stray ID can't clear the scope's dream notes. Memberships are locked in session order, so it can't deadlock against a concurrent bulk add of the same sessions (#1480)
- `DIALECTIC_MAX_QUERY_LENGTH` (`[dialectic] MAX_QUERY_LENGTH`) sets the longest peer chat `query` accepted, in characters, up to 200,000. It defaults to 10,000, the previous fixed limit, so nothing changes unless you raise it; workspace chat keeps its fixed 10,000-character limit. The dialectic's prefetch search now truncates a query over the embedding token limit instead of erroring and silently losing every prefetched conclusion (#1443)
- Explicit conclusions cite the messages they came from. The deriver emits `source_indices` per conclusion, resolved against the batch and stored as edges in a new `conclusion_source_messages` table (DDL-only migration `c4d8e2f6a1b3`, no backfill: citations are per-derivation, so rows written earlier surface null). Conclusions responses carry `source_message_ids` (public message ids, citation order; null for derived levels), and `source_message_ids` joins the documents filter allowlist with the same `contains` / `in` / bare-list grammar as `source_ids`, so `POST /conclusions/list` answers "which conclusions cite this message?". Cited messages may belong to any peer in the batch, not only the observed one. When a conclusion is derived again, exact or semantic deduplication merges the new citations into the kept conclusion, and copies made when a session joins a scope keep theirs. The batch-level `message_ids` metadata is unchanged (#935)

### Changed

- Updating a workspace's `configuration` replaces the stored object instead of merging into it, so `{}` clears explicit settings and the workspace falls back to system defaults. Before, keys left out of the update were silently kept. Omitting `configuration`, sending null, or updating only metadata leaves it as it is; peer and session configuration updates still merge. To change one setting, send the full configuration (#1458)
- Peer chat (the dialectic) answers as a single turn. Answers no longer end with an offer or a question the caller can't reply to ("If you want, I can…", "Which statement is correct?"); contradictions in memory are still reported. A query where a harness wraps the end user's message is no longer answered as if Honcho were the assistant in that conversation. Workspace chat is unchanged (#1451)
- Streamed peer and workspace chat return the answer the dialectic's tool loop already has, instead of discarding it and making a second, streamed LLM call over the same context. A streamed answer now usually arrives as a single chunk when the loop finishes rather than token by token; only an answer synthesized at the tool-call limit still streams as it is generated. Streaming saves that extra call, returns the same answer as non-streaming, and no longer comes back empty when the extra call returned only thinking (#1443)
- Groundwork for deleting workspaces, peers, sessions and messages. Migration `d8c4f6a2b901` adds a nullable `deleted_at` column to each (no default, backfill or index), and workspace, peer, session and scope reads skip rows that are tombstoned or whose parent is. Nothing sets `deleted_at` yet, so behavior is unchanged (#1429, #1450)
- Langfuse Python SDK upgraded from 4.6.1 to 5.0.2, which sends traces on the Langfuse v4 ingestion path ahead of Langfuse Cloud's v4 cutover on 2026-11-16. Self-hosted Langfuse must be v4.59.0 or later; a v3 server no longer receives Honcho's traces. Observation metadata values are now JSON-encoded on the span (`"honcho"` rather than `honcho`), so saved Langfuse metadata filters written against the old shape may need updating. Trace names, user ids and the trace tree are unchanged (#1452)
- Summaries the provider withholds for their content (finish reason `content_filter`, `safety`, …) are no longer reported to Sentry as errors, since nothing on Honcho's side can fix them. They are counted in the `summary_rejections` metric with `reason="content_filtered"` instead (#1457)

### Fixed

- Removing a session from a scope and adding it back no longer loses the scope's memory of that session. The removal's cleanup task could run after the re-add (another deriver replica, a retry, a backlog) and soft-delete the session's scope conclusions, including ones derived after the re-add, plus the scope's dream notes and the session's backfill status. The cleanup now locks the membership and skips if the session is a member again. Session and workspace deletion now delete memberships before conclusions, in the order the cleanup takes them, so the two can't deadlock (#1479)
- Chat, the deriver, summaries and dreams no longer fail when an OpenAI-compatible model returns a usage total but omits the prompt and completion counts. The answer is kept and the missing counts are recorded as zero, instead of the request erroring and being sent again (#1460)
- Claude 5.x models work as configured models instead of failing over to the fallback. The Anthropic backend sends adaptive thinking with an `effort` instead of a thinking budget on Claude 4.6+ and 5.x, relaxes a forced `tool_choice` to `auto` on models that reject it (Opus and Sonnet 5.5), skips the assistant prefill where it's rejected, and stops replaying earlier thinking blocks once the tool loop has changed the tools or history (#1442)
- Requests the API can't store or parse return 422 instead of 500: a path ID that fails the name pattern on a get-or-create route, a number outside Postgres's range, NUL or a lone surrogate in a JSON field, a `page` above 2^31−1, and a malformed or empty PDF upload. NUL is stripped from workspace, peer and message `configuration`, as it already was from metadata. A numeric metadata filter (`{"gte": 0}`) no longer fails when the key holds mixed value types; strings that aren't safely numeric drop out of ordered comparisons. Two requests racing to create the same workspace no longer turn the loser into a 409 (#1445)
- Peer cards written by the agents' `update_peer_card` tool and session summaries no longer fail to save when the model output contains a NUL character, which Postgres rejected along with the whole write. NUL is stripped first, and a summary that is only NUL is retried like an empty one (#1455)
- When a message is both a short and a long summary boundary (every long boundary under the default 20/60 cadence), both summaries are now kept. The two saves run concurrently, and each wrote back the whole summaries map it had read, possibly from cache, so the later one could drop the other or revert it to its previous version. Each save now merges only its own entry, on the server (#1493)
- A summary that fails to fetch or save at such a boundary is no longer dropped without a trace. Only a refused (empty) summary reached the queue; any other failure let the queue item complete with no log line, and that window of messages never reached a later summary. Every failure is now logged with its summary type and raised to the queue, preferring a transient error so the item is retried. On the retry, a summary that was already saved is skipped (#1493)
- A deriver queue item whose error message contains a NUL or a lone surrogate is now marked errored. Postgres rejected that error text, so the item was never marked and the worker ran it again straight away, LLM call included, over and over. Those characters are now stored escaped (`\x00`, `\ud83d`). If marking an item errored fails for any other reason, the worker now releases the work unit and backs off instead of rerunning the item at once (#1492)

### Security

- pypdf moves from 6.18.1 to 6.21.2 for three high-severity advisories where a crafted PDF makes parsing run for a long time (GHSA-gmh7-3g9r-mjh5, GHSA-jr96-gvgh-j3r4, GHSA-6c7f-9265-g8fw). `POST .../messages/upload` passes any authenticated caller's PDF to the parser. Parsing also moves off the event loop, so a slow PDF holds up only its own upload instead of every request on that API worker (#1476)

## [3.4.1] - 2026-10-23

### Security

- The Docker image ships certifi 2026.10.19, up from 2026.4.22, so outbound TLS from the API and the deriver (LLM providers, embeddings, webhooks) verifies against the current CA bundle. The build's uv moves from 0.9.24 to 0.13.5. Self-hosted deployments that install from `uv.lock` need uv 0.13.5 or newer: older uv ignores the lockfile's per-package `exclude-newer` override for certifi and resolves an older bundle (#1439)

### Fixed

- In filters, a `"*"` wildcard or an empty `{}` now counts as TRUE inside `AND`, `OR` and `NOT` instead of being dropped. `{"OR": [{"id": "*"}, {"id": "bob"}]}` used to narrow to bob and now matches every row, and `{"NOT": [{"id": "*"}]}` or `{"NOT": [{}]}` used to match every row and now matches none. A wildcard or `{}` at the top level still selects every row. `source_ids: ["a", "*"]` now matches conclusions linked to `a` instead of every conclusion. Queries never widen past their workspace (#1433)
- LLM calls no longer retry a request the provider rejected outright when no fallback model is configured. A 4xx other than 408, 409, 425 or 429 (for example a 400 for a prompt over the context window, or a 401) now fails on the first attempt instead of being sent three times with about 8s of backoff. Transient failures (408, 409, 425, 429, 5xx, connection errors) and the response checks that consume attempts (refused or empty summaries and representations, structured answers that miss their schema) are retried as before. With a fallback configured nothing changes: the rejected request is still retried and the final attempt goes to the fallback. Applies to the deriver, summarizer, dialectic and dreamer, which all call through `honcho_llm_call` (#1435)
- Session summaries stay under a new input budget, `SUMMARY_MAX_INPUT_TOKENS` (default 100,000). The summary window is chosen by message count, so long messages could produce a prompt larger than the model's context window. The provider then rejected it, the summary was not saved, and every later summary of that session failed the same way. The oldest messages in the window are now dropped to fit, with a warning in the log, and a single message too large for the budget on its own is clipped. Windows that already fit are unchanged. Startup fails if the budget is less than twice the larger of `SUMMARY_MAX_TOKENS_SHORT` and `SUMMARY_MAX_TOKENS_LONG`, since the previous summary is always sent in full and messages need room beside it (#1449)

## [3.4.0] - 2026-10-20

### Added

- Workspace, peer and session responses carry `uid`, the immutable identifier Honcho assigns (the row's internal id). `id` is unchanged and stays the client-chosen name, so clients can start storing `uid` as a reference that won't move if names become renameable. Every route that returns these objects includes it: get-or-create, list, update, clone, session peers, peer sessions and scope sessions. Additive, no migration (#1394)
- Named-scope API keys: a key bound to one named scope, for recall and for message ingestion (including creating new member sessions). Recall automatically uses the key's projection, session access requires active scope membership, and a restricted key cannot enroll unrelated sessions or use global resource routes. New keys carry a dedicated JWT audience, so an older server rejects them instead of ignoring the scope claim and granting workspace access. On self-hosted instances with authentication enabled, mint one with `scripts/generate_jwt.py`; the scopes documentation lists the supported routes and limits. Managed (Groudon) keys need separate support, and the high-level Python SDK and CLI helpers still attempt workspace provisioning, so restricted callers use REST or the SDKs' HTTP transports (#1341)
- Dreamer working memory, all opt-in and off by default so today's behaviour is unchanged: the dreamer and the dialectic show the agent its remaining tool budget (`DREAM_BUDGET_ENABLED` / `DIALECTIC_BUDGET_ENABLED`) and a brief describing how memory is laid out, with conclusion counts by level and, for the dreamer, the conclusions created since the last dream (`DREAM_BRIEF_ENABLED` / `DIALECTIC_BRIEF_ENABLED`). The dreamer also reserves a write window at the end of each pass so planned writes are not lost when the iteration limit hits, and keeps capped working notes per representation from one dream to the next (`DREAM_NOTES_MODE`: `off`, `shadow` or `on`). Deduction and induction get their own iteration limits (`DREAM_DEDUCTION_MAX_TOOL_ITERATIONS` / `DREAM_INDUCTION_MAX_TOOL_ITERATIONS`); `DREAM_MAX_TOOL_ITERATIONS` now applies to card refresh only. Telemetry gains `hit_iteration_limit`, `write_window_used` and the `notes_*` / `new_conclusions_*` fields (#1378)
- Telemetry emits `workspace.created`, `peer.created`, `session.created` and `scope.created` CloudEvents, once per row actually inserted, including resources created implicitly (posting messages into a new workspace, a workspace created through `POST /peers`). Repeat requests emit nothing. Still gated by `TELEMETRY_ENABLED` (default `false`), so self-hosted deployments without telemetry are unaffected (#1360)

### Changed

- This release includes a migration. It adds a `deletion_generation` counter (`INTEGER NOT NULL DEFAULT 0`, a catalog-only change) to workspaces, sessions and collections, and five partial indexes over unprocessed queue rows so pending work can be found by the peer, session or scope peer it touches. Nothing reads the counter or the indexes yet; they prepare the deletion lifecycle work, and the previous release's code runs fine against the new schema. The indexes are built `CONCURRENTLY`, so writes continue, but a build waits for open transactions that touched `queue` and for any older snapshot in the database, and after 60 minutes the migration fails and leaves an invalid index, which the next run drops and rebuilds. One index (`ix_queue_pending_observers`) needs the `btree_gin` extension; where it cannot be created, the migration skips that index and logs the statement to create it later. On large or busy databases, build the indexes ahead of the upgrade with the statements in the troubleshooting guide, and the migration then has nothing to do (#1409)
- Startup warns when an LLM API key is set for a transport no workload uses — across primary models, fallbacks, every dialectic level and embeddings — as provider migrations can leave populated credentials behind silently. The warning names only the setting, never the value, and does not block startup (#1344)

### Fixed

- `provider_params.thinking_tool_choice_conflict` now applies on the OpenAI transport, where Anthropic models behind an OpenAI-compatible proxy used to ignore it. With thinking requested, it covers structured-output requests (the proxy turns the schema into a forced tool call) and forced tool choices. `override_thinking` drops thinking for the call; `override_tool` relaxes the tool choice to `auto` and requests the schema as `json_object`; `throw` raises. Unset leaves requests unchanged, but a config that already sets the key on the OpenAI transport now has it applied, including against OpenAI's own reasoning models, so set it only where the model is Anthropic. An unknown value now fails config load instead of failing requests with a 422 at runtime. Previously a proxy could leave the schema tool optional when thinking was on, so chats with a `response_format` could come back as prose and fail with a 500 (#1402)
- The deriver accepts `PromptRepresentation.explicit` as a bare string or a list of strings from OpenAI-compatible structured-output backends, coercing each non-blank string into an observation instead of failing validation and dropping the whole batch to the empty fallback. Blank strings are dropped; genuinely malformed shapes still raise (#538)
- The deriver fails loudly on malformed or degraded structured output instead of silently discarding the batch as an honest empty: bad payloads raise inside the retried LLM call, so they are retried, reach the fallback model, and error the queue item if every attempt fails. A clean-stop `{"explicit": []}` is still accepted. The summarizer gets the same treatment for blank responses cut off or filtered. Failure telemetry carries only the failure class, model and a payload digest, never the payload (#1373)
- A chat request whose `response_format` answer still fails its schema after retries returns 422 (`The model's answer did not match the requested response_format`) instead of an opaque 500 that the SDKs retry and Sentry drops (#1379)
- Tool-loop answers that miss their `response_model` — a plain-string refusal, or `json_object` mode's empty answer — are checked inside the retried call and raise, so they use the configured retries and fallback model before the request fails, instead of returning as a success and only then failing validation (#1393)
- Dialectic chat no longer overflows the prompt on oversized tool output: message tools scope sessions in SQL instead of binding every session name as a parameter (which past 65,535 sessions hit the PostgreSQL parameter cap), tool error text is capped at `LLM.MAX_TOOL_OUTPUT_CHARS` instead of returning the expanded SQL statement to the model, and prompt truncation caps a single tool result at half the budget and drops middle units before the opening query (#1390)
- Request bodies containing a lone surrogate escape (the half of a split emoji, or text decoded with the wrong codec) return the usual 422 validation body instead of a 500, so clients lose the single bad field's error rather than the whole batch (#1387)

## [3.3.0] - 2026-10-09

### Added

- ChromaDB vector store backend: set `VECTOR_STORE_TYPE=chromadb` and pick a client with `VECTOR_STORE_CHROMA_CLIENT_MODE`: `http` (self-hosted Chroma server, the default) or `cloud` (Chroma Cloud, needs `VECTOR_STORE_CHROMA_API_KEY`). Embedded `persistent` mode is rejected at startup, since it isn't safe across Honcho's API and deriver processes. Each Honcho namespace gets its own Chroma collection and index. Ships as an optional extra (`uv sync --extra chromadb`), so default installs and the Docker image don't include it (#868)
- Custom instructions reach every agent, not just the deriver. A new top-level `custom_instructions` in workspace and session configuration is the shared fallback, and `summary`, `dialectic` (new section), `dream`, and `peer_card` each take their own `custom_instructions` override. Message, session, and workspace levels are checked in that order and the first that sets a value wins; within a level the module's value beats the shared one, and `""` means no instructions. `reasoning.custom_instructions` stays deriver-only, and `peer_card` instructions add to the dream instructions without falling back to the shared value. No migration: configuration is JSONB (#1303)
- Telemetry records custom instructions. `representation.completed`, the summary event, `dialectic.completed`, and `dream.specialist` carry `custom_instructions_tokens` and `custom_instructions_source` (e.g. `session.shared`, `workspace.summary`); `llm.call.traced` links the injected text through `custom_instructions_ref`; Langfuse generations carry it under the `custom_instructions` metadata key. Additive fields, so `_schema_version` is unchanged (#1309)
- `python -m src.migrate [revision]` runs migrations under a Postgres advisory lock, so replicas that start together no longer race on `alembic upgrade` (`tuple concurrently updated`). A waiter polls for up to `DB_MIGRATION_LOCK_WAIT_SECONDS` (default 300), then fails naming the holder's pid. `scripts/migrate_db.py` and `scripts/provision_db.py` wrap it (#1268)
- List endpoints take an opt-in `cursor` query parameter: send it empty for the first page, then pass each response's `next_page`. Cursor mode returns a keyset-paginated page with no `COUNT` and one index seek per page, so deep walks stay cheap. Without `cursor` the response is the unchanged `Page`, and a server that predates this ignores the parameter, so clients can detect support from the response shape. A malformed cursor returns a 400 (#1326)

### Changed

- The deriver prompt states the target peer's id as the subject of every conclusion about that peer, instead of "the target peer" or "the user" (#1273)
- `search_messages` (and the `search_memory` fallback and `search_messages_temporal`) drops whole trailing snippets when its output exceeds the tool budget and appends `[N of M snippets shown - K omitted to fit output budget]`, instead of cutting the text mid-snippet with no notice. Tool-call telemetry reports `was_truncated` and the pre-truncation size (#1265)
- Reconciler backfills are registered through a generic `Backfill` definition, each scheduled as `reconciler:backfill.<name>` only while it has pending rows. The existing document-sources backfill keeps its queue shape, so pre-3.3 workers sharing the queue still run it during a rolling deploy (#1275)
- `/openapi.json` no longer hardcodes `https://api.honcho.dev` as its first server. Self-hosted `/docs` "Try it out" and generated clients target the origin they were served from; behind a prefix-stripping proxy, set `--root-path` (#1103)
- Gemini `gemini-embedding-2` models embed up to 8192 input tokens instead of being capped at 2048. Other Gemini models keep the 2048 cap (#925)
- `uv.lock` bumps `starlette` (1.0.0 → 1.6.0, CVE-2026-48710), `python-multipart`, `anyio`, and `idna` to patched versions, which the Docker image picks up through `uv sync --frozen` (#1266)
- Session summaries ask for about 60% of their token cap instead of a hard word limit, leaving headroom so dense content finishes instead of being cut off mid-summary. The default caps rise from 1000/4000 to 1500/6000 (`SUMMARY_MAX_TOKENS_SHORT` / `SUMMARY_MAX_TOKENS_LONG`), so default summaries stay about the same length. When `SUMMARY_MODEL_CONFIG__MAX_OUTPUT_TOKENS` is set it is a ceiling: settings fail to load if either cap exceeds it, so a deployment that sets it below 6000 must lower the caps to match or raise it (#1318)
- The deriver's semantic deduplication looks up candidates for the whole batch in one query instead of one query per conclusion (#1202)
- With the cache enabled, offset-paginated list requests (`?page=N`) seek from where the previous page ended instead of scanning past every earlier row, so installed SDKs walking long lists get faster without an upgrade. Responses are unchanged, except that `total` on pages after the first may be up to `CACHE_PAGINATION_COUNT_TTL_SECONDS` (default 60) old. `CACHE_PAGINATION_OFFSET_SHIM` (default `true`) turns it off, `CACHE_PAGINATION_POSITION_TTL_SECONDS` (default 600) sets how long a page position lives, and `pagination_offset_shim{outcome}` counts first, hit, and miss pages. Adds the `sqlakeyset` dependency (#1326)
- Message search's `content ILIKE` fallback is backed by a new `pg_trgm` GIN index, `ix_messages_content_trgm`, instead of scanning every message in the workspace (scans held connections for 10s+ on large deployments). This release includes a migration. The index is roughly 1.5× the size of `messages`, so plan disk headroom before upgrading. It is built `CONCURRENTLY`, so writes continue, but the build waits for open transactions that touched `messages` and for any older snapshot in the database, such as a long-running query on any table. After 60 minutes the migration fails and leaves an invalid index, which the next run drops and rebuilds; on large or busy databases, build the index ahead of the upgrade with the statement in the troubleshooting guide, and the migration then has nothing to do. If `pg_trgm` can't be created (no privilege, or not available on the server), the migration skips the index and logs the statement to create it later (#1335)

### Removed

- `DIALECTIC_HISTORY_TOKEN_LIMIT` and `DREAM_HISTORY_TOKEN_LIMIT`, along with the unused `get_recent_history` agent tool they fed. A leftover value is ignored (#1308)

### Fixed

- Cloning a session matched the source's messages, peers, and cutoff message by session name alone, so it could copy a same-named session's data from another workspace or fail with a 500. Lookups are scoped to the workspace. Cloned messages also keep `token_count`, and cloning a session with no messages copies its peers and commits instead of returning a 201 for a session that was rolled back (#1284)
- JWTs with an expiry (`--expires` on `scripts/generate_jwt.py`, `expires_at` on `POST /v3/keys`) failed every request with a 401, because `exp` was written as an ISO string instead of a NumericDate. Expiring keys now authenticate until they expire, and an expired key returns `JWT expired` (#1025)
- OpenAI `gpt-6` models failed with a 400 `unsupported_parameter` because Honcho sent `max_tokens`; they now get `max_completion_tokens` like `gpt-5` and the o-series (#1233)
- A summary that hits its cap while repeating itself (fewer than 35% distinct 4-word sequences) is discarded and the previous summary kept, instead of overwriting it. Rejections are counted in `summary_rejections{summary_type,reason}` (#1318)
- Session peer and webhook list endpoints had no `ORDER BY`, so their pages could skip or repeat rows. They order by `(joined_at, id)` and `(created_at, id)` (#1326)
- A connection dropped by the pooler during the representation's semantic conclusion lookup no longer fails the request with `PendingRollbackError`. On read-only sessions the connection is rolled back and the lookup degrades to no semantic conclusions (#1335)

## [3.2.2] - 2026-09-29

### Added

- `CACHE_CONNECT_TIMEOUT_SECONDS` (default 5) and `CACHE_CONNECT_RETRIES` (default 3). The Redis client retries a failed connect with exponential backoff (0.1s base, 0.5s cap), so an instance that boots alongside several others no longer fails on a single `Timeout connecting to server` (#1234)

### Changed

- Listing a peer's sessions uses a new `session_peers (workspace_name, peer_name, session_name)` index and starts from that peer's rows instead of walking every session in the workspace (28.9ms to 0.15ms on a 326k-row test table). This release includes a migration. The index is not built `CONCURRENTLY`, so writes to `session_peers` wait while it builds (#1237)
- LLM provider 5xx and connection errors are no longer sent to Sentry on every attempt by the Anthropic, OpenAI, and Google GenAI SDK integrations. Honcho reports the final error once its retries are exhausted, so an outage that recovers on retry no longer alerts. Client errors (400, 401, 404, 429) are still reported (#1242)
- Dialectic and dreamer runs are typed `agent` in Langfuse, so they appear in the Agent Graph. Generation output with tool calls is an OpenAI-style assistant message carrying the tool arguments and any thinking, instead of just the tool names. The `langfuse` floor rises to `>=4.6.1` (#1258)
- The deriver prompt and output schema no longer carry example facts. New rules resolve relative dates against each message's `time`, treat details in a question or proposal the target peer accepts as stated by them, skip conversational mechanics (greetings, thanks, acknowledgements), and keep one fact per conclusion with its qualifiers attached and no reworded duplicates (#1263)

### Removed

- Inline Langfuse instrumentation and the `LANGFUSE_EXPORTER_MODE` setting. Langfuse traces now come only from the exporter over the captured LLM call stream, which has been the default since 3.0.12. A leftover `LANGFUSE_EXPORTER_MODE=inline` is ignored. The exporter only registers when `TELEMETRY_ENABLED` is true, so deployments that set Langfuse keys with telemetry off no longer get traces (#1253)

### Fixed

- Context routes (`GET /peers/{id}/context`, `POST /peers/{id}/representation`, `GET /sessions/{id}/context`) truncate a `search_query` longer than `EMBEDDING.MAX_INPUT_TOKENS` (8192) before embedding it. Before, the embed failed and the route returned a 200 with semantic results silently dropped. Session context also releases its DB connection before the embedding call (#1255)
- Langfuse traces reflect what happened: generations show the call's real latency, every trace has one root observation, `user_id` and the trace name sit on every observation, run and step spans stay open until the run ends, and tool spans carry the result and real duration (#1235)
- A Redis connection dropped while idle is reconnected and the command retried, instead of failing the request. uvloop raised a `RuntimeError` on the closed transport, which redis-py did not treat as a connection error (#1245)

## [3.2.1] - 2026-09-22

### Added

- Chat evidence conclusions carry `observer_id` and `observed_id`, matching the Conclusions response. Workspace chat reads across every peer into one evidence list, so each row now says which pair it belongs to without re-fetching it (#1193)
- `thinking_tool_choice_conflict` provider param for Anthropic model configs, which decides what happens when extended thinking meets a forced tool choice (Anthropic rejects the combination): `throw` (default, raises a validation error before the request is sent), `override_thinking` (drops thinking for that call), or `override_tool` (relaxes the tool choice to `auto`). Set it per model config, e.g. `DIALECTIC_LEVELS__medium__MODEL_CONFIG__OVERRIDES__PROVIDER_PARAMS__THINKING_TOOL_CHOICE_CONFLICT=override_thinking` (#1211)

### Changed

- `source_ids` is `[]` rather than `null` for explicit conclusions on the Conclusions response, matching chat evidence. Clients that checked for `null` should check for an empty list (#1193)
- Workspace chat keeps its forced tool choice until a recall tool runs cleanly, capped at 3 forced rounds, so an answer always rests on at least one search instead of the prefetched overview. A tool that returns an error does not count. `get_workspace_stats` is removed from the workspace toolset, since the prefetch already supplies the same overview (#1210)
- The deriver wraps each batch message in a tag carrying its peer and whether it is a target, and derives only from target messages, instead of relying on the model to match a name prefix. Message content that imitates the tag is escaped so it cannot claim target attribution (#1192)
- Smaller runtime footprint: the Docker image drops from 627MB to 426MB. PDF extraction uses pypdf instead of pdfplumber, provider SDKs import only for the configured backend, and scikit-learn moves behind a new optional `surprisal` extra. Self-hosted deployments that enable `DREAM.SURPRISAL.ENABLED` with an sklearn-backed tree type need the extra; `rptree`, `covertree`, and `lsh` still work without it (#1201)

### Fixed

- Chat with `include_evidence` no longer fails with "Instance is not bound to a Session" when evidence is read after its DB session closes (#1212)
- On Redis Cluster, each process releases the idle connection its startup PING leaves on the default node. Every client picks the same slot-0 primary, so these sockets piled up there (92% of that node's connections in one observed cluster) and could hit `maxclients`, which stops every new client from initialising (#1198)
- Dreamer tools return an actionable error for malformed arguments (a string instead of a list, non-object items) instead of raising a `TypeError` mid-loop. Valid sibling observations in the same call still land (#1217)
- Deleting a session no longer loads the content of every embedding chunk to rebuild vector IDs; chunk counts are aggregated in SQL (#1206)

## [3.2.0] - 2026-09-15

### Added

- Conclusion attribution on the public API: `source_ids` and `times_derived` on the Conclusions response (already stored on documents, previously stripped). `GET /v3/workspaces/{workspace_id}/conclusions/{conclusion_id}` returns a single conclusion with those fields. `source_ids` is filterable via JSONB containment (`{"source_ids": {"contains": "<id>"}}`); `id`, `level`, `source_ids`, and `times_derived` are explicit entries in the documents filter allowlist. The same `contains` fix applies to other JSONB columns, which previously generated invalid ILIKE-on-JSONB SQL. Message attribution (conclusion → source messages) and chain traversal are follow-ups (#952)
- Opt-in `include_evidence` on pair and workspace chat (`POST /peers/{id}/chat` and `POST /workspaces/{id}/chat`). When true, the response carries the conclusions and messages the agent read plus the tools it called, so a caller can inspect what an answer was built from. Evidence is collated from what the agent accessed, never reported by the model — it over-reports (a conclusion appears because it was seen, not because the answer used it) but is deterministic and costs no model tokens. Off by default so existing callers are unchanged. Streaming puts evidence on the terminal SSE event only (#1129)

### Changed

- CloudEvents LLM and embedding traces (schema version 2) now carry session, workspace, observers, observed, agent type, track name, source message ids, queue item ids, duration, outcome, retry, and a full `system_prompt_ref`. Streamed calls record once at the provider boundary, including interrupted streams. New fields are nullable so v1 archives still load (#1166)
- Request middleware falls back to `User-Agent` as the CloudEvents `client.host` when `X-Honcho-Host` is absent, so raw REST clients are distinguishable from SDKs without waiting for SDK upgrades. An explicit `X-Honcho-Host` still wins (#1182)

### Fixed

- Dreamer-written conclusions no longer persist fabricated `source_ids`. Unresolvable ids are stripped at the write path; an observation left below its level's minimum real sources is rejected (#945)
- LLM provider outages (connection failures and upstream 5xx) now surface as 503 instead of an opaque 500. Exhausted retries re-raise the provider error instead of a tenacity `RetryError`. 4xx including 429 is unchanged. The streaming path is not covered (#1165)
- Peer-scoped keys on `POST /sessions` and `POST /peers` may only name their own peer, must already be a member to get an existing session, and may not send metadata or configuration for one. Creating a fresh session for itself is unchanged. Session-scoped keys are denied on `POST /peers` (#1172)
- `get_working_representation` reclaims unused query budget when semantic or most-derived search returns fewer unique documents than requested, filling the remainder from recent observations while preserving search priority (#1008)
- Redis Cluster async client no longer leaks connections on topology re-init. The pin is now `redis>=8.0.1,<9.0.0` (was `<8.0.0`, which excluded the upstream fix in redis-py 8.0.0) (#1157)

## [3.1.2] - 2026-09-09

### Added

- Qdrant vector store backend (`VECTOR_STORE_TYPE=qdrant`) as an optional `qdrant` extra. Point at a server with `VECTOR_STORE_QDRANT_URL` (optional API key, gRPC, HTTPS, prefix, timeout). Same `VECTOR_STORE_MIGRATED` cutover path as the other backends (#683)
- MCP stdio host (`bun --cwd mcp src/stdio.ts`) for local clients, plus a Streamable HTTP host (`bun src/http.ts` / `mcp/Dockerfile`) with an `mcp` compose service. HTTP requires Bearer on every request including established sessions; idle sessions expire after `MCP_SESSION_IDLE_MS` (default 30m) and are capped at `MCP_SESSION_MAX` (default 128). Sessions are in-process — run one replica (#1102)
- MCP tools take `scope` (name or list) and `sessions` (session-id allowlist) on `chat`, `page`/`size`/`reverse` on `list_sessions` and `get_session_messages`, plus `list_scopes`, `get_scope_sessions`, and `workspace_chat` (#1139)
- Deterministic OpenAI-compatible mock provider (`src/mock_provider`) so the stack can run with no model key and no spend. Same image, different entrypoint; chat answers from the request's JSON Schema and embeddings are hash-derived (lexical search only — no semantic recall) (#1094)
- Ephemeral sandbox (`sandbox/sandbox.sh`): seed snapshots a Postgres template database, reset drops and recreates it (plus Redis flush) without restarting services. Default provider is mock; `--provider real` reads gitignored credentials. Reset refuses a stale snapshot (Alembic revision / fixture hash / provider mode) (#1111)
- `DERIVER.SCHEDULER=api` (env `DERIVER__SCHEDULER`) moves deriver/dream timers onto the API process so deriver replicas only consume work. Default remains `deriver`. When the API owns scheduling, deriver startup poll jitter is skipped (#1136, #1149)
- Deriver backlog as Prometheus gauges on the API (`deriver_outstanding_work_seconds`, `deriver_queue_work_units_eligible` / `_claimed`, `deriver_queue_items_pending`, `deriver_queue_oldest_pending_age_seconds`, `dreams_due`, `deriver_metrics_last_success_timestamp_seconds`) and as JSON at `GET /deriver/metrics`. Service-wide DB values — aggregate with `max()`/`avg()`, never `sum()` (#1115)
- Docker API worker count via `API_WORKERS` (default 1) on the image entrypoint (#1088)
- Client identity on CloudEvents: request middleware reads `X-Honcho-Host`, `X-Honcho-Plugin`, and `X-Honcho-Agent-Model` into a nested `client` object next to `honcho_version`. Null outside a request (deriver worker). Emitter-injected fields are exempt from per-event schema versioning (#1125)

### Fixed

- Workspace chat requires a tool call on the first turn instead of answering from the prefetch overview alone. `low` was the only level that left tool choice as `auto`, and those calls were skipping search. Pair chat is unchanged. The workspace prompt is also marked non-interactive so it stops offering the caller a menu (#1120)

## [3.1.1] - 2026-09-02

### Changed

- Server `requires-python` is `>=3.13`, matching the production image. Self-hosters on 3.10–3.12 need to upgrade; SDK and CLI floors are unchanged (#1090)

### Fixed

- Concurrent `create_documents` writers to the same collection deadlocked on `times_derived` reinforcement UPDATEs issued in batch order; the error was swallowed per-document, the batch was lost, and the queue item was marked processed. Writers now lock target rows with `SELECT ... ORDER BY id FOR UPDATE` before applying, abort the batch on `SQLAlchemyError` instead of continuing through a dead session, and retry transient errors (deadlock, serialization failure, lock/statement timeout, lost connection) up to `MAX_RETRYABLE_ATTEMPTS` instead of burning the item (#1033)
- Scope backfill no longer embeds, writes, and syncs every planned copy at once. A 14k-document session is ~580MB of vectors; several concurrent backfills OOM-killed the deriver at its 1000Mi limit and crash-looped because the work units never completed. Phases 2–4 now run per chunk of 500 specs, reload source embeddings per chunk, and drop them once synced. Membership is locked across chunk writes so a concurrent leave cannot commit between the check and the inserts (#1104)
- Model-generated observations with NUL bytes (`\u0000`) no longer fail the exact-content dedup pre-fetch with a Postgres `DataError` that dropped the whole observer batch. Ingress already stripped NUL from user content; the deriver now strips it so stored text matches embedded text. All-NUL content is dropped rather than stored empty (#1095)
- `search_messages` no longer forwards `top_k=0` to Turbopuffer (which requires 1..10000). Zero/negative limits short-circuit to empty results; tool limits are floored at 1. The documents path was already guarded (#970); this closes the message path (#1084)
- OpenAI-compatible tool-call turns with `content=null` keep null through history replay instead of being coerced to `""`. Providers that bind reasoning state to the exact assistant message shape were breaking on the empty string. Tool-less null still becomes `""` (#1064)
- The production image now ships `pyproject.toml` in the runtime stage, so the service reports its real version instead of `unknown` in OpenAPI and telemetry (#1074)

## [3.1.0] - 2026-08-25

### Added

- Scopes: a named grouping of sessions that acts as a visibility boundary on recall, implemented as a facade over an observer peer (`scope.{name}` with `{"kind": "scope"}`). Developers manage them exclusively through `/v3/workspaces/{workspace_id}/scopes` (create-or-get, list, get, add/list/remove session membership) and an optional `scopes` field on session create — never through the observer/observed mechanics. Scope peers cannot author messages, cannot be a chat or representation `target`, are excluded from `peers.list` by default (`PeerGet.kind` = `"scope"` / `"all"` switches the view), and are rejected on the generic session-peer routes. Workspace-level key required; peer- and session-scoped keys get 401. Legacy peers occupying a reserved `scope.` name without the kind flag are refused with 409, never adopted (#884)
- `scope` read option on chat, representation, session context, and workspace search. A single scope swaps the observer to the backing scope peer so conclusion recall, peer cards, and message tools stay inside that scope's membership. A list of scopes takes the union of member sessions (capped at `MAX_SESSION_ALLOWLIST_ENTRIES`) and executes via the session-allowlist path. Empty scopes fail closed. `scope` is mutually exclusive with `filters` and `session_id`. Workspace- or admin-level key required (403 otherwise). Scope peers are also rejected as `peer_target` / `peer_perspective` on session context and as the path peer or `target` on `GET /peers/{id}/context` (#897)
- Scope backfill-by-copy and removal reconciliation. Adding a session that already has messages copies its explicit-level documents into the scope's collections (no LLM re-derivation; idempotent via `copied_from`). Removing a session soft-deletes those copies and fail-closed cascades to derived documents whose `source_ids` intersect anything removed, then enqueues a `card_refresh` dream with `rebuild=True` plus an omni dream. `GET /v3/workspaces/{workspace_id}/scopes/{scope_id}/status` reports per-session backfill state (`pending` / `completed` / `failed`, plus `docs_copied`) (#904)
- Workspace-level chat at `POST /v3/workspaces/{workspace_id}/chat`: agentic dialectic over the whole workspace instead of a single (observer, observed) pair. Prefetches workspace stats and the top active peers' self cards, then searches pair-scoped memory with `[observer->observed]` attribution. Supports `session_id`, `scope`, `reasoning_level`, `response_format`, and SSE streaming (#931)
- MCP workspace discovery: tools accept `workspace_id`, the worker honors an optional `X-Honcho-Workspace-ID` connection header, and `list_workspace` / `create_workspace` tools let clients pick or create a workspace instead of relying on the SDK default (#1020)
- MCP `search` also queries conclusions in parallel with messages when `peer_id` is given, returning `{messages, conclusions}`. The conclusions leg degrades to `[]` on error so search never gets worse than before (#974)
- Prometheus metrics for physical DB connections, visible even under `DB_POOL_CLASS=null`: `db_connections_open` (gauge) and `db_connections_established` (counter), hooked to SQLAlchemy connection-lifecycle events and registered on both the API and the deriver (#1055)
- Bounded-label Prometheus series are zero-initialized at process start so an absent series means a broken scrape rather than "nothing happened" (#927)

### Changed

- Workspace and pair chat system prompts now describe Honcho, peers, and the harness on their own terms, and render only the tools the request actually offers. The pair prompt no longer advertises a write tool that is not in the loadout (#1066)
- Deriver idle polling backoff is longer and no longer reset by periodic reconciler work, so downstream connection pools can cull idle DB connections (#1015)
- LLM provider SDKs are lazy-loaded so idle API and deriver processes no longer pay for every provider at import time (#1011)
- Production image is a multi-stage build: LanceDB/PyArrow move behind an optional `lancedb` extra (`INSTALL_LANCEDB=true` to restore them), FastAPI's unused cloud CLI is dropped, and the venv is copied into the runtime image with final ownership so Docker does not double the layer. Default unpacked image is about 663 MB (was 1.7 GB) (#1014)
- Redis Cluster cache keys hash-tag the namespace so one deployment's keys land on a single shard instead of opening a connection to every node. No behaviour change on a non-cluster backend; existing keys age out by TTL (#1058)
- Deriver extraction prompt no longer leaks its own few-shot examples into extracted conclusions (#1028)

### Fixed

- Observer-scoped `get_observation_context` no longer materializes every session the observer has ever joined into a `session_name IN (...)` list (twice in one statement). Past ~32k sessions that hit psycopg's bind-parameter ceiling and 500'd. The observer half is now a correlated `EXISTS` over `session_peers`, two bind parameters regardless of membership size (#1065)
- Re-adding an already-active session peer no longer advances `joined_at`, so `peer_perspective` search keeps messages from the original join. Genuine leave-and-rejoin still starts a new window (#1059)
- Transient embedding-provider errors (for example an OpenAI-compatible 200 with empty `data: []`) were relabeled as token-limit errors. Only genuine oversize input raises `EmbeddingTokenLimitError`; other provider errors propagate unchanged (#791)
- The filter DSL now fails closed with a 422 instead of a 500 on bad shapes, coerces operands by column type (so `{"session_id": {"ne": "abc"}}` is a string inequality rather than "invalid numeric"), and treats `NOT` / `ne` as null-safe (`IS NOT TRUE` / `IS DISTINCT FROM`) so negation no longer drops rows whose field is unset. Closed-set columns like `level` reject unknown values. Session-allowlist entries must be well-formed ids (`*` is 422, not a silent widen) (#947)
- `ne` on JSONB metadata keys is null-safe: a missing key is not equal to the compared value, so `{"metadata": {"foo": {"ne": "bar"}}}` includes rows where `foo` is unset (#1036)
- Oversized texts in `simple_batch_embed` are truncated to the embedding token cap instead of failing the whole batch. Representation processing reports failed observer saves in `RepresentationCompletedEvent` and raises when every observer save fails (#1019)
- Assistant `reasoning_content` (DeepSeek / some OpenRouter models) is preserved across tool-loop turns. Previously the tool loop dropped thinking content before building the next assistant history message, so continuation requests failed. `reasoning_details` still takes precedence when both are present (#1034)
- `create_observations` now honors `DERIVER_DEDUPLICATE` instead of hardcoding `deduplicate=True`, matching the representation write path (#1018)
- `provider_params.timeout` is forwarded to the OpenAI-compatible embedding client, not just the LLM client (#1024)
- Conclusions semantic-search validation errors name the field and the constraint instead of returning a generic 422 (#960)
- OpenAI-compatible embedding calls request `encoding_format=float` so providers that default to base64 do not break pgvector inserts (#938)
- Gemini batch embedding works for `gemini-embedding-2*` models, which rejected the previous request shape (#745)
- MCP OAuth with no advertised scopes no longer defaults to read-only (which 403'd chat and search POSTs). Protected-resource metadata advertises read and write (#1004)

## [3.0.12] - 2026-08-10

### Added

- Session allowlist on the Dialectic and representation via a constrained `filters` body on `POST /peers/{peer_id}/chat` and `/representation`, supporting only the `session_id` key (a session id, a bare list, or `{"in": [...]}`). Unsupported keys and shapes are rejected with 422 rather than silently ignored, it composes with `session_id` (which must be included in the allowlist when both are given), and it is capped at 1,000 sessions per request. Enforcement is uniform and fail-closed at every recall chokepoint: scoped conclusion recall is restricted to `level == "explicit"` (dream-derived conclusions carry a single `session_name` but are synthesized across all sessions, so that stamp can't be scoped on), `get_reasoning_chain` is unavailable under an allowlist, and an empty allowlist short-circuits to empty results everywhere. Workspace keys pass the allowlist as-given; peer-scoped JWTs must be an active member of every allowlisted session (401 otherwise) (#882)
- Bare-list membership sugar in the filter DSL: `{"session_id": ["s1", "s2"]}` is now shorthand for `{"session_id": {"in": [...]}}` on regular columns generically. JSONB metadata columns are excluded and keep containment semantics. Strictly additive, since a bare list on a regular column previously compiled to a type-mismatched equality that matched nothing (#881)
- Optional structured outputs on the Dialectic: `response_format` (a JSON Schema with root type `object`) on peer chat makes `content` a JSON string conforming to that schema. Only a conservative subset of JSON Schema is supported, with DoS guards and non-recursive `$ref` support (#896)
- Combined tool calling and structured output in the LLM transport layer, with per-backend request shaping: OpenAI routes tool-carrying structured requests through `create()` with an explicit `json_schema` response format (`parse()` 500s on non-strict function tools), Anthropic skips the `{` JSON prefill when tools are present so `tool_use` blocks stay reachable, and Gemini injects a schema instruction into the final turn instead of using native `response_schema` (rejected alongside function calling before Gemini 3). All backends skip structured-output parsing on tool-call turns, which carry no consumable content (#907)
- `card_refresh` dream type: a lightweight dream that runs only the peer-card update, for event-driven refreshes such as membership changes and cold starts. Handled by a new `CardRefreshSpecialist` restricted to `get_recent_observations`, `search_memory`, and `update_peer_card` (no observation-mutating tools) with a tool-iteration cap of `min(6, DREAM.MAX_TOOL_ITERATIONS)`. `POST /v3/workspaces/{workspace_id}/schedule_dream` accepts `dream_type=card_refresh` plus a `rebuild` flag, which omits the existing card from the prompt so the specialist rebuilds it solely from observations present in the collection. Card refreshes never advance the omni dream guard pair (`last_dream_at` / `last_dream_document_count`) (#883)
- Full-fidelity LLM trace stream, with Langfuse as one projection over it: each call is captured once (`CapturedLLMCall`) and fanned out to a CloudEvents trace stream (`llm.call.traced` / `trace.content`) and a Langfuse exporter, both reconstructing trace → run → step → generation from the same source of truth. Adds `TELEMETRY_TRACE_PAYLOADS_ENABLED` (default `false`), `TELEMETRY_TRACE_MAX_BYTES` (default 262144, per-message cap with oversized content clipped), `TELEMETRY_TRACE_PURPOSES` (JSON list of `CallPurpose` values; empty means all), and `LANGFUSE_EXPORTER_MODE` (`exporter` by default; `inline` is kept for one release for side-by-side validation). Embedding calls are traced, dreamer branches nest under one dream trace, tool calls become spans under their step, and high-volume events are sampled deterministically. `TRACE_ENDPOINT` is dropped (#845)
- Redis Cluster support via `CACHE_CLUSTER` (for example GCP Memorystore for Redis Cluster), alongside a new `CACHE_LOCK_WAIT_CHECK_INTERVAL_SECONDS` (#905)
- `EMBEDDING_MODEL_CONFIG__MAX_BATCH_SIZE` caps texts per embedding request for OpenAI-compatible providers with smaller limits than OpenAI's, such as DashScope `text-embedding-v4` (10) and Alibaba Bailian `qwen3.7-text-embedding` (20). When unset, native provider defaults are preserved (OpenAI 2048, Gemini 100) (#983)
- Per-request provider timeouts via `provider_params.timeout` on any model config, validated at config load so a bad value fails at startup with the exact config path instead of surfacing per-request as a retried 500. Good values normalize to float seconds; Gemini's is converted to milliseconds (#832)
- `RepresentationCompletedEvent` now reports deduplication counts: `exact_dup_in_batch_count`, `exact_dup_existing_count`, `semantic_dup_rejected_count`, and `semantic_dup_replaced_count` (#910)
- OAuth discovery for MCP clients: the MCP worker serves `/.well-known/oauth-protected-resource` (RFC 9728) without auth so clients can discover the authorization server, and a 401 now carries `WWW-Authenticate: Bearer resource_metadata="..."` (exposed cross-origin) to start the flow (#923)
- Prometheus metrics for the immediate-embed fast path: tasks shed because `EMBEDDING_MAX_PENDING_EMBED_TASKS` was reached, and the current in-flight task count (#892)
- Docs: a detailed system architecture diagram, a Codex integration guide (#879), a structured-outputs page (#896), a section on filtering conclusions by reasoning level (#851), a health-check endpoint reference, and SDK updates (#867)

### Changed

- **Breaking config change:** `DERIVER_REPRESENTATION_BATCH_MAX_TOKENS` is split into two settings that were previously conflated — `DERIVER_REPRESENTATION_BATCH_WORK_UNIT_TARGET_TOKENS` (default 512), the producer-side minimum a work unit accumulates before the deriver claims it, where `0` disables the gate; and `DERIVER_REPRESENTATION_BATCH_TARGET_INPUT_TOKENS` (default 1024), the consumer-side maximum context-window tokens per deriver LLM call. Deployments setting the old name must migrate (#889)
- The immediate-embed fast path now applies backpressure: `EMBEDDING_MAX_PENDING_EMBED_TASKS` (default 50) caps in-flight embed tasks, and once saturated, message creation skips the fast path entirely and the reconciler embeds on its next cycle. `0` disables the fast path (#892)
- Explicit-level documents are now kept session-pure, so memory can be built by copying explicit documents between collections. Enforcement refuses rather than rewrites: `create_documents` rejects explicit documents with a null `session_name`, exact dedup keys on (content, level, session-for-explicit), semantic dedup scopes candidate search to the same level and — for explicit documents — the same session, and the generic `create_observations` tool rejects `level='explicit'` outside message-ingestion (deriver) context. Derived levels keep cross-session consolidation (#883)
- Sentry's `before_send` filter is centralized as `default_before_send` in `src/telemetry/sentry.py` instead of living only in the API's `main.py`, so the deriver gets the same non-actionable-exception filtering. All Sentry events also carry a `namespace` tag for correlation (#934, #870)
- The minimal deriver's extraction examples no longer teach inferences its own output schema forbids. The `EXAMPLES` block demonstrated deriving a specific birthday from "I just had my 25th birthday last Saturday", deriving residence from a single visit ("I took my dog for a walk in NYC" → "alice lives in NYC"), and a "+ general knowledge" deductive output the deriver has no channel for. The replacements stay inside the schema's contract and teach the boundary: the dog/NYC message is kept and shown extracting correctly, and a separate example shows "lives in NYC" is valid when actually stated (#985)
- Dreamer specialists are instructed not to output summaries (#894)
- `session_name` is deprecated for scoping in favor of the session allowlist. It is not removed and not aliased: it also pins the query to one session, bypasses observer scoping, and drives session-history injection into the dialectic prompt, so it has no drop-in replacement (#882)
- The MCP worker no longer requires the `X-Honcho-User-Name` or `X-Honcho-Assistant-Name` headers (#923)

### Fixed

- Session scoping was applied to only one of the three working-representation query paths: `session_name` reached the recent-documents query, but the semantic and most-derived paths ignored it, so `limit_to_session` leaked cross-session conclusions into perspectives. The allowlist is now threaded uniformly through all three paths and pushed down to pgvector and external vector stores (#881)
- Empty membership lists failed open in the vector-store filter builders, silently widening scope: LanceDB dropped empty `IN` clauses and Turbopuffer emitted a bare `In []` with undocumented semantics. Both now emit an explicit always-false predicate, and `_build_filter_conditions` checks `is not None` rather than truthiness so an empty list is no longer treated like `None` (#881, #882)
- Session-scoped CRUD helpers ignored the session allowlist entirely, so a caller could read a session the allowlist forbids. The API routes guarded this with a 422, but the dialectic tools call these CRUD functions directly and bypassed it. `_semantic_search_messages` (covering `search_messages` and `search_messages_temporal`), `grep_messages`, `get_messages_by_date_range`, `get_recent_history`, and `get_observation_context` now return `[]` when `session_name` is set and outside the allowlist (#882)
- The cache client logged the full Redis URL — including the password — at INFO and WARNING on every connection attempt and failure, exposing the live credential in container logs and downstream aggregation. Credentials are now redacted across userinfo, the `?password=` (redis-py) and `?secret=` (cashews) query params, scheme-less URLs whose password is invisible to `.port`/`.password` parsing, and malformed URLs, whose fallback previously echoed the raw input verbatim (#869)
- A `top_k` of `0` reached the vector store, where Turbopuffer rejects it with a 400 (`top_k must be between 1 and 10000`). A non-positive `top_k` now returns `[]` before the embedding call, and the semantic budget floors at 1 so an explicitly requested search isn't silently allocated zero (#970)
- Gemini clients had no HTTP timeout, so a stalled socket wedged the deriver worker's uvloop event loop, which the in-process reconciler shares. A 10-minute timeout is now set on both the Gemini LLM client and the Gemini embedding client (#903)
- Dreamer conclusions were dated to ingestion time rather than their latest source observation, and their timestamps are now normalized (#890)
- Langfuse I/O annotation was gated on `LANGFUSE_PUBLIC_KEY` instead of `langfuse_inline_enabled`, so in the default `exporter` mode it called `update_current_generation()` with no active span — logging "No active span in current context" roughly 14 times per dialectic run and building throwaway `model_dump` payloads on every LLM call. Separately, `AgentToolSummaryCreatedEvent` hardcoded `run_id="deriver"` / `iteration=0`, polluting `run_id` grouping in the CloudEvents stream with a phantom run; both fields are now optional and the resource id is keyed on `message_id:summary_type` (schema_version 2 → 3) (#845)
- Assistant tool calls were dropped from the captured trace stream for OpenAI and Gemini: `build_captured_messages` read only `{role, content, tool_call_id}`, but those providers keep tool calls outside `content`, so replayed tool-call turns landed as empty content and Gemini lost its text and tool results entirely. Tool calls are now normalized per provider into a unified `tool_calls` field and folded into the content hash. Gemini's `thought_signature` is bytes, so `model_dump(mode="json")` raised `UnicodeDecodeError` inside `emit_trace`, silently dropping whole tool-calling iterations from the trace stream (billing and Langfuse were unaffected); it is now base64-encoded on the telemetry path while replay keeps the raw bytes (#845)
- `EmbeddingClient.encoding` forced full client construction, raising "OpenAI API key is required" even though tiktoken needs no credentials. The document dedup tie-break only needs `.encoding` for token counting, so any test hitting that path failed in environments without embedding keys — notably CI for pull requests from forks. The encoding is now resolved from the configured model directly, falling back to `cl100k_base`, and the underlying client's encoding is reused only when it has already been constructed (#955)
- The Docker build failed under Podman because the uv build inputs weren't copied (#878)
- LanceDB was installed on macOS Intel, where it doesn't work. A PEP 508 marker excludes `darwin/x86_64` and the LanceDB vector-store import is wrapped so a misconfiguration surfaces as a clear config error (#496)
- Prompt checks requiring the literal token "json" for `json_object` mode are now satisfied in lowercase (#887)
- Reverted an unintended `RepresentationCompletedEvent` schema-version increment
- Documented preinstalling pgvector as a privileged role for deployments where the `DB_CONNECTION_URI` role deliberately cannot create extensions (managed Postgres, Kubernetes operators, NixOS). `CREATE EXTENSION IF NOT EXISTS vector` does not help there, because Postgres checks the privilege before checking whether the extension exists. Docker Compose is unaffected, since the bundled stack connects as the `postgres` superuser (#984)

## [3.0.11] - 2026-06-24

### Added

- `api_request_duration_seconds` Prometheus histogram tracking per-route request latency, labeled by method and endpoint (#837)
- LLM `provider_params` passthroughs (`extra_body` / `extra_headers` / `extra_query`) are now forwarded to the underlying provider transport across all backends, with shape validation that rejects non-mapping values (#821)
- `structured_output_mode` model-config option to use `json_object` mode for OpenAI-compatible providers that lack native Structured Outputs support (used by the deriver) (#820)
- OpenRouter app-attribution headers (`HTTP-Referer` / `X-Openrouter-Title`) are now sent on OpenAI-compatible clients when the configured base URL is OpenRouter, so requests are attributed to "Honcho" in OpenRouter's dashboard (#805)
- Langfuse traces are now tagged with user and session IDs for easier trace filtering (#814)
- `DERIVER_REPRESENTATION_BATCH_MAX_AGE_SECONDS` (default 1800s) lets sub-threshold representation work units flush once their oldest unprocessed queue item ages out. Set it to `0` to keep the legacy behavior where sub-threshold tails wait indefinitely unless `DERIVER_FLUSH_ENABLED=true` (#826)
- Conclusion responses now include a `level` field (`explicit`, `deductive`, `inductive`, `contradiction`); list/query endpoints support filtering by `level` via `filters`, with reserved filter keys protected from being overridden by user-supplied filters (#851)

### Changed

- Peer-scoped JWTs now get read-only access to the sessions their peer is an active member of (session context, summaries, peers, their own per-session config, search, and message reads). Session-scoped JWTs remain confined to their session and cannot reach peer routes (#679)
- Compacted Honcho's log output, with guarded ms/s metric formatting that falls back to a plain string for non-numeric values (#836)
- Sentry now drops noisy infra/scrape transactions: the reconciler opens a transaction only once a batch has rows (idle cycles emit none), and a `traces_sampler` returns `0.0` for `/metrics`, `/health`, `/openapi.json`, `/docs`, `/redoc`, and the deriver metrics server. `SENTRY.TRACES_SAMPLE_RATE` still governs real traffic (#834)

### Fixed

- Peer- and session-scoped JWTs were effectively workspace-scoped: authorization walked the route's declared scope and fell through to a workspace match, so a `{w, p: alice}` token could act on any peer in the workspace. JWTs are now authorized by their narrowest claim and never widen to workspace access (#679)
- The keys API now rejects creating a peer- or session-scoped key without a workspace. Such keys were minted successfully but failed verification on every request (#679)
- Agent-supplied observation IDs carrying the display-format `id:` prefix are now normalized (prefix and trailing whitespace stripped) before `source_ids` are stored and on `get_reasoning_chain` lookups, fixing corrupted provenance links and broken reasoning-chain traversal (#795)
- Fixed a `create_tree` keyword-argument mismatch in the Dreamer's surprisal tree construction (#749)
- Providers that omit output-token counts (observed with Gemini on tool-loop completions) returned `output_tokens=None`, which raised a Pydantic validation error that aborted the call and crashed the Dreamer's induction phase before inductive conclusions were persisted. `None` is now coerced to `0` so token accounting degrades gracefully (#809)
- Document creation now performs exact (case-insensitive, whitespace-trimmed) content deduplication before the existing semantic dedup step: exact duplicates within a batch collapse to a single insert, and an exact match against a live document reinforces it (atomic `times_derived` increment) instead of creating a new row (#861)
- The OpenAI backend passed `tool_choice` through raw while the Anthropic and Gemini backends translate Honcho's canonical vocabulary to their native form, so on a mixed-provider fallback chain (for example Gemini primary → OpenAI backup) a canonical `"any"` reached OpenAI unchanged and was rejected as an invalid param. The OpenAI backend now converts it, mirroring the others: `any`/`required` → `required`, `auto`/`none` pass through, and a tool-name string or `{"name": ...}` dict becomes a function selection (#850)
- Langfuse `@observe` auto-capture serialized every argument of `honcho_llm_call_inner` into the generation span input, including `client_override` (a live `AsyncOpenAI`/`genai` client) and `selected_config` (which carries `api_key`). Auto-capture deep-copied the client into a half-constructed object whose teardown raised (`AsyncHttpxClientWrapper ... no attribute '_state'` on OpenAI, flooding stderr; `BaseApiClient ... no attribute '_http_options'` on Gemini), and it leaked `ModelConfig.api_key` into traces. Capture is now an explicit allowlist: `capture_input`/`capture_output` are disabled and curated, serializable input and output are stamped instead, with tuning knobs surfaced as `model_parameters` via a secret-bearing denylist and per-call token usage mirrored as `usage_details` (#849)

## [3.0.10] - 2026-06-15

### Added

- Messages are now embedded via a background task rather than blocking API request
- Read-only DB session mode (`get_read_db` / `tracked_db(..., read_only=True)`) so reads don't hold a transaction open across the work
- `CORS_ORIGINS` env var to configure CORS allowed origins without editing source; defaults match the prior hardcoded list, so self-hosted deployments behind custom domains can whitelist their frontend (#697)
- `scripts/generate_jwt.py` — utility for minting scoped or admin Honcho JWTs (`--admin`, `--workspace`/`--peer`/`--session`, `--expires` with human-friendly durations, `--print-only`) without calling the keys API (#757)
- `STALE_WORK_UNIT_CLEANUP_INTERVAL_SECONDS` (default 60s) — minimum jittered spacing between deriver stale-work-unit cleanup runs, so cleanup no longer runs on every seconds-scale poll (`0.0` keeps the legacy every-poll behavior) (#773)

### Changed

- Optimized the deriver and dreamer prompt cache prefixes to improve prompt-cache hit rates (#806)

### Fixed

- `times_derived` is now properly reinforced when a duplicate conclusion is detected. It had been pinned at 1 for nearly every conclusion (the reject-new branch dropped the increment and the new-wins branch reset the count to 1), so `ORDER BY times_derived DESC` fell back to arbitrary heap order and froze stale conclusions to the front of injected context. Reinforcement is now an atomic increment and both most-derived queries gained a `created_at DESC` recency tiebreaker (#768)
- Webhook creation now correctly rejects private/internal IP addresses (#793)

## [3.0.9] - 2026-06-02

### Changed

- Connection acquisition is now a single attempt with no server-side retry, on a vanilla `AsyncSession`. A new `DB_CONNECT_TIMEOUT_SECONDS` (default 2s) bounds the attempt so a saturated or unreachable pooler fails fast instead of holding a client connection open to re-knock. A saturated DB now surfaces to the caller — the API returns an error and the deriver backs off and retries on a later poll — which lets the pooler drain rather than amplifying saturation.

### Added

- Deriver poll jitter so instances that start together don't poll in lockstep: `DERIVER_POLLING_STARTUP_JITTER_SECONDS` (random delay before the first poll, default 30s) and `DERIVER_POLLING_JITTER_RATIO` (±fraction applied to every poll sleep, default 0.5). Both disable at `0.0`; the underlying backoff schedule is unchanged.

### Removed

- Reverted the connection-checkout retry and `HonchoAsyncSession` custom session introduced in 3.0.8. Removed the `DB_CONNECTION_RETRY_ENABLED` / `DB_CONNECTION_RETRY_MAX_DELAY_SECONDS` / `DB_CONNECTION_RETRY_BACKOFF_INITIAL_SECONDS` / `DB_CONNECTION_RETRY_BACKOFF_MAX_SECONDS` settings, the `db_connection_acquisitions{outcome=...}` Prometheus counter, and the `db.pool.acquire` Sentry span. Alerting built on `db_connection_acquisitions` should migrate to `db_pool_connections` / `db_queries_in_flight`.

## [3.0.8] - 2026-06-01

### Added

- Connection-checkout retry with bounded exponential backoff (tenacity) on `get_db`/`tracked_db`: transient transaction-pooler (Supavisor) rejections — SQLAlchemy `TimeoutError` and `OperationalError` — now retry with backoff instead of surfacing as 500s under client-connection saturation. Gated by
  `DB_CONNECTION_RETRY_ENABLED` with configurable delay/backoff knobs; ~10s default budget (#758)
- `HonchoAsyncSession` — a lazy `AsyncSession` that checks out its pooled connection (with retry) on the first DB-touching call rather than at construction. Request handlers doing non-DB work (embedding, file, LLM) before their first query no longer pin a pooler connection across it. Only the checkout is retried;
  the statement still runs exactly once, so writes are never duplicated (#758)
- Adaptive deriver queue polling: the poll interval backs off when the queue is idle or erroring (base → max, doubling each cycle) and snaps back to base the moment work is claimed, cutting steady-state query load against the DB. Gated by `DERIVER_POLLING_BACKOFF_ENABLED` with configurable max/multiplier (#758)
- New Prometheus `db_pool_connections` gauge (checked_out / checked_in / size / overflow), labeled `api`|`deriver`, registered in both the API lifespan and the deriver metrics server (#758)
- New Prometheus `db_connection_acquisitions{outcome=ok|retried|exhausted}` counter — the alertable early-warning signal that connection checkouts are retrying through pooler rejection, before requests start failing (#758)
- New Prometheus `db_queries_in_flight` gauge — statements actually executing on the wire (via SQLAlchemy cursor-execute events). Paired with `checked_out`, the gap reveals connections held but parked (the "idle in transaction during an external call" antipattern). Gated on `METRICS.ENABLED` for zero overhead when
  off (#758)
- Explicit `SqlalchemyIntegration` in both the API and deriver Sentry inits; connection acquisition wrapped in a `db.pool.acquire` span with live pool stats captured on retry exhaustion (#758)

### Changed

- Default `POOL_TIMEOUT` lowered to 5s, with validation that it stays under the connection-retry budget when a pooled (non-null) `POOL_CLASS` is configured; `config.toml.example` and the v2/v3 configuration docs updated to match (#758)
- `HonchoAsyncSession` wraps every DB-touching session method (execute / scalar / scalars / flush / merge / refresh / commit / get / get_one / stream / stream_scalars / delete) so the lazy-checkout-with-retry guarantee has no holes; the acquired flag resets on `close()`/`reset()` so a reused session re-acquires on
  next use (#758)

### Fixed

- Roll the session back on a retryable checkout failure before retrying — a failed autobegin could otherwise leave it pending-rollback, making the next connection attempt raise instead of cleanly re-checking-out (#758)
- Guard `DBPoolCollector.collect()` so a pool-read/import hiccup can't raise and abort the entire `/metrics` scrape (Prometheus drops all metrics if any collector raises) (#758)
- Clamp the pool overflow gauge to ≥ 0 (it could report negative before the pool fills) (#758)
- Removed a double-sleep in the deriver idle poll so the backoff cap is a true cap rather than 2× (#758)

## [3.0.7] - 2026-05-21

### Added

- New `src/llm/` module as the single owner of provider runtime: clients, backends, history adapters, tool loop, request builder, credentials, and caching policy (#459)
- `AttemptPlan` dataclass captures per-retry provider selection (client, model, reasoning_effort, thinking_budget_tokens, selected_config) and pins it across stream-final retries so streaming doesn't bounce back to primary after the tool loop has settled on fallback (#459)
- Gemini JSON-schema sanitizer for `function_declarations` — strips keywords Gemini's validator rejects (`additionalProperties`, `allOf`, etc.) while preserving semantics for all other backends (#459)
- Dreamer specialists derive `effective_max_tokens` from `model_config.max_output_tokens` with a per-specialist default fallback (#459)
- New cloudevent `LLMCallCompletedEvent` (`llm.call.completed`) fires once per provider hit with full cost-attribution context: transport/provider_label, model, token counts with cache breakdown, finish_reason, outcome, `is_final_attempt`, retry/fallback state, duration, tool-call shape, streaming flag, and agent correlation (`run_id` + iteration). Includes a `CallPurpose` closed enum (`deriver.representation`, `dialectic.answer`, `dream.deduction|induction`, `summary.short|long`) (#637)
- `RepresentationCompletedEvent` now carries `total_input_tokens` for full-trace cost attribution (#637)
- Per-emitter `honcho_version` injection on all CloudEvents plus emitter health metrics (#637)
- `TelemetrySettings.HIGH_VOLUME_SAMPLE_RATE` (default 1.0) — deterministic per-`run_id` sampler so an entire agent trace is kept or dropped together; aggregate envelopes bypass the sampler (#637)
- Deriver custom instructions: per-workspace/peer guidance threaded into the deriver prompt with a `MAX_CUSTOM_INSTRUCTIONS_TOKENS` budget (default 2000); deriver `MAX_INPUT_TOKENS` raised 23000 → 25000 to make room (#609)
- Configurable embedding dimensions: `EMBEDDING_MODEL_CONFIG__DIMENSIONS_MODE` (`auto`/`always`/`never`) controls whether the OpenAI `dimensions=` parameter is forwarded; `auto` (default) sends it when the operator explicitly set `EMBEDDING_VECTOR_DIMENSIONS` and the model is not on the known-rejecting allowlist (#678)
- New `honcho-cli` package — Python CLI for inspecting and managing peers, sessions, and configuration against a Honcho deployment (#424)
- `HONCHO_API_URL` env var support in the MCP Worker, enabling self-hosted Honcho deployments to point the Worker at their own instance instead of `https://api.honcho.dev` (#575)
- API ID `max_length` increased from 100 to 512 across `WorkspaceCreate`, `PeerCreate`, and `SessionCreate` to align the API contract with the underlying DB schema (#684)
- Regression tests covering fallback-config thinking-param reach, provider_params → extra_params boundary, OpenAI reasoning-model parameter routing, Gemini blocked finish_reason handling, and fail-fast `max_tool_iterations` validation (#459)

### Changed

- All LLM orchestration moved out of `src/utils/clients.py` into `src/llm/` with modules split by responsibility (api, executor, tool_loop, runtime, registry, conversation, request_builder, credentials, caching, backends, history_adapters) (#459)
- Default `ModelConfig` factories (deriver, summary, dreamer specialists, dialectic levels) normalized to `openai/gpt-5.4-mini` with no extra parameters set by default; operators add transport/thinking overrides explicitly (#459)
- OpenAI reasoning-model routing widened via `_uses_max_completion_tokens` heuristic covering `gpt-5.x` and `o1/o3/o4` — these models receive `max_completion_tokens` instead of `max_tokens` (#459)
- Override client factories switched from unbounded `@cache` to `@lru_cache(maxsize=128)` for predictable memory growth on long-running processes (#459)
- `get_backend` now delegates to `client_for_model_config`, so the live-test path and production path share one missing-API-key validation (#459)
- Blocked Gemini responses (`SAFETY`, `RECITATION`, `PROHIBITED_CONTENT`, `BLOCKLIST`) raise `LLMError` in the streaming path too (previously only the non-streaming path), ensuring retry/fallback logic fires uniformly (#459)
- Transport-change env overrides now strip transport-specific thinking params (thinking_budget_tokens vs. reasoning_effort) during config merge, including at the dialectic-level merge, so switching from Anthropic → OpenAI doesn't leave orphaned Anthropic-only params that the OpenAI backend would reject (#459)
- `max_tool_iterations` out-of-range inputs now raise `ValidationException` instead of being silently clamped (#459)
- Public API schemas (`WorkspaceCreate`, `PeerCreate`, `SessionCreate`) and SDK validation (`api_types.py`, `validation.ts`) accept IDs up to 512 chars (was 100) (#684)
- Peer card prompts reframed as stable identity markers (replaces the prior "biographical/profile facts" language). Induction specialist is now opted out of peer card writes (`can_update_peer_card = False`) so only deduction touches the card (#686)
- Vector store queries no longer fetch embedding vectors — only document metadata is returned, reducing payload size and DB load (pgvector, lancedb, turbopuffer) (#682)
- Langfuse trace metadata now includes `namespace`, `model`, and `provider` so traces can be filtered by deployment slice (#565)
- Deriver: model-aware tokenizer (replaces the previously hardcoded encoding) and explicit guard on empty message content (#647)
- Dialectic level defaults now merge correctly with per-level overrides in `src/config` (#656)
- Default dialectic tool choice switched from forced/required to `auto` (#630)
- Vector sync given a substantial retry budget to tolerate transient embedding provider outages (#604)
- `AgentToolConclusionsDeletedEvent` payload now carries `levels` for parity with the rest of the conclusion event surface (#612)
- Turbopuffer vector store: `InternalServerError` caught and surfaced as a warning rather than a hard failure; unused `upsert_with_retry` and `VectorUpsertResult` removed; explicit silent and explicit-error paths for vector DB server errors (#561)
- Troubleshooting docs updated to reflect nested-env-var form for per-component thinking-budget overrides (#459)
- README refresh (#681)
- CLAUDE.md refreshed against the current `src/` layout (#680)

### Fixed

- Fallback `ModelConfig` temperature and `thinking_budget_tokens` reach the backend on the final retry — previously the primary's values were pre-populated into caller kwargs early and clobbered fallback values via `effective_config_for_call(update=...)` (#459)
- Stream-final retries pin to the `AttemptPlan` that succeeded rather than re-running provider selection through the outer `current_attempt` ContextVar (which could roll streaming back to primary after the tool loop had already switched to fallback) (#459)
- OpenAI structured-output calls continue to use `chat.completions.parse()` with strict schema enforcement, while tool-calling paths use `chat.completions.create()` without `strict:True` for broader proxy compatibility (OpenRouter, vLLM, Ollama) (#459)
- Gemini `cached_content` reuse keys now include `system_instruction` and `tool_config` so cache hits don't cross configurations that differ only in those fields (#459)
- Removed strict parameter validation for thinking params on Anthropic and OpenAI transports — was rejecting valid per-transport configs (#686)
- `reverse` query parameter is now honored on the v3 workspace list (`POST /v3/workspaces/list`), peer list (`POST /v3/workspaces/{workspace_id}/peers/list`), workspace-scoped session list (`POST /v3/workspaces/{workspace_id}/sessions/list`), and peer-scoped session list (`POST /v3/workspaces/{workspace_id}/peers/{peer_id}/sessions`). Honcho SDKs at 2.1.0+ were already sending `reverse=true` for these routes but the server silently ignored it. Ties on `created_at` now fall back to the internal nanoid `id` so ordering remains stable across pages (#685)
- LLM client factories now receive `base_url` from `LLMSettings` for default providers — previously the override path honored `base_url` but the default path didn't, so operators pointing at OpenAI-compatible proxies via `LLM__OPENAI_BASE_URL` were ignored (#643, fixes #641)
- Internal N+1 query in dialectic agent tool execution — collapsed per-iteration DB lookups into a single fetch (#652)
- Dreamer threshold and time-guard semantics: `check_and_schedule_dream` count filter now includes only `documents.level == 'explicit'` (dreamer-created levels are output, not input, and were inflating the threshold and creating a feedback loop); `last_dream_at` write relocated from `enqueue_dream` into `process_dream` so duplicate enqueues or failed runs no longer reset the 8-hour time guard (#573)
- Deriver: blank observations are filtered out before embedding (previously triggered noisy embedding calls and persisted empty rows); blank-observation filtering unified across tool paths (#615)
- Surprisal module: filter for level observations changed from `{"level": levels}` to `{"level": {"in": levels}}` — `apply_filter()` requires operator syntax, so the prior call silently returned 0 results and made the entire Surprisal phase of the Dream cycle a no-op (#581, fixes #559)
- Removed hardcoded `stop_sequences` override from Deriver `ModelConfig` (was clobbering operator-configured stop sequences) (#587)
- Removed stale `stop_sequences` from tests (#607)
- Embedding client: `embed()` now wraps single-string input in an array, restoring compatibility with OpenAI-compatible third-party providers that reject scalar input (#586)
- Docker Compose: deriver service startup gated on the API service healthcheck (prevents races where the deriver starts before the API has run migrations) (#689)
- Docker image: `HEALTHCHECK` directive removed from the shared base image — it probed an HTTP endpoint only the API serves, permanently marking deriver containers as unhealthy. Service-level health checks now belong in each service's own configuration (k8s readiness/liveness probes on the API Deployment only) (#530)
- `tests/unified`: `--test-dir`/`--test-file` arguments now use an argparse mutually-exclusive group instead of manual validation (#650)
- CrewAI example updated for the latest CrewAI protocol (#631)

### Removed

- `src/utils/clients.py` deleted; its responsibilities are split across `src/llm/registry.py`, `src/llm/credentials.py`, and the backend-specific modules (#459)
- `HEALTHCHECK` directive removed from the shared Docker image (#530)

## [3.0.6] - 2026-04-10

### Changed

- Tightened transaction scopes across search, agent tools, queue manager, and webhook delivery to minimize DB connection hold time during external operations (#525)
- Search operations refactored to two-phase pattern — external work (embeddings, LLM calls) completes before opening a transaction (#525)
- Agent tool executor performs external operations before acquiring DB sessions (#525)
- Queue manager transaction scope reduced to only the critical section (#525)
- Webhook delivery no longer holds a DB session parameter (#525)

### Fixed

- Session leakage in non-session-scoped dialectic chat calls (#526)

### Added

- Health check endpoint (`/health`) for container orchestration and load balancer probes (#510)

## [3.0.5] - 2026-04-03

### Fixed

- explicit rollback on all transactions to force connection closed

## [3.0.4] - 2026-04-02

### Added

- JSONB metadata validation enforces 100 key limit and max depth of 5 (#419)

### Changed

- Schemas refactored from single `schemas.py` into `schemas/api.py`, `schemas/configuration.py`, and `schemas/internal.py` with backwards-compatible re-exports (#419)

### Fixed

- Missing `deleted_at` filter on `RepresentationManager._query_documents_recent()` and `._query_documents_most_derived()` allowed soft-deleted documents to leak into the deriver's working representation (#456)
- `CleanupStaleItemsCompletedEvent` emitted spuriously when no queue item was actually deleted (#454)
- Empty JSON file uploads caused unhandled errors; now returns normalized error responses (#434)
- Memory leak: `_observation_locks` switched to `WeakValueDictionary` to prevent unbounded growth (#419)
- SQL injection in `dependencies.py`: parameterized `set_config` calls to prevent injection via request context (#419)
- NUL byte crashes: string inputs (message content, queries, peer cards) now stripped at schema level (#419)
- Filter recursion depth capped at 5 to prevent stack overflow (#419)
- Dedup-skipped observations now correctly reflected in created counts (#477)
- External vector store support for message search — routes queries through configured external vector store with oversampling and
  deduplication to handle chunked embeddings (#479)
- Dialectic agent no longer holds a DB connection during LLM calls — embeddings are pre-computed before tool execution, DB sessions isolated in `extract_preferences`, `query_documents` no longer accepts a DB session parameter (#477)

## [3.0.3] - 2026-02-25

### Added

- Consolidated session context into a single DB session with 40/60 token budget allocation between summary and messages
- Observation validation via `ObservationInput` Pydantic schema with partial-success support and batch embedding with per-observation fallback
- Peer card hard cap of 40 facts with case-insensitive deduplication and whitespace normalization
- Safe integer coercion (`_safe_int`) for all LLM tool inputs to handle non-integer values like `"Infinity"`
- Embedding pre-computation and reuse across multiple search calls in dialectic and representation flows
- Peer existence validation in dialectic chat endpoints — raises ResourceNotFoundException instead of silently failing
- Logging filter to suppress noisy `GET /metrics` access logs
- Oolong long-context aggregation benchmark (synth and real variants, 1K–4M token context windows)
- MolecularBench fact quality evaluation (ambiguity, decontextuality, minimality scoring)
- CoverageBench information recall evaluation (gold fact extraction, coverage matching, QA verification)
- LoCoMo summary-as-context baseline evaluation
- Webhook delivery tests, dependency lifecycle tests, queue cleanup tests, summarizer fallback tests
- Parallel test execution via pytest-xdist with worker-specific databases
- `test_reasoning_levels.py` script for LOCOM dataset testing across reasoning levels

### Changed

- Workspace deletion is now async — returns 202 Accepted, validates no active sessions (409 Conflict), cascade-deletes in background
- Redis caching layer now stores plain-dict instead of ORM objects, with v2-prefixed keys, storage, resilient `safe_cache_set`/`safe_cache_delete` helpers, and deferred post-commit cache invalidation
- All `get_or_create_*` CRUD operations now use savepoints (`db.begin_nested()`) instead of commit/rollback for race condition prevention
- Reconciler vector sync uses direct ORM mutation instead of batch parameterized UPDATE statements
- Summarizer enforces hard word limit in prompt and creates fallback text for empty summaries with `summary_tokens = 0`
- Blocked Gemini responses (SAFETY, RECITATION, PROHIBITED_CONTENT, BLOCKLIST) now raise `LLMError` to trigger retry/backup-provider logic
- Gemini client explicitly sets `max_output_tokens` from `max_tokens` parameter
- All deriver and metrics collector logging replaced with structured `logging.getLogger(__name__)` calls
- Dreamer specialist prompts updated to enforce durable-facts-only peer cards with max 40 entries and deduplication
- `GetOrCreateResult` changed from `NamedTuple` to `dataclass` with `async post_commit()` method
- FastAPI upgraded from 0.111.0 to 0.131.0; added pyarrow dependency
- Queue status filtering to only show user-facing tasks (representation, summary, dream); excludes internal infrastructure tasks

### Fixed

- JWT timestamp bug — `JWTParams.t` was evaluated once at class definition time instead of per-instance
- Session cache invalidation on deletion was missing
- `get_peer_card()` now properly propagates `ResourceNotFoundException` instead of swallowing it
- `set_peer_card()` ensures peer exists via `get_or_create_peers()` before updating
- Backup provider failover with proper tool input type safety
- Removed `setup_admin_jwt()` from server startup
- Sentry coroutine detection switched from `asyncio.iscoroutinefunction` to `inspect.iscoroutinefunction`

### Removed

- `explicit.py` and `obex.py` benchmarks replaced by coverage.py and molecular.py
- Claude Code review automation workflow (`.github/workflows/claude.yml`)
- Coverage reporting from default pytest configuration

## [3.0.2] - 2026-01-27

### Added

- Documentation for reasoning_level and Claude Code plugin

### Changed

- Gave dreaming sub-agents better prompting around peer card creation, tweaked overall prompts

### Fixed

- Added message-search fallback for memory search tool, necessary in fresh sessions
- Made FLUSH_ENABLED a config value
- Removed N+1 query in search_messages

## [3.0.1] - 2026-01-27

### Fixed

- Token counting in Explicit Agent Loop
- Backwards compatibility of queue items

## [3.0.0] - 2026-01-19

### Added

- Agentic Dreamer for intelligent memory consolidation using LLM agents
- Agentic Dialectic for query answering using LLM agents with tool use
- Reasoning levels configuration for dialectic (`minimal`, `low`, `medium`, `high`, `max`)
- Prometheus token tracking for deriver and dialectic operations
- n8n integration
- Cloud Events for auditable telemetry
- External Vector Store support for turbopuffer and lancedb with reconciliation flow

### Changed

- API route renaming for consistency
- Dreamer and dialectic now respect peer card configuration settings
- Observations renamed to Conclusions across API and SDKs
- Deriver to buffer representation tasks to normalize workloads
- Local Representation tasks to create singular QueueItems
- getContext endpoint to use `search_query` rather than force `last_user_message`

### Fixed

- Dream scheduling bugs
- Summary creation when start_message_id > end_message_id
- Cashews upgrade to prevent NoScriptError
- Memory leak in `accumulate_metric` call

### Removed

- Peer card configuration from message configuration; peer cards no longer created/updated in deriver process

## [2.5.1] - 2025-12-15

### Fixed

- Backwards compatibility for `message_ids` field in documents to handle legacy tuple format

## [2.5.0] - 2025-12-03

### Added

- Message level configurations
- CRUD operations for observations
- Comprehensive test cases for harness
- Peer level get_context
- Set Peer Card Method
- Manual dreaming trigger endpoint

### Changed

- Configurations to support more flags for fine-grained control of the deriver, peer cards, summaries, etc.
- Working Representations to support more fine-grained parameters

### Fixed

- File uploads to match `MessageCreate` structure
- Cache invalidation strategy

## [2.4.3] - 2025-11-20

### Added

- Redis caching to improve DB IO
- Backup LLM provider to avoid failures when a provider is down

### Changed

- QueueItems to use standardized columns
- Improved Deduplication logic for Representation Tasks
- More finegrained metrics for representation, summary, and peer card tasks
- DB constraint to follow standard naming conventions

## [2.4.2] - 2025-11-03

### Fixed

- Langfuse tracing to have readable waterfalls
- Alembic Migrations to match models.py
- message_in_seq correctly included in webhook payload

### Changed

- Alembic to always use a session pooler
- Statement timeout during alembic operations to 5 min

## [2.4.1] - 2025-10-24

### Added

- Alembic migration validation test suite

### Fixed

- Alembic migrations to batch changes
- Batch message creation sequence number

### Changed

- Logging infrastructure to remove noisy messages
- Sentry integration is centralized

## [2.4.0] - 2025-10-09

### Added

- Unified `Representation` class
- vllm client support
- Periodic queue cleanup logic
- WIP Dreaming Feature
- LongMemEval to Test Bench
- Prometheus Client for better Metrics
- Performance metrics instrumentation
- Error reporting to deriver
- Workspace Delete Method
- Multi-db option in test harness

### Changed

- Working Representations are Queried on the fly rather than cached in metadata
- EmbeddingStore to RepresentationFactory
- Summary Response Model to use public_id of message for cutoff
- Semantic across codebase to reference resources based on `observer` and `observed`
- Prompts for Deriver & Dialectic to reference peer_id and add examples
- `Get Context` route returns peer card and representation in addition to messages and summaries
- Refactoring logger.info calls to logger.debug where applicable

### Fixed

- Gemini client to use async methods

## [2.3.3] — 2025-10-01

### Changed

- Deriver Rollup Queue processes interleaved messages for more context

### Fixed

- Dialectic Streaming to follow SSE conventions
- Sentry tracing in the deriver

## [2.3.2] — 2025-09-25

### Added

- Get peer cards endpoint (`GET /v2/peers/{peer_id}/card`) for retrieving targeted peer context information

### Changed

- Replaced Mirascope dependency with small client implementation for better control
- Optimized deriver performance by using joins on messages table instead of storing token count in queue payload
- Database scope optimization for various operations
- Batch representation task processing for ~10x speed improvement in practice

### Fixed

- Separated clean and claim work units in queue manager to prevent race conditions
- Skip locked ActiveQueueSession rows on delete operations
- Langfuse SDK integration updates for compatibility
- Added configurable maximum message size to prevent token overflow in deriver
- Various minor bugfixes

## [2.3.1] - 2025-09-18

### Fixed

- Added max message count to deriver in order to not overflow token limits

## [2.3.0] — 2025-08-14

### Added

- `getSummaries` endpoint to get all available summaries for a session directly
- Peer Card feature to improve context for deriver and dialectic

### Changed

- Session Peer limit to be based on observers instead, renamed config value to
  `SESSION_OBSERVERS_LIMIT`
- `Messages` can take a custom timestamp for the `created_at` field, defaulting
  to the current time
- `get_context` endpoint returns detailed `Summary` object rather than just
  summary content
- Working representations use a FIFO queue structure to maintain facts rather
  than a full rewrite
- Optimized deriver enqueue by prefetching message sequence numbers (eliminates N+1 queries)

### Fixed

- Deriver uses `get_context` internally to prevent context window limit errors
- Embedding store will truncate context when querying documents to prevent embedding
  token limit errors
- Queue manager to schedule work based on available works rather than total
  number of workers
- Queue manager to use atomic db transactions rather than long lived transaction
  for the worker lifecycle
- Timestamp formats unified to ISO 8601 across the codebase
- Internal get_context method's cutoff value is exclusive now

## [2.2.0] — 2025-08-07

### Added

- Arbitrary filters now available on all search endpoints
- Search combines full-text and semantic using reciprocal rank fusion
- Webhook support (currently only supports queue_empty and test events, more to come)
- Small test harness and custom test format for evaluating Honcho output quality
- Added MCP server and documentation for it

### Changed

- Search has 10 results by default, max 100 results
- Queue structure generalized to handle more event types
- Summarizer now exhaustive by default and tuned for performance

### Fixed

- Resolve race condition for peers that leave a session while sending messages
- Added explicit rollback to solve integrity error in queue
- Re-introduced Sentry tracing to deriver
- Better integrity logic in get_or_create API methods

## [2.1.2] — 2025-07-30

### Fixed

- Summarizer module to ignore empty summaries and pass appropriate one to get_context
- Structured Outputs calls with OpenAI provider to pass strict=True to Pydantic Schema

## [2.1.1] — 2025-07-23

### Added

- Test harness for custom Honcho evaluations
- Better support for session and peer aware dialectic queries
- Langfuse settings
- Added recent history to dialectic prompt, dynamic based on new context window size setting

### Fixed

- Summary queue logic
- Formatting of logs
- Filtering by session
- Peer targeting in queries

### Changed

- Made query expansion in dialectic off by default
- Overhauled logging
- Refactor summarization for performance and code clarity
- Refactor queue payloads for clarity

## [2.1.0] — 2025-07-17

### Added

- File uploads
- Brand new "ROTE" deriver system
- Updated dialectic system
- Local working representations
- Better logging for deriver/dialectic
- Endpoint for deriver queue status

### Fixed

- Document insertion
- Session-scoped and peer-targeted dialectic queries work now

### Removed

- Peer-level messages

### Changed

- Dialectic chat endpoint takes a single query
- Rearranged configuration values (LLM, Deriver, Dialectic, History->Summary)

## [2.0.5] - 2025-07-11

### Fixed

- Groq API client to use the Async library

## [2.0.4] - 2025-07-02

### Fixed

- Migration/provision scripts did not have correct database connection arguments, causing timeouts

## [2.0.3] - 2025-07-01

### Fixed

- Bug that causes runtime error when Sentry flags are enabled

## [2.0.2] - 2025-06-27

### Fixed

- Database initialization was misconfigured and led to provision_db script failing: switch to consistent working configuration with transaction pooler

## [2.0.1] - 2025-06-26

### Added

- Ergonomic SDKs for Python and TypeScript (uses Stainless underneath)
- Deriver Queue Status endpoint
- Complex arbitrary filters on workspace/session/peer/message
- Message embedding table for full semantic search

### Changed

- Overhauled documentation
- BasedPyright typing for entire project
- Resource filtering expanded to include logical operators

### Fixed

- Various bugs
- Use new config arrangement everywhere
- Remove hardcoded responses

## [2.0.0] - 2025-06-24

### Added

- Ability to get a peer's working representation
- Metadata to all data primitives (Workspaces, Peers, Sessions, Messages)
- Internal metadata to store Honcho's state no longer exposed in API
- Batch message operations and enhanced message querying with token and message count limits
- Search and summary functionalities scoped by workspace, peer, and session
- Session context retrieval with summaries and token allocation
- HNSW Index for Documents Table
- Centralized Configuration via Environment Variables or `config.toml` file

### Changed

- API route is now /v2/
- New architecture centered around the concept of a "peer" replaces the former
  "app"/"user"/"session" paradigm
- Workspaces replace "apps" as top-level namespace
- Peers replace "users"
- Sessions no longer nested beneath peers and no longer limited to a single
  user-assistant model. A session exists independently of any one peer and
  peers can be added to and removed from sessions.
- Dialectic API is now part of the Peer, not the Session
- Dialectic API now allows queries to be scoped to a session or "targeted"
  to a fellow peer
- Database schema migrated to adopt workspace/peer/session naming and structure
- Authentication and JWT scopes updated to workspace/peer/session hierarchy
- Queue processing now works on 'work units' instead of sessions
- Message token counting updated with tiktoken integration and fallback heuristic
- Queue and message processing updated to handle sender/target and task types for multi-peer scenarios

### Fixed

- Improved error handling and validation for batch message operations and metadata
- Database Sessions to be more atomic to reduce idle in transaction time

### Removed

- Metamessages removed in favor of metadata
- Collections and Documents no longer exposed in the API, solely internal
- Obsolete tests for apps, users, collections, documents, and metamessages

## [1.1.0] - 2025-05-15

### Added

- Normalize resources to remove joins and increase query performance
- Query tracing for debugging

### Changed

- `/list` endpoints to not require a request body
- `metamessage_type` to `label` with backwards compatibility
- Database Provisioning to rely on alembic
- Database Session Manager to explicitly rollback transactions before closing
  the connection

### Fixed

- Alembic Migrations to include initial database migrations
- Sentry Middleware to not report Honcho Exceptions

## [1.0.0] - 2025-04-10

### Added

- JWT based API authentication
- Configurable logging
- Consolidated LLM Inference via `ModelClient` class
- Dynamic logging configurable via environment variables

### Changed

- Deriver & Dialectic API to use Hybrid Memory Architecture
- Metamessages are not strictly tied to a message
- Database provisioning is a separate script instead of happening on startup
- Consolidated `session/chat` and `session/chat/stream` endpoints

## [0.0.16] - 2025-03-05

### Added

- Detailed custom exceptions for better error handling
- CLAUDE.md for claude code

### Changed

- Deriver to use a new cognitive architecture that only updates on user messages
  and updates user representation to apply more confidence scores to its known
  facts
- Dialectic API token cutoff from 150 tokens to 300
- Dialectic API uses Claude 3.7 Sonnet
- SQLAlchemy echo changed to false by default, can be enabled with SQL_DEBUG
  environment flag

### Fixed

- Self-hosting documentation and README to mention `uv` instead of `poetry`

## [0.0.15] - 2025-01-06

### Added

- Alembic for handling database migrations
- Additional indexes for reading Messages and Metamessages
- Langfuse for prompt tracing

### Changed

- API validation using Pydantic

### Fixed

- Dialectic Streaming Endpoint properly sends text in `StreamingResponse`
- Deriver Queue handles graceful shutdown

## [0.0.14] — 2024-11-14

### Changed

- Query Documents endpoint is a POST request for better DX
- `String` columns are now `TEXT` columns to match postgres best practices
- Docstrings to have better stainless generations

### Fixed

- Dialectic API to use most recent user representation
- Prepared Statements Transient Error with `psycopg`
- Queue parallel worker scheduling

## [0.0.13] — 2024-11-07

### Added

- Ability to clone session for a user to achieve more [loom-like](https://github.com/socketteer/loom/) behavior

## [0.0.12] — 2024-10-21

### Added

- GitHub Actions Testing
- Ability to disable derivations on a session using the `deriver_disabled` flag
  in a session's metadata
- `/v1/` prefix to all routes
- Environment variable to control deriver workers

### Changed

- public_ids to use [NanoID](https://github.com/ai/nanoid) and internal ID to
  use `BigInt`
- Dialectic Endpoint can take a list of queries
- Using `uv` for project management
- User Representations stored in a metamessage rather than using reserved
  collection
- Base model for Dialectic API and Deriver is now Claude 3.5 Sonnet
- Paginated GET requests now POST requests for better developer UX

### Removed

- Mirascope Dependency
- Slowapi Dependency
- Opentelemetry Dependencies and Setup

## [0.0.11] — 2024-08-01

### Added

- `session_id` column to `QueueItem` Table
- `ActiveQueueSession` Table to track, which sessions are being actively
  processed
- Queue can process multiple sessions at once

### Changed

- Sessions do not require a `location_id`
- Detailed printing using `rich`

## [0.0.10] — 2024-07-23

### Added

- Test cases for Storage API
- Sentry tracing and profiling
- Additional Error handling

### Changed

- Document API uses same embedding endpoint as deriver
- CRUD operations use one less database call by removing extra refresh
- Use database for timestampz rather than API
- Pydantic schemas to use modern syntax

### Fixed

- Deriver queue resolution

## [0.0.9] — 2024-05-16

### Added

- Deriver to docker compose
- Postgres based Queue for background jobs

### Changed

- Deriver to use a queue instead of supabase realtime
- Using mirascope instead of langchain

### Removed

- Legacy SDKs in preference for stainless SDKs

## [0.0.8] — 2024-05-09

### Added

- Documentation to OpenAPI
- Bearer token auth to OpenAPI routes
- Get by ID routes for users and collections
- [NodeJS](https://github.com/plastic-labs/honcho-node) SDK support

### Changed

- Authentication Middleware now implemented using built-in FastAPI Security
  module
- Get by name routes for users and collections now include "name" in slug
- Python SDK moved to separate [repository](https://github.com/plastic-labs/honcho-python)

### Fixed

- Error reporting for methods with integrity errors due to unique key
  constraints

## [0.0.7] — 2024-04-01

### Added

- Authentication Middleware Interface

## [0.0.6] — 2024-03-21

### Added

- Full docker-compose for API and Database

### Fixed

- API Response schema removed unnecessary fields
- OTEL logging to properly work with async database engine
- `fly.toml` default settings for deriver set `auto_stop=false`

### Changed

- Refactored API server into multiple route files

## [0.0.5] — 2024-03-14

### Added

- Metadata to all data primitives (Users, Sessions, Messages, etc.)
- Ability to filter paginated GET requests by JSON filter based on metadata
- Optional Sentry error monitoring
- Optional Opentelemetry logging
- Dialectic API to interact with honcho agent and get insights about users
- Automatic Fact Derivation Script for automatically generating simple memory

### Changed

- API Server now uses async methods to make use of benefits of FastAPI

## [0.0.4] — 2024-02-22

### Added

- apps table with a relationship to the users table
- users table with a relationship to the collections and sessions tables
- Reverse Pagination support to get recent messages, sessions, etc. more easily
- Linting Rules

### Changed

- Get sessions method returns all sessions including inactive
- using timestampz instead of timestamp

## [0.0.3] — 2024-02-15

### Added

- Collections table to reference a collection of embedding documents
- Documents table to hold vector embeddings for RAG workflows
- Local scripts for running a postgres database with pgvector installed
- OpenAI Dependency for embedding models
- PGvector dependency for vector db support

### Changed

- session_data is now metadata
- session_data is a JSON field used python `dict` for compatibility

## [0.0.2] — 2024-02-01

### Added

- Pagination for requests via `fastapi_pagination`
- Metamessages
- `get_message` routes
- `created_at` field added to each Table
- Message size limits

### Changed

- IDs are now UUIDs
- default rate limit now 100 requests per minute

### Removed

- Removed messages from session response model

## [0.0.1] — 2024-02-01

### Added

- Rate limiting of 10 requests for minute
- Application level scoping
