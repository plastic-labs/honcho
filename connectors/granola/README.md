# Granola connector

Reads Granola meeting notes as Honcho ingest records: each note's AI summary,
and what was said, one record per speaker turn (`--no-transcripts` for
summaries only). It writes
them to JSONL files or sends them to the ingest API through the Python SDK.
Through the Honcho CLI it can also follow the notes, polling for what changed
(see [Following notes](#following-notes)). Running it again is safe (see
[Running again](#running-again)).

> **Experimental.** Ingest into auto workspaces is experimental, and so is
> this connector: its records, its options and the ingest API it sends to may
> change or stop working without notice. The CLI commands that import and review
> its output run only with `HONCHO_EXPERIMENTAL=1` set.

## What it needs

A Granola API key (`grn_...`), in a file. Use one of:

- a **workspace key**, made by a workspace admin: it reads the workspace's
  public notes and the spaces granted API access;
- a **personal key with only the "Public notes" scope**, so only notes shared
  with the workspace come in.

It reads only what the key's scope allows, read-only, through Granola's public
API, and keeps to its rate limit (waiting out a `429`). Granola lists only
notes that have an AI summary. A note's private notes are never imported,
whatever the key: Granola returns them only to their owner's key, and the
connector drops them.

## Use

```bash
# The notes an export would read: date, title, owner, series
honcho-granola notes --key-file ~/.granola.key

# Export to files (refuses a directory inside a git checkout)
honcho-granola export --key-file ~/.granola.key \
    [--since 2026-11-01] [--folder NAME ...] [--no-transcripts] [--instance acme] \
    --out ~/granola-export

# Or send to Honcho's ingest API, deriving later
HONCHO_API_KEY=... honcho-granola export --key-file ~/.granola.key \
    --ingest-url http://127.0.0.1:8000 \
    --workspace acme --api-key-env HONCHO_API_KEY

# Or, installed next to the Honcho CLI, read and import in one step
# with the CLI's own workspace and key
export HONCHO_EXPERIMENTAL=1
honcho ingest from granola --key-file ~/.granola.key -w acme
```

The package registers itself as the `granola` source for `honcho ingest from`
(`pip install honcho-cli ./connectors/granola`).

`--since` keeps the notes updated since that date or time, each one whole.
Each note's transcript is read too; `--no-transcripts` reads summaries only.
`--folder NAME` (repeatable, case ignored) keeps only the notes in those
Granola folders, such as a team's meeting folders, so notes shared with the
workspace from other meetings (customer calls, say) stay out; a note in none
of them isn't read further, its transcript included. `--shared-account EMAIL`
marks a room or shared account (see Limits). `--instance`
names the Granola workspace the key reads (`default` unless given): Granola's
API doesn't say which workspace a key belongs to, and records and the follow
position are kept under this name, so keep it the same for one workspace.

**Bot records.** Granola writes every summary, so each is a bot record, and no
person ever replies to one. Sent with `--bots interacted`, every summary would
be held back. So `--bots` is `all` by default here: for `--ingest-url`, and for
`honcho ingest from granola`, which takes the source's own default unless
`--bots` is given.

## What a record holds

Notes with the same meeting title are one container, so one session: a weekly
meeting's notes read as one conversation. The title is the calendar event's,
else the note's, compared casefolded, with whitespace collapsed and the
punctuation around it stripped; the container is named as the latest meeting
wrote it. A note with no title is its own container. Within a session, notes
come oldest first, each summary before its transcript.

| Ingest field | From Granola |
|---|---|
| `source`, `source_instance` | `granola`, the `--instance` name |
| `source_id` | the note's ID; for a transcript turn, `{note id}:turn:{start}`, the start time of the turn's first line as digits (`{n}`, its number, when a line has none) |
| `created_at`, `revised_at` | the meeting's scheduled start (else when the note was created), and the note's last update, so an edited summary is sent as an edit; a turn starts when it was said |
| `container` | the meeting series: `series:` and a hash of its title, or `note:` and the note's ID |
| `author` | for a summary, Granola (see below); for a turn, who spoke (see below) |
| `participants` | a summary's attendees, its owner, and calendar invitees, once each by email |
| `content` | a summary: `Meeting notes: {title}`, `Date: {start} UTC`, then the summary (its markdown, else its text); a turn: what was said |
| `metadata` | `kind` (`summary` or `transcript`), `note_id`, `thread` (`note:{id}`), `title`, `url`, `calendar_event_id`, `scheduled_start` and `scheduled_end`; a turn's `turn` number, `audio` (`microphone` or `speaker`) and `speaker`; `truncated` |

**Who wrote a summary: Granola**, not the note's owner. It's one account,
`{"id": "granola:notes", "name": "Granola", "linkable": false}`, for every note.
It isn't a bot, so memory about the meetings builds up on it, and nothing is
read as if the owner had said what the summary says; `linkable: false` keeps it
from ever being linked with anyone's account. A transcript turn nobody can be named for is the
meeting series' **room**, `{"id": "room:{series id}", "name": "{series name} (room)", "linkable": false}`:
one account per series, kept apart from the notes account. It isn't a bot, so
memory about what was said in the meeting builds up on it, and `linkable: false`
means it's never linked with a person, even when someone in the room says
which account is theirs. The meeting's people are its participants, each with a name
and email; ingest keeps only a digest of the email, to suggest which accounts
in other sources are the same person. Granola gives people no account ID, so a
person's ID is a hash of their email (`person:...`), never the address. An
invitee with only an email is named by the part before the `@`.

**Who said a transcript turn.** Consecutive lines by one speaker are one turn
(cut where a turn would pass the ingest limit):

- the microphone (or a line Granola attributes to `me`) is the note's owner;
- a speaker Granola names is the attendee with exactly that name (casefolded), unless two attendees share it;
- anyone else is the meeting's room, with the label Granola gave in `metadata.speaker`
  (a diarization label like `Speaker B`, or `them`) and at the start of the
  text (`[Speaker B] ...`). Nobody is guessed.

A summary or turn over the ingest limit (25,000 characters) is cut, with
`metadata.truncated`.

Files written by `--out`: `records.jsonl` (ingest records, in send order),
`accounts.jsonl` (each author's and participant's ID, name, email and bot
flag), `containers.jsonl` (each series, with its notes' IDs), and
`export.json` (counts, what was skipped, and the number of requests).

## Running again

Ingest deduplicates on `source_id`, so an overlapping or repeated export adds
only what's new. An edited summary (a later update time) replaces the stored
one during the dry run; after the workspace first derives, ingest refuses it
(`edited_after_derivation`). Refusals are reported as rejections and the export
exits non-zero. A note that can't be read is reported, the others are still
exported, and the export exits non-zero.

## Following notes

```bash
export HONCHO_EXPERIMENTAL=1
honcho ingest from granola --follow --key-file ~/.granola.key -w acme
```

Every `--interval` seconds (300 by default) it lists the notes updated since
its watermark, reads each one in full, and sends what's new or edited. Records
are sent with `--derive auto`. The first poll reads every note, or those
updated since `--since`. Stop it with Ctrl-C; run it again, on any machine, and
it carries on from the position it saved in Honcho: the time its last complete
poll began, less a minute for clock skew. It moves only once everything that
poll sent is settled. With transcripts, a turn an update removed from a
note's transcript is sent as a delete, for the turns this run sent (after a
restart, from then on).

A note deleted in Granola is sent as deletes for its summary and the transcript
turns sent for it. **Only a key that can read every note in the workspace sees
deleted notes**; with a narrower key, such as a personal key, a deleted note
just stops appearing, and nothing is deleted. The first poll sends deletes too,
for notes deleted since an import made without `--follow`; for a note that was
never imported, ingest keeps only a tombstone.

## Limits

- Granola's API returns each note's current summary, so there's no edit
  history.
- A note's records stay in the session they were first imported into, even if
  its meeting title changes.
- Deletes are seen only with a key that reads every note (above). After a
  restart, a deleted note's transcript turns are counted again from the note,
  when Granola still serves it with transcripts; otherwise only its summary
  is deleted. A delete is final: a note restored afterwards is refused.
- A transcript turn's ID is when its first line began, so a turn keeps its ID
  when others before it come or go. A turn that goes (two turns merged after a
  speaker was re-attributed) is deleted, and a delete is final: if a later edit
  splits it out again at the same time, that turn is refused.
- A note Granola refuses for good (a 403 or another 4xx, other than a key
  refused) is skipped and counted, not waited on, so it can't hold the
  watermark; one that fails in a way that may pass (a timeout, a 5xx) is read
  again next poll.
- With transcripts, a 403 on a transcript of a note whose summary reads
  fine stops the run: transcript access is off for the key or the workspace.
- Granola marks every microphone line as the recording account's, so an
  in-room recording is credited to the note's owner, whoever spoke. For a room
  or shared account, pass its email as `--shared-account` (repeatable): on its
  notes the microphone lines go to the meeting's room, as any speaker Granola
  can't name, and a speaker Granola does name is still matched to the attendee.
- With `--follow` and `--derive auto`, edits and deletes apply only until the
  workspace first derives: after that, ingest refuses them to derived records
  (`edited_after_derivation`).
- Not read: private notes and attachments. Folders only decide, with
  `--folder`, which notes come in; a note moved out of them later stays in
  Honcho.
