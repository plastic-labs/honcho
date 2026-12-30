# Linear connector

Reads Linear teams' issues, projects, project updates and documents as Honcho
ingest records, and writes them to JSONL files or sends them to the ingest API
through the Python SDK. Through the Honcho CLI it can also follow the teams,
polling for what changed (see [Following teams](#following-teams)). Running it
again is safe (see [Running again](#running-again)).

> **Experimental.** Ingest into auto workspaces is experimental, and so is
> this connector: its records, its options and the ingest API it sends to may
> change or stop working without notice. The CLI commands that import and review
> its output run only with `HONCHO_EXPERIMENTAL=1` set.

## What it needs

A personal API key, in a file (Linear: Settings, Account, Security & access;
read access is enough). It reads what its user can see, read-only: it only
queries Linear's GraphQL API, and waits out rate limits. An OAuth access token
works too.

## Use

```bash
# The teams an export would read
honcho-linear teams --key-file ~/.linear.key --all-teams

# Export to files (refuses a directory inside a git checkout)
honcho-linear export --key-file ~/.linear.key \
    --team ENG [--team KEY ...] [--all-teams] \
    [--since 2026-01-01] [--no-projects] --out ~/linear-export

# Or send to Honcho's ingest API, deriving later
HONCHO_API_KEY=... honcho-linear export --key-file ~/.linear.key \
    --team ENG --ingest-url http://127.0.0.1:8000 \
    --workspace acme --api-key-env HONCHO_API_KEY

# Or, installed next to the Honcho CLI, read and import in one step
# with the CLI's own workspace and key
export HONCHO_EXPERIMENTAL=1
honcho ingest from linear --key-file ~/.linear.key --team ENG -w acme
```

The package registers itself as the `linear` source for `honcho ingest from`
(`pip install honcho-cli ./connectors/linear`). There the CLI sends the records
and holds back unanswered bot records, so `--bots` is the CLI's option.

`--all-teams` reads the workspace's **public** teams, skipping retired and
archived ones. A private team is read only when it's named with `--team`: who
can see a team isn't who can query the workspace.

`--bots` picks the bot records sent with `--ingest-url`: `interacted` (the
default) sends a bot's record only when a person replied to it or mentioned the
bot about it on the same issue, update or document, `all` sends every one,
`none` none. `--out` always writes every record; `honcho ingest import --bots`
makes the same choice when the file is imported.

`--since` keeps what changed since that date, each item whole: the issues
updated since or with a comment changed since (with all their comments), and in
their projects the updates and documents changed or commented on since, and a
project's own text if it changed. `--no-projects` reads issues only.

## What a record holds

A team's issues are one container, so one session; each project is its own.
Each record opens with a line naming what it belongs to (`Comment on ENG-12:`,
`Project update (on track):`, `Document: Design`).

| Ingest field | From Linear |
|---|---|
| `source`, `source_instance` | `linear`, the workspace's ID. Linear users belong to one workspace. |
| `source_id` | the item's ID; for a project's text or a document, the ID and a hash of the text (see below) |
| `created_at`, `revised_at` | when it was created, and for a comment or an update when it was edited; for an issue its last update, since Linear keeps no edit time for a title or description; for a project's text or a document, when it was last updated |
| `container` | the team, or the project; `parent_id` is the workspace |
| `author` | who wrote it (see below) |
| `participants` | an issue's assignee, a project's lead, a document's last editor, a reply's parent comment's author, and the people it mentions (outside code) |
| `content` | the header line, then the text |
| `metadata` | `team` (its key) or `project` and `project_id`, `kind`, `url`, `thread` (`issue:<id>`, `update:<id>`, `document:<id>`, `project:<id>`: the conversation inside the session, which scopes mentions), an issue's identifier, state and project at export time and its parent issue, an update's health, a document's title and `version`, a split document's `part` and `parts`, and for a reply `reply_to` |

Who wrote a record:

- a Linear **user**: its ID, full name (or its display name, when the full
  name is just an email address, as Linear sets it for someone who never
  entered a name), display name (its handle and an alias) and email. Ingest
  keeps only a digest of the email, to suggest which accounts in other sources
  are the same person. An app user (an agent, an integration's user) is a bot;
- else a person **outside Linear** whose words Linear synced in, such as a
  Slack or email requester: a person, with an `external:` ID;
- else the **integration** that wrote it (`Sentry`, `Rootly`): a bot.

Records, per team: each **issue** (archived ones too), its title and
description, and each **comment** on it. Per project (read with the first
selected team that has it): its **name, summary and description**, each
**project update** with its health, each **document** in it, and the comments on
updates and documents. An empty comment or update is skipped. A document only
its owner can see, and a trashed one, are never read.

A project's text and a document change often, and ingest refuses an edit once
a workspace has derived. So each **version** is its own records: the source ID
carries a hash of the text, an unchanged text comes back as the same records,
and a changed one is new records beside the old, dated when it was last
updated, so the newer version can be told from the older. A text over the
ingest limit is split into parts, at headings where it can, each part with the
header.

What Linear brought in from **GitHub** is skipped: issues created from GitHub
issues, comments Linear's GitHub integration synced in, and anything from a
one-time GitHub import. The integration writes them, so they'd arrive with a
bot as their author, and the [GitHub connector](../github) reads the originals
with their real authors. Comments written in Linear on such an issue are kept.
`--keep-github-synced` exports them too, attributed to the integration.

Not exported: issue history (status, assignee and label changes), initiatives,
cycles, documents outside projects, reactions and attachments.

Files written by `--out`: `records.jsonl` (ingest records, in send order),
`accounts.jsonl` (each author's and participant's ID, name, handle, email and
bot flag), `containers.jsonl` (each team and project, with its members' user
IDs: who is on which team and project, as Linear declares it), and
`export.json` (counts, what was skipped, and the number of requests).

## Running again

Ingest deduplicates on `source_id`, so an overlapping or repeated export adds
only what's new. An edited comment or update, or an issue whose title or
description changed (with a later update time), replaces the stored one during
the dry run; after the workspace first derives, ingest refuses it
(`edited_after_derivation`). Refusals are reported as rejections and the export
exits non-zero; the stored version stays. A team that can't be read completely
sends nothing, and the export exits non-zero.

## Following teams

```bash
export HONCHO_EXPERIMENTAL=1
honcho ingest from linear --follow --key-file ~/.linear.key --team ENG -w acme
```

Every `--interval` seconds (300 by default) it reads, for each team, what
changed since its last poll, as `--since` does, and sends what's new or edited.
Records are sent with `--derive auto`. The first poll reads everything, or what
changed since `--since`. Stop it with Ctrl-C; run it again, on any machine, and
it carries on from the position it saved in Honcho: per team, the time its last
complete poll began (less a minute, for clock skew), once everything it sent for
the team's issues and the projects it read is accepted: one time for its issues
and one for its projects. A team that couldn't be read keeps its times, and a
run with `--no-projects` keeps the projects one. A project several teams share is read with the first of
them; while its records aren't all accepted yet, it keeps the time it was read
from, so a restart that follows another team reads it from there. The position
stays small however many projects there are. A team new to the follower is read
in full, or since `--since`; a project that joins a followed team is read from
the team's time, so what it held before then needs an export with `--since`.

It doesn't see deletions: polling can't.

## Limits

- Linear's API returns each item's current text, and never a deleted one, so an
  export has no edit history or deletions.
- An issue's state and project, and a project's status, are as of the export.
- An issue moved to another team gets a new identifier, so its opening post's
  text changes: during the dry run the new text replaces the old, after it the
  move is refused as an edit. Its records stay in the session they were first
  imported into.
