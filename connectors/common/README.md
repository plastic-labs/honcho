# Shared connector code

What the [Discord](../discord) and [Slack](../slack) connectors do the same
way. It isn't a connector and has no command of its own; both depend on it.

> **Experimental**, like the connectors that use it.

A connector says what its platform sent; this package decides what becomes of
it, so both sources store the same shape.

| Module | What it decides |
|---|---|
| `files` | Which attached files are read (Markdown and plain text, up to 1 MB), how their bytes become text, and the records they become. `SentFiles` remembers which file records went out with which message, so a follower can delete them with it |
| `mentions` | How a platform's mention markup is replaced with names, so that the bot filter still sees the mention |

What stays in each connector: finding the files in a message, authenticating a
download, building a link to a message, and looking up who or what a mention
names.

## A file's record

A text file is a record of its own, sent right after its message:

| Ingest field | Value |
|---|---|
| `source_id` | the message's, then the platform's ID for the file |
| `created_at`, `container`, `author` | the message's |
| `revised_at`, `participants` | none: editing a message doesn't change its files, and a file's text mentions no accounts |
| `content` | `[attachment: NAME]`, then the text |
| `metadata` | `attachment_name`, `attachment_type` (`markdown` or `text`), `attachment_of` (the message's `source_id`), and the message's `url` and `thread` |

A file over the ingest limit is split at line ends into several records: each
says `(part 1 of 3)`, has `part` and `parts` in its metadata, and `:001` and so
on after its `source_id`.

Any other file, one over 1 MB, one that isn't UTF-8 text, and one that couldn't
be downloaded are left as the note the message already has. That is logged, and
the message is sent all the same.
