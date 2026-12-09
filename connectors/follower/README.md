# Follower image

One container that keeps sources flowing into a Honcho workspace: it runs
`honcho ingest from <source> --follow` for each source you name, starts any
that exits again, and needs no volume, since each follower's position is saved
on the Honcho server. It holds the CLI and every connector under
`connectors/`.

Build it from the repository root:

```bash
docker build -f connectors/follower/Dockerfile -t honcho-follower .
```

`Dockerfile.dockerignore` beside the Dockerfile limits the build context, so
the build needs BuildKit (the default in current Docker, and on Fly's
builders).

## Configuration

Everything comes from the environment:

| Variable | What it does |
|---|---|
| `FOLLOW` | The sources to follow, such as `discord github linear`. Each must support `--follow`: `honcho ingest from <source> --help` says. Empty, the container idles, for running commands in it by hand. |
| `FOLLOW_<SOURCE>_ARGS` | That source's own options, split like a shell line: `FOLLOW_DISCORD_ARGS="--guild 123 --token-file /run/secrets/discord"`. `<SOURCE>` is the name upper-cased, `-` as `_`. `honcho ingest from <source> --help` lists them. |
| `SECRET_FILE_<NAME>` | Written to `/run/secrets/<name>` (lower-cased, mode 600) at start, and left out of the followers' environment. For options that take a file, such as `--token-file`, on hosts that hand secrets over as environment variables. |
| `HONCHO_BASE_URL`, `HONCHO_API_KEY`, `HONCHO_WORKSPACE_ID` | Where to write: a Honcho server with ingest on (`EXPERIMENTAL_AUTO_WORKSPACES_ENABLED=true`), an auto workspace on it, and a key that can write to that workspace. |

A follower that exits is started again after 5 seconds, doubling to at most 5
minutes, and back to 5 seconds once a run has lasted 10 minutes. Its lines are
prefixed with its source: `[github] ...`. SIGTERM stops them all.

## The first import is the followers' first run

Start the followers during the workspace's dry run. A follower's first run
reads the source's history (bounded by the options you give it, such as
`--since`), then keeps up, and saves its position on the Honcho server as it
goes. With `--follow` the CLI derives `auto`: later during the dry run, so
nothing is derived until you say so. Review and derive in the container:

```bash
fly ssh console -C "honcho ingest status"
fly ssh console -C "honcho ingest suggestions"
fly ssh console -C "honcho ingest estimate"
fly ssh console -C "honcho ingest derive --source linear --yes"
```

Any derive ends the dry run for the whole workspace: from then on every
follower derives new records as they arrive.

Don't import with plain `honcho ingest from` first and then start following: a
batch import saves no position, so the follower would read the history again,
and anything outside the import's bounds would be derived without review.

## On Fly

`fly.toml.example` is a starting point: one machine, no HTTP service. Keep your
`fly.toml` with your own configuration, and deploy from a checkout of this
repository:

```bash
fly deploy --config /path/to/your/fly.toml --dockerfile connectors/follower/Dockerfile .
fly secrets set SECRET_FILE_DISCORD=... HONCHO_API_KEY=... --config /path/to/your/fly.toml
```
