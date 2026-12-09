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
| `FOLLOW` | The sources to follow, such as `discord github linear slack`. Empty, the container idles, so the first imports can be run in it by hand. |
| `FOLLOW_<SOURCE>_ARGS` | That source's own options, split like a shell line: `FOLLOW_DISCORD_ARGS="--guild 123 --token-file /run/secrets/discord"`. `<SOURCE>` is the name upper-cased, `-` as `_`. `honcho ingest from <source> --help` lists them. |
| `SECRET_FILE_<NAME>` | Written to `/run/secrets/<name>` (lower-cased, mode 600) at start, and left out of the followers' environment. For options that take a file, such as `--token-file`, on hosts that hand secrets over as environment variables. |
| `HONCHO_BASE_URL`, `HONCHO_API_KEY`, `HONCHO_WORKSPACE_ID` | Where to write. The workspace must be an auto workspace, and the key must be allowed to write to it. |

A follower that exits is started again after 5 seconds, doubling to at most 5
minutes, and back to 5 seconds once a run has lasted 10 minutes. Its lines are
prefixed with its source: `[github] ...`. SIGTERM stops them all.

## First import, then follow

Start with `FOLLOW` empty. In the running container, import each source with
`--derive later` (the default for `honcho ingest from`), review it with
`honcho ingest status`, `honcho ingest suggestions` and `honcho ingest
estimate`, and derive with `honcho ingest derive`. Then set `FOLLOW` and
restart: each follower catches up from where its import ended.

```bash
fly ssh console -C "honcho ingest from github --token-file /run/secrets/github --org acme --since 2026-09-01"
```

## On Fly

`fly.toml.example` is a starting point: one machine, no HTTP service. Keep your
`fly.toml` with your own configuration, and deploy from a checkout of this
repository:

```bash
fly deploy --config /path/to/your/fly.toml --dockerfile connectors/follower/Dockerfile .
fly secrets set SECRET_FILE_DISCORD=... HONCHO_API_KEY=... --config /path/to/your/fly.toml
```
