---
name: experimental-features
description: Add, audit, or graduate an experimental Honcho feature across every surface it reaches — server, API reference, Python and TypeScript SDKs, CLI, MCP, docs and changelogs. Use when building a feature that should ship off by default, when marking an existing feature experimental, when checking that an experimental feature is labeled and gated everywhere (not just in the server), or when promoting one to stable.
---

# Experimental features

An experimental feature is **off unless someone opts in**, **says "experimental"
everywhere people meet it**, and **can be backed out**. For now, experimental
means self-hosted only: nothing experimental is on for managed (hosted)
tenants, so docs, PRs and changelogs must not promise hosted access.

The reference implementation is auto workspaces and ingest (#1584–#1622). When
this skill says "like ingest", open the named file and copy its pattern.

The most common mistake is gating and labeling the server and stopping there.
A feature reaches users through up to eight surfaces; work through all of them
(section 2), then run the audit (section 4).

## 1. The four rules

1. **Off by default.** Nobody gets it by accident. Server behavior sits behind
   a server switch, `EXPERIMENTAL_<NAME>_ENABLED`, that defaults to false (and
   may also need a per-workspace opt-in). CLI commands and flags sit behind
   `HONCHO_EXPERIMENTAL=1`.
2. **Harmless when off or failing.** With the feature off, or when it errors,
   the rest of Honcho behaves as if it weren't there. No existing hot path
   changes shape when the opt-in is off; an exception in the experimental path
   never fails an unrelated request or work unit.
3. **Reversible.** Schema changes are additive (new tables, nullable columns)
   and live in their own migration, so the feature can be backed out without
   touching anything else.
4. **Labeled.** Every route, SDK method and CLI command says
   `Experimental: <feature> may change or stop working without notice.`, and
   its API reference pages sit in the `experimental` group, tagged
   `Experimental`.

## 2. Surface by surface

### Server opt-in (`src/`)

- **Every experimental feature gets a server switch, off by default.** Register
  it in `src/config.py`: add the name to `ExperimentalFeature` and
  `EXPERIMENTAL_FEATURES` (name and one-line description), and an
  `<NAME>_ENABLED: bool = False` field on `ExperimentalSettings`. The switch is
  `EXPERIMENTAL_<NAME>_ENABLED`, or `<NAME>_ENABLED` under `[experimental]` in
  `config.toml`. Tuning settings stay in the feature's own `HonchoSettings`
  subclass. `tests/test_config.py` fails until the registry and the switches
  match. Check the switch with `settings.EXPERIMENTAL.is_on("<name>")`; the
  API logs the ones that are on at startup.
- A per-workspace opt-in is additional, not a substitute: use one when the
  feature changes what a workspace *is* (ingest: `auto: true` on
  `POST /workspaces`, stored as `workspaces.auto_enabled_at`, checked by
  `require_auto_workspace` in `src/crud/ingest_status.py`). A workspace
  setting alone would let any hosted tenant turn the feature on.
- With the switch off, a route answers **405** naming the switch (see
  `src/crud/ingest_status.py`), never a 5xx, and nothing else changes. Stuff
  made while the feature was on keeps working once it is turned back on. A
  non-opted-in workspace keeps its own 4xx (ingest: 409 "Not an auto
  workspace"). Declare each such response in the route's `responses=` so it
  reaches the OpenAPI spec.
- `GET /v3/experimental` (`src/routers/experimental.py`) lists the registered
  features and whether each is on, and the SDKs (`experimental_features()`,
  `experimentalFeatures()`) and `honcho doctor` read it, so registering the
  feature is what makes it visible to clients. Nothing else to add there.
- Put any new task type through the usual rules: a new deriver task type is
  paused under `derivation_paused` until it's added to
  `crud.deriver.PAUSE_EXEMPT_TASK_TYPES` — decide on purpose.

### Schema (`migrations/`)

- One migration for the feature, additive only. Write its test in
  `tests/alembic/revisions/test_<rev>_<name>.py` (enforced by
  `scripts/ensure_alembic_tests.py`); `test_7dbf160eb7c9_add_ingest_tables.py`
  is the model.
- `downgrade()` must drop exactly what `upgrade()` added. Backing out the
  feature is a downgrade of this one revision.
- The release that ships it bumps `migrations/compat.toml`; note that in the
  PR so the release owner sees it.

### API and API reference (`src/routers/`, `docs/v3/api-reference/`, `docs/docs.json`)

- Every route docstring ends with the paragraph
  `Experimental: <feature> may change or stop working without notice.`
  (`src/routers/ingest.py`). New request fields on stable schemas say
  `Experimental.` first in their `description` (`auto` in `src/schemas/api.py`).
- Give the router its own tag (`tags=["ingest"]`), and put its group in
  `docs/docs.json` as a subgroup named `"<tag>"` inside the `experimental`
  group, the last group of the API Reference tab. That keeps experimental
  endpoints below the stable ones and together in one place. The group is
  hand-written in `docs.json`, not taken from the tag.
- Every endpoint page under `docs/v3/api-reference/endpoint/<tag>/` has
  `tag: "Experimental"` in its frontmatter (the sidebar badge) and opens with
  a `<Warning>` (copy `ingest/derive.mdx`): experimental, self-hosted only for
  now, may change without notice, link to the feature's page.
- Regenerate `docs/v3/openapi.json` with `scripts/generate_openapi.py`.

### Python SDK (`sdks/python/`)

- Docstring of every new method, in **both** `src/honcho/client.py` and
  `src/honcho/aio.py`, carries the `Experimental:` line; so do new types in
  `api_types.py` and new constructor parameters (`auto` on `Honcho`).
- `sdks/python/CHANGELOG.md`: the entry starts `<Feature> (experimental):` and
  names the minimum server version.

### TypeScript SDK (`sdks/typescript/`)

- Every new method and exported type gets a `@experimental` JSDoc tag with the
  same sentence (`src/client.ts`, `src/validation.ts`), and new client options
  say so in their doc comment.
- `sdks/typescript/CHANGELOG.md`, same form as Python.

### CLI (`honcho-cli/`)

- Commands: `@experimental` from `honcho_cli.experimental`, placed **under**
  `@app.command(...)`. It prefixes help with `Experimental:` and exits 1 with
  an `EXPERIMENTAL` error unless `HONCHO_EXPERIMENTAL=1`, honoring `--json`.
- Flags on stable commands: call `require_experimental("`--flag`")` when the
  flag is used, and start its help with
  `Experimental (needs HONCHO_EXPERIMENTAL=1):` (`--auto` in
  `commands/workspace.py`).
- A new command group's `help=` says
  `Experimental: ... Off by default: set HONCHO_EXPERIMENTAL=1.`
- A 405 from a disabled feature is reported as `FEATURE_DISABLED` with the
  server's message (`commands/workspace.py`); route new experimental calls
  through the same handling.
- Test both sides of the gate in `honcho-cli/tests/` (refused without the
  variable, runs with it; `test_ingest.py`).
- Regenerate `docs/snippets/cli-commands.mdx` with
  `uv run --package honcho-cli python honcho-cli/scripts/generate_cli_docs.py`
  (it's generated; don't hand-edit). Update `honcho-cli/README.md`,
  `skills/honcho-cli/SKILL.md`, and `honcho-cli/CHANGELOG.md`.

### MCP (`mcp/`)

- Default: don't add MCP tools for an experimental feature. An MCP client
  can't see `HONCHO_EXPERIMENTAL`, and tool descriptions are read by models
  that won't relay a warning. If a tool is needed, its description starts
  `Experimental:`, it's off unless configured on, and `mcp/CHANGELOG.md` says
  so. Ingest has no MCP tools.

### Feature docs (`docs/v3/contributing/experimental/`)

- A page under Self-Hosting › Experimental Features that opens with a
  `<Warning>`: experimental, self-hosted only for now, may change without
  notice (`ingest.mdx`).
- A row in `overview.mdx`'s table with the server version it needs, and the
  page in the `Experimental Features` group in `docs/docs.json`.
- The switch in `config.toml.example` (under `[experimental]`) and in the
  Experimental section of `docs/v3/contributing/configuration.mdx`, plus any
  tuning settings. The page and the overview row name the switch
  (`EXPERIMENTAL_<NAME>_ENABLED=true`).

### Changelogs

- Root `CHANGELOG.md` and each touched package's changelog say
  "experimental" in the entry, and the root entry names the migration.

## 3. Hosted (managed) Honcho

Experimental features ship in `main` and in releases, but only self-hosters
turn them on. Turning one on for some hosted customers needs per-tenant
enablement on the server, off by default — not built yet. Scope it when a
hosted customer needs a feature; don't improvise it inside a feature PR.

## 4. Audit

Run before opening the PR (and from `pre-pr`). Replace `<feature>`, `<tag>`,
`<method>`, `<command>` with the feature's names; every surface the feature
touches should match.

```bash
grep -n -A2 "EXPERIMENTAL_FEATURES" src/config.py             # feature registered
grep -n "Experimental" src/routers/<tag>.py                  # every route
jq -r '.. | objects | select(.group? == "experimental") | .pages[] | objects | .group' docs/docs.json  # lists <tag>
grep -Ln "<Warning>" docs/v3/api-reference/endpoint/<tag>/*.mdx  # prints none
grep -L '^tag: "Experimental"' docs/v3/api-reference/endpoint/<tag>/*.mdx  # prints none
grep -n -A12 "def <method>" sdks/python/src/honcho/{client,aio}.py | grep -c Experimental
grep -n -B4 "<method>(" sdks/typescript/src/client.ts | grep -c @experimental
grep -n -B2 "def <command>" honcho-cli/src/honcho_cli/commands/*.py | grep -c "@experimental"
HONCHO_EXPERIMENTAL= uv run --package honcho-cli honcho <command>; echo $?  # 1, EXPERIMENTAL
grep -n -i "experimental" CHANGELOG.md */CHANGELOG.md sdks/*/CHANGELOG.md
```

Checklist:

- [ ] Off unless opted in (registered `EXPERIMENTAL_<NAME>_ENABLED` switch,
      default false; CLI behind `HONCHO_EXPERIMENTAL=1`)
- [ ] Off on a managed deployment without anyone remembering to turn it off
      (the server switch, not just a per-workspace flag)
- [ ] Harmless when off or failing; 4xx, not 5xx, when off
- [ ] Schema changes additive, in their own tested migration, downgrade clean
- [ ] "Experimental" on every route, SDK method (Python sync + async, TS),
      CLI command/flag, and API reference group and page
- [ ] Docs page with the self-hosted warning, listed in the overview and nav
- [ ] Settings documented; CHANGELOG entries in every touched package
- [ ] No doc, PR or changelog promises hosted access

## 5. Graduating to stable

Reverse every surface in one PR, so nothing stays half-labeled:

- Remove the `Experimental:` lines, `@experimental` tags, and the CLI gate
  (`@experimental`, `require_experimental`). Keep the server opt-in only if it
  is still a product choice, not a safety net.
- Move the API group out of `experimental` to sit with the stable groups, and
  remove the endpoints' `tag: "Experimental"` lines and warnings.
- Move the docs page into the regular docs, add a `redirects` entry in
  `docs/docs.json` from the old path, and remove the overview row.
- Changelogs: "<Feature> is no longer experimental".
- Run the audit greps again; each should now come back empty.
