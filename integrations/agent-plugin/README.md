# Honcho for Agent Plugins

> Persistent memory for any coding agent that loads Agent Plugins, powered by Honcho

This directory is one plugin in the portable [Agent Plugins](https://agent-plugins.org)
1.1 format. It connects your agent to the hosted Honcho MCP server at
`https://mcp.honcho.dev`, ships the skills that drive the memory loop, and, in
clients that run portable hooks, loads memory at the start of each session and
records your prompts without the agent's involvement. The agent remembers who
you are, what you prefer, and what you were working on across sessions,
projects, and agents.

## Client support

The 1.1 format is new, and clients adopt it at different speeds. Checked on
2026-12-18:

| Client | Result |
| --- | --- |
| GitHub Copilot CLI 1.0.128 | Loads the MCP server, both skills and both hooks. Tested end to end against a real Honcho |
| Codex CLI 0.179.0 | Refuses to install the plugin: it accepts only the 1.0.0 manifest schema so far |

Other clients that support Agent Plugins 1.1 should load it the same way;
they have not been tested yet. A client that loads only MCP servers and skills
still gets the full memory loop from the skills.

## Install

### GitHub Copilot CLI

```bash
copilot plugin marketplace add plastic-labs/honcho
copilot plugin install honcho@honcho
```

The marketplace is `.github/plugin/marketplace.json` at the repo root.

Then:

1. Sign in to the `honcho` MCP server when your client asks. A browser window
   completes the OAuth sign-in. If you do not have an account yet, create one
   at [app.honcho.dev](https://app.honcho.dev) first.
2. Start a session and say "Set up Honcho." The agent runs the `honcho-setup`
   skill: it asks where memory should live and what to call you, and offers to
   turn on automatic capture.

### From a local checkout

Point the client at this directory, for example
`copilot --plugin-dir path/to/honcho/integrations/agent-plugin`, or add your
checkout as a marketplace with `copilot plugin marketplace add path/to/honcho`.

## What you get

| Component | Purpose |
| --- | --- |
| MCP server `honcho` | The hosted Honcho server: `get_peer_context`, `chat`, `search`, `add_messages_to_session`, `create_conclusions`, and the rest of the Honcho API as tools |
| Skill `honcho-memory` | The recall, respond, record loop and the naming conventions |
| Skill `honcho-setup` | Sign-in, workspace choice, automatic capture, status |
| Hook `SessionStart` | Creates the project's session and peers, then adds the peer card, representation and last session summary to the agent's context |
| Hook `UserPromptSubmit` | Records the user's prompt, secrets redacted. Optionally adds the conclusions that match the prompt. Never blocks a prompt |

## How memory is organized

| Honcho concept | Value |
| --- | --- |
| Workspace | `agent-plugin`, or a shared workspace you pick during setup |
| User peer | the handle you choose once, stored in workspace metadata |
| Agent peer | `agent`, the same peer for every client |
| Session | one per project: `agent-<owner>-<repo>` from the git remote, else `agent-<folder>` |

To share memory with another Honcho integration (for example Claude Code),
pick that tool's workspace during setup and use the same handle. See
[Unified Memory Setup](https://honcho.dev/docs/v3/guides/recipes/unified-memory-setup).

## Automatic capture

A hook is a separate process and cannot use the OAuth token your client holds
for the MCP server. The hooks have their own sign-in, stored in
`~/.honcho/config.json` under `hosts.agent-plugin`, the file the other Honcho
plugins share. The `honcho-setup` skill runs it with the bundled helper:

```bash
node skills/honcho-setup/scripts/honcho.mjs status    # what the hooks will do
node skills/honcho-setup/scripts/honcho.mjs sign-in   # device sign-in in the browser
node skills/honcho-setup/scripts/honcho.mjs use --workspace <name> --peer <handle>
node skills/honcho-setup/scripts/honcho.mjs sign-out
```

Without a sign-in every hook exits without output and the skills carry the
whole loop through the MCP tools. A `HONCHO_API_KEY` from `honcho init` also
works where your client passes it through. For a self-hosted Honcho, run
`use --base-url <url>` and then `set-key` in your own terminal. The bundled
MCP server reaches Honcho cloud only, so on a self-hosted server the hooks
record prompts and load memory, and the agent is told not to record its
replies through MCP.

The portable `Stop` event does not carry the agent's reply, so no hook can
record it. When capture is on, the session-start context tells the agent that
prompts are captured and asks it to record only its own reply, with one
`add_messages_to_session` call. When capture is off, the skill has it record
both sides.

When the Honcho account is out of credits, prompts are refused and not saved.
`UserPromptSubmit` then has the agent tell you once, with the billing link, and
once more when saving works again.

`use --prompt-context on` makes `UserPromptSubmit` also query the conclusions
about you that match each prompt and add up to five to the context. It adds a
request to every prompt, so it is off by default. Hooks need Node.js 18 or
newer on `PATH`. Set `HONCHO_HOOK_DEBUG=1` to get a one-line log per hook on
stderr.

## What leaves your machine

- MCP requests go to `https://mcp.honcho.dev`, which calls
  `https://api.honcho.dev` on your behalf with your OAuth token.
- With capture on, the hooks send your prompts (common secret formats
  replaced with `[redacted]`, at most 8,000 characters) to
  `https://api.honcho.dev`, or your own server. They use only their own
  sign-in, never the honcho CLI's key at the top of the config file.
- Recorded content: your prompts, the agent's replies as prose, and
  conclusions about you. The skills tell the agent to redact secrets and never
  to record raw tool output or file contents.
- Requests carry `X-Honcho-Plugin: agent-plugin-honcho/<version>`, and the
  hooks add `X-Honcho-Host: agent-plugin (<platform>)`. No other identifying
  header is sent.

## Development

The hooks and the setup helper are TypeScript under `src/`, bundled into the
committed `dist/hook.mjs` and `skills/honcho-setup/scripts/honcho.mjs`, so an
install needs no build step:

```bash
bun install
bun run check   # typecheck
bun run build   # rebuild both bundles after editing src/
bun run test    # builds, then runs the tests
```

The tests validate the manifests and every hook output against the 1.1.0
schemas in `tests/schemas/`, and run the built bundle with `node`, JSON on
stdin and a scrubbed environment, against an in-process mock of the Honcho API.

Build with bun 1.4.4, the version CI pins: CI rebuilds both bundles and fails
if they differ from the committed ones.

To release: bump `version` in `plugin.json` and the `X-Honcho-Plugin` header
in `mcp.json` together, run `bun run build`, add a changelog entry, and merge.

## Links

- [Agent Plugins guide](https://honcho.dev/docs/v3/guides/integrations/agent-plugins)
- [Agent Plugins specification](https://agent-plugins.org)
- [MCP server reference](https://honcho.dev/docs/v3/guides/integrations/mcp)
- [Honcho docs](https://honcho.dev/docs)
