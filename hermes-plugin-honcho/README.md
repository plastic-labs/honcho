# Honcho Memory Provider

Honcho gives Hermes memory of the user across sessions. Each Hermes chat is a Honcho session; Honcho reasons over the conversation in the background, the user's profile is loaded at the start of every session, and what Honcho knows about the user is added to some turns (every second one by default). The agent can also ask, search and save through four tools.

Honcho docs: <https://docs.honcho.dev/v3/guides/integrations/hermes>

## Get Started

Run these in the Hermes profile you want to use:

```bash
hermes plugins install honcho
hermes memory setup honcho
hermes
```

Already set up Honcho for another agent? `uvx honcho-cli install hermes` installs and enables this plugin and uses the API key in `~/.honcho/config.json`, so Hermes shares memory with your other agents. Run `hermes memory setup honcho` afterwards for the options below.

Accept the dependency prompt during install. Setup asks for Honcho cloud or a self-hosted server, then how to sign in: **OAuth** opens a browser and refreshes its own tokens, **device** prints a code to approve from any other machine (for SSH and headless setups), and **apikey** takes a key from [app.honcho.dev](https://app.honcho.dev). It then asks for your name, the agent's name and the workspace, and tests the connection. The desktop app offers the browser flow as a **Connect** link next to the memory-provider dropdown.

Check it with `hermes honcho status`.

## What It Does

- **Sessions:** one Honcho session per Hermes chat. `/new`, `/resume` and `/branch` start a new one; compression continues the current one. This holds on Telegram, Discord and other gateways too. `sessionStrategy` can put every chat in a git repository or directory into one shared session instead.
- **Scopes:** a new session joins its git repository's scope and this machine's scope, so `honcho_chat` can answer from one project or one machine. Messaging chats join the machine scope only.
- **Saving:** every user and assistant message, in the background. Cron runs are skipped. When Hermes wrote the user side itself (cron output delivered to Bot Chat, heartbeats, background-process and delegation notices, hosted-room rounds), only the agent's reply is saved. Set `machineTurns` to `agent-only` to do the same for every automated run.
- **Memory files:** the first time Honcho runs in a profile, Hermes' `MEMORY.md`, `USER.md` and `SOUL.md` are uploaded once, for the profile's owner (`peerName`). The host block records it as `memoryFilesUploaded`.
- **At session start:** the memory directives and the user's profile card go into the system prompt.
- **During a chat:** Honcho's answer about the user is added to every second turn by default (see `autoRecall` and `dialecticCadence` below). The first turn asks in the background and never waits, so the first answer arrives on the second turn.
- **When memory is paused:** if the Honcho account is out of credits or the credential is rejected, each turn reminds the agent until memory resumes, and the agent tells the user. Hermes itself also says when memory pauses, including when Honcho can't be reached, and when it resumes (on the CLI, and elsewhere on Hermes v1.0.5 and later).

## Tools

| Tool | Description |
|------|-------------|
| `honcho_chat` | Ask Honcho about the user. `scope` limits the answer to a repository or machine scope; `workspace: true` asks across everyone in the workspace; `reasoning_level` defaults to `medium` |
| `honcho_search` | Search past messages across sessions and return ranked excerpts |
| `honcho_profile` | Read or replace the user's profile card |
| `honcho_conclude` | Save, list or delete conclusions about the user |

## Config

Settings live in `$HERMES_HOME/honcho.json`, under `hosts.hermes` (or `hosts.hermes_<profile>` for a named profile). Setup writes the connection settings; the rest are optional. The Desktop settings panel shows all of them except `enabled` and the last two.

| Key | Default | Description |
|-----|---------|-------------|
| `apiKey` | — | API key, or the OAuth access token when signed in. Falls back to `HONCHO_API_KEY`; in a gateway serving several profiles, only from the profile's own `.env` |
| `baseUrl` | Honcho cloud | Self-hosted server URL |
| `workspace` | `hermes` | Honcho workspace |
| `peerName` | — | Your name in Honcho |
| `aiPeer` | `hermes` | The agent's name in Honcho |
| `enabled` | on when a key or URL is set | Turn Honcho on or off for this profile |
| `pinUserPeer`, `userPeerAliases`, `runtimePeerPrefix` | — | How gateway users (Telegram, Discord, ...) map to Honcho peers; see [Gateways and multiple users](https://docs.honcho.dev/v3/guides/integrations/hermes#gateways-and-multiple-users) |
| `a2aSessions` | `true` | Save DMs from other bots, and turns from peers on Hermes' A2A platform, in their own session per bot |
| `sessionStrategy` | `per-chat` | Which chats share a Honcho session: `per-chat`, `per-repo` (every chat in the same git repository, named after it) or `per-directory` (same working directory). Messaging-gateway chats stay one per chat |
| `machineTurns` | `full` | What to save from automated runs (one-shot `chat -q` and `-z`, Kanban workers, cron, webhooks). `agent-only` saves the agent's reply and never the prompt, and saves cron replies too |
| `observeAi` | `true` | Let Honcho model the agent's own peer from its messages. `false` models only the user |
| `autoRecall` | `true` | Add Honcho's answer about the user to a turn, every `dialecticCadence` turns. `false` leaves Honcho to its tools |
| `logging` | `false` | Write what each turn injected to `~/.honcho/injection.log` |
| `dialecticReasoningLevel` | `medium` | Reasoning level of the per-turn answer. Edit `honcho.json` to change it |
| `dialecticCadence` | `2` | Ask every N turns. Edit `honcho.json` to change it |

Gateway identity mapping, several profiles sharing a workspace, self-hosting and troubleshooting are in the [Honcho docs](https://docs.honcho.dev/v3/guides/integrations/hermes).

## Commands

| Command | Description |
|---------|-------------|
| `hermes memory setup honcho` | Set up Honcho |
| `hermes honcho status` | Show this profile's settings and test the connection |
| `hermes honcho enable` / `disable` | Turn Honcho on or off for this profile |
| `hermes honcho peer --user <name>` / `--ai <name>` | Rename your peer or the agent's |
| `hermes honcho peers map` | Map gateway accounts to Honcho peers |
| `hermes honcho identity <file>` | Seed the agent's identity from a file such as SOUL.md |
| `hermes honcho sync` | Give every Hermes profile its own settings block |

## Requirements

- Honcho cloud, or a self-hosted Honcho server v3.1.0 or later
- `honcho-ai` 2.5 or later, installed with the plugin

## Development

The unit tests run against a pinned Hermes install (the plugin imports Hermes core
modules) and make no network calls:

```bash
cd hermes-plugin-honcho/tests
uv run pytest
```

The Hermes pin is the `hermes-agent` entry in `tests/pyproject.toml`; bump it together
with `uv lock` in `tests/`. Keep test dependencies out of the plugin's own
`pyproject.toml`: Hermes locks that file, and a `hermes-agent` entry there breaks every
install.

### Releases

Hermes installs this plugin from its catalog entry
([`plugin-catalog/honcho.yaml`](https://github.com/NousResearch/hermes-agent/blob/main/plugin-catalog/honcho.yaml)),
which pins a commit and the version `plugin.yaml` carries there. So the version is
committed, not stamped at release time:

1. In a PR, bump `version` in `plugin.yaml` and `pyproject.toml`, and run `uv lock` in
   `tests/`. CI checks that the three agree.
2. After it merges, run the **Release hermes-plugin-honcho** workflow from Actions on
   `main` with that version. It checks the version is above the catalog's, runs the
   tests and `hermes plugins validate`, and creates a draft GitHub Release
   `hermes-plugin-honcho-vX.Y.Z` at that commit.
3. Its job summary has the `honcho.yaml` change (`sha`, `version`, `image`), a PR title
   and the commits since the current pin. Propose it on `hermes-agent`; catalog pin
   bumps are reviewed there.
4. Publish the draft release once that PR merges. That creates the tag. Users get the
   new version with `hermes plugins update honcho`.
