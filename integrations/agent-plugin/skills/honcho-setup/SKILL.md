---
name: honcho-setup
description: First-run setup and health check for Honcho memory. Use when the user asks to set up, connect, sign in to, or check the status of Honcho; when Honcho tool calls return authentication errors; when the context injected at session start says Honcho's capture is signed out; or when the workspace metadata has no user_peer yet.
compatibility: Step 4 runs scripts/honcho.mjs, which needs Node.js 18 or newer and a shell. The other steps need only the honcho MCP server.
---

# Honcho setup

Honcho connects as an MCP server over HTTP. Your client signs in to it with
OAuth; there is no API key to paste and no local server for the MCP tools.
Setup is: sign in, pick where memory lives, record that choice in Honcho so
every tool and agent on the account finds it, and, where your client runs the
plugin's hooks, sign the hooks in too.

## Step 1: Sign in to the MCP server

Ask the user to authenticate the `honcho` MCP server in your client's MCP or
plugin settings (it is often labelled Authenticate, Connect or Sign in). A
browser window completes the sign-in. Verify by calling `list_workspaces`. An
authentication error means the sign-in did not complete; do not retry other
tools until it does.

## Step 2: Choose a workspace

Memory is scoped to a workspace. Ask the user one question:

> Keep this agent's memory on its own, or share it with another Honcho tool?

First make sure the `agent-plugin` workspace exists: call `create_workspace`
with `workspace_id: "agent-plugin"`. It is get-or-create, so this is safe on
every run.

`set_metadata` replaces a resource's whole metadata object. Every write below
is therefore read, merge, write: call `get_metadata`, change only the key in
question, and send the full object back. Never send a single key on its own.

- **On its own:** use the workspace `agent-plugin`. If its metadata has a
  `default_workspace` key from an earlier choice, remove that key and write
  the rest back, or `honcho-memory` will keep using the old shared workspace.
- **Shared:** show the user the result of `list_workspaces` and let them pick
  the workspace their other tool uses (for Claude Code the default is
  `claude_code`, for Cursor `cursor`). Then merge
  `{"default_workspace": "<chosen>"}` into the `agent-plugin` workspace's
  metadata.

## Step 3: Choose the user's peer

Call `get_metadata` on the chosen workspace. If it already has `user_peer`,
confirm it with the user and stop. Otherwise ask what Honcho should call them
(a short handle of letters, digits, `_` and `-`; in a shared workspace it must
match the peer their other tool uses), then merge `{"user_peer": "<handle>"}`
into that workspace's existing metadata and write it back.

## Step 4: Sign in automatic capture (clients that run hooks)

Some clients also run the plugin's hooks, which record every prompt and load
memory at session start without your involvement. A hook is a separate
process: it cannot use the MCP sign-in, so it has its own, stored in
`~/.honcho/config.json` under `hosts.agent-plugin`. Skip this step if you
cannot run shell commands.

Run every command below with Node from this skill's directory
(`scripts/honcho.mjs` is next to this file):

1. `node scripts/honcho.mjs status` shows whether capture is on, and the
   workspace and peers the hooks use. It never prints a key or token.
2. Make the hooks write where the skills read:
   `node scripts/honcho.mjs use --workspace <workspace from Step 2> --peer <handle from Step 3>`.
3. If `status` says capture is off or signed out, or the session-start
   context said the sign-in expired:
   `node scripts/honcho.mjs sign-in`. Show the user the link and code it
   prints and ask them to approve it in the browser. Then run
   `node scripts/honcho.mjs check` until it prints `approved` (each run
   waits up to 25 seconds), or stop if it prints `denied` or `expired`.
4. For a self-hosted Honcho, sign-in does not apply: run
   `node scripts/honcho.mjs use --base-url <url>`, then ask the user to run
   `node <this skill's directory>/scripts/honcho.mjs set-key` in their own
   terminal and paste their key there. Never ask for a key in chat.
   The honcho MCP server in this plugin reaches Honcho cloud only, so on a
   self-hosted server the hooks record prompts and load memory at session
   start, but replies are not recorded.

Capture starts with the next session. `node scripts/honcho.mjs sign-out`
turns it off; the skills keep working through the MCP tools.

Optional: `node scripts/honcho.mjs use --prompt-context on` makes the hooks
add the conclusions that match each prompt to your context. It adds a request
to every prompt, so it is off by default.

## Step 5: Confirm

Report, in a few lines:

- the workspace in use, and whether it is shared;
- the user peer, and your own peer (`agent`);
- whether automatic capture is on;
- what `get_peer_context` returns for the user peer right now (a sentence or
  "nothing yet, memory starts with this conversation").

Then record this conversation as the first entry, following the
`honcho-memory` skill.

## Status check

When asked for Honcho's status, run Step 5 without changing anything, using
`node scripts/honcho.mjs status` for the capture line, and add how many
messages `search` finds for the current session name. If the workspace
metadata has no `user_peer`, say setup is incomplete and offer to finish it.
