# Changelog

All notable changes to the Honcho plugin for Agent Plugins clients.

## [0.1.1] - Unreleased

- When the Honcho account is out of credits, the agent tells you once in the
  conversation, with the billing link, and once more when memory is saving
  again.
- The `honcho-memory` skill tells the agent to pass on an out-of-credits error
  from a Honcho tool once, then carry on without memory.

## [0.1.0] - 2026-12-18

First release, in the Agent Plugins 1.1 format.

- Connects to the hosted Honcho MCP server at `https://mcp.honcho.dev` with
  OAuth sign-in in the client.
- Two portable hooks, run with `node` from the committed `dist/hook.mjs`:
  `SessionStart` loads the peer card, representation and last session summary
  into the agent's context, and `UserPromptSubmit` records each prompt with
  common secret formats (keys, tokens, passwords, private keys) redacted.
  The hooks use only their own sign-in in `hosts.agent-plugin`, never the
  honcho CLI's top-level key. Prompt-time conclusion search is behind
  `promptContext`, off by default.
- The agent records its own replies through the MCP server, since the
  portable `Stop` event does not carry them.
- Skills `honcho-memory` (the recall, respond, record loop) and
  `honcho-setup` (sign-in, workspace and peer choice, hook sign-in through the
  bundled `scripts/honcho.mjs`).
- On a self-hosted Honcho the hooks capture prompts and load memory, and the
  agent is told not to record replies through the bundled MCP server, which
  reaches Honcho cloud only.
- One `agent` peer for every client, workspace `agent-plugin`, one session per
  project.
