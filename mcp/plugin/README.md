# Honcho plugin (ChatGPT, Codex, dots)

The package we submit to OpenAI's plugin directory. One listing covers ChatGPT, Codex and dots.
It is an [Agent Plugins](https://agent-plugins.org) package: `plugin.json` holds the listing and
review fields, and `mcp.json` points at the hosted server, `https://mcp.honcho.dev`. OpenAI
requires the OAuth endpoints in `mcp.json` even though the server publishes them, so keep them in
step with `https://api.honcho.dev/.well-known/oauth-authorization-server`. `baseScopes` asks for
`read` and `write`, because the tools that save memory need `write`. The package holds no
credentials.

Coding agents that support hooks use [`integrations/agent-plugin`](../../integrations/agent-plugin/)
instead. OpenAI's directory accepts neither hooks nor custom headers, so that package can't be
submitted there.

It lives here, not at the repo root, so the honcho repo itself never reads as a plugin and
contributors don't pick up a project MCP config.

## Submitting a new version

1. Bump `version` and update `publication.release_notes` in `plugin.json`. Tool
   changes on the server don't need this: OpenAI rescans the server and picks them up on its own.
2. Zip the folder contents: `cd mcp/plugin && zip -r /tmp/honcho-plugin.zip . -x README.md`.
3. Upload the ZIP in the OpenAI plugin dashboard and fix any automated findings.

The reviewer test-account credentials never go in the package; enter them in the dashboard's
secure form. OpenAI also requires `review.demo_recording_url`: add it once the walkthrough video
is recorded. The review test cases run against the `claude-review` test workspace. The Worker
serves domain verification at `/.well-known/openai-apps-challenge` from the
`OPENAI_APPS_CHALLENGE` secret (`wrangler secret put OPENAI_APPS_CHALLENGE --env production`).
