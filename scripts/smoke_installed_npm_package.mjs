// Checks an installed npm package from inside a consumer project.
// check_clean_npm_install.py copies this file there and runs it.
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { createServer } from 'node:http'
import { createRequire } from 'node:module'
import { createInterface } from 'node:readline'

const require = createRequire(import.meta.url)

const checks = {
  async sdk() {
    const { Honcho } = await import('@honcho-ai/sdk')
    assert.equal(require('@honcho-ai/sdk').Honcho, Honcho)
    const server = createServer((request, response) => {
      assert.equal(request.headers.authorization, 'Bearer install-smoke')
      const body = request.url.includes('/peers/list')
        ? { items: [{ id: 'alice' }], total: 1, page: 1, size: 50, pages: 1 }
        : { id: 'smoke', metadata: {}, configuration: {} }
      response.setHeader('content-type', 'application/json')
      response.end(JSON.stringify(body))
    }).listen(0, '127.0.0.1')
    await once(server, 'listening')
    const honcho = new Honcho({
      apiKey: 'install-smoke',
      baseURL: `http://127.0.0.1:${server.address().port}`,
      workspaceId: 'smoke',
    })
    const peers = await honcho.peers()
    assert.equal(peers.items[0].id, 'alice')
    server.closeAllConnections()
    server.close()
  },

  async 'harness-plugin-core'() {
    const core = await import('@honcho-ai/harness-plugin-core')
    assert.equal(
      core.hostHeaderValue({
        host: 'test',
        hostVersion: '1.0.0',
        platform: 'linux',
      }),
      'test/1.0.0 (linux)'
    )
  },

  async 'kilo-honcho'() {
    const { default: plugin } = await import('@honcho-ai/kilo-honcho/server')
    assert.equal(plugin.id, '@honcho-ai/kilo-honcho')
    assert.equal(typeof plugin.server, 'function')
    assert.ok(await import('@honcho-ai/kilo-honcho'))
  },

  async 'kilo-honcho-tui'() {
    const { default: plugin } = await import('@honcho-ai/kilo-honcho/tui')
    assert.equal(typeof plugin.tui, 'function')
  },

  async mcp() {
    const cwd = 'node_modules/honcho-mcp'
    // The hosted Worker's entry point can't run here, so check that it bundles.
    const bundle = spawn(
      'bun',
      [
        'build',
        'src/index.ts',
        '--target',
        'node',
        '--external',
        'cloudflare:*',
        '--outdir',
        'bundle',
      ],
      { cwd, stdio: ['ignore', 'ignore', 'inherit'] }
    )
    assert.equal((await once(bundle, 'exit'))[0], 0)

    const server = spawn('bun', ['src/stdio.ts'], {
      cwd,
      env: {
        ...process.env,
        HONCHO_API_KEY: 'install-smoke',
        HONCHO_API_URL: 'http://127.0.0.1:9',
      },
      stdio: ['pipe', 'pipe', 'inherit'],
    })
    const lines = createInterface({ input: server.stdout })[
      Symbol.asyncIterator
    ]()
    const send = (message) =>
      server.stdin.write(`${JSON.stringify({ jsonrpc: '2.0', ...message })}\n`)
    const reply = async () => {
      const { value, done } = await lines.next()
      assert.ok(!done, 'the MCP server exited before it replied')
      return JSON.parse(value).result
    }
    send({
      id: 1,
      method: 'initialize',
      params: {
        protocolVersion: '2025-03-26',
        capabilities: {},
        clientInfo: { name: 'install-smoke', version: '1' },
      },
    })
    // instructions.md is a packaged asset.
    assert.match((await reply()).instructions, /Honcho/)
    send({ method: 'notifications/initialized' })
    send({ id: 2, method: 'tools/list' })
    assert.ok((await reply()).tools.some((tool) => tool.name === 'chat'))
    server.kill()
  },
}

await checks[process.argv[2]]()
