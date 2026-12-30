import { afterEach, beforeEach, expect, test } from 'bun:test'
import { Client } from '@modelcontextprotocol/sdk/client/index.js'
import { InMemoryTransport } from '@modelcontextprotocol/sdk/inMemory.js'
import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js'
import { honchoClients } from '../config.js'
import { register } from './workspace.js'

const config = {
  apiKey: 'test-key',
  baseUrl: 'https://honcho.test',
  workspaceId: 'test-workspace',
}

const outline = {
  content:
    'Workspace test-workspace\n\nPeers (recent)\n- alice | 2 sessions | 1h ago',
  totals: { peers: 1, sessions: 0, scopes: 0 },
  peers: [
    { id: 'alice', session_count: 2, last_message_at: '2026-12-10T00:00:00Z' },
  ],
  scopes: [],
  sessions: [],
}

const requests: string[] = []
const originalFetch = globalThis.fetch
let respond: () => Response
let client: Client
let server: McpServer

beforeEach(async () => {
  requests.length = 0
  respond = () => Response.json(outline)
  globalThis.fetch = async (input, init) => {
    const url = new URL(input instanceof Request ? input.url : String(input))
    requests.push(`${init?.method ?? 'GET'} ${url.pathname}${url.search}`)
    return respond()
  }
  server = new McpServer({ name: 'test', version: '1.0.0' })
  register(server, { config, ...honchoClients(config) })
  client = new Client({ name: 'test', version: '1.0.0' })
  const [clientTransport, serverTransport] =
    InMemoryTransport.createLinkedPair()
  await server.connect(serverTransport)
  await client.connect(clientTransport)
})

afterEach(async () => {
  globalThis.fetch = originalFetch
  await client.close()
  await server.close()
})

async function getOutline(workspace_id?: string) {
  const result = (await client.callTool({
    name: 'get_workspace_outline',
    arguments: { workspace_id },
  })) as { content: { text: string }[]; isError?: boolean }
  return { text: result.content[0].text, isError: result.isError ?? false }
}

test('get_workspace_outline returns the text alone', async () => {
  expect(await getOutline()).toEqual({ text: outline.content, isError: false })
  await getOutline('other')
  // reads only: neither workspace is created
  expect(requests).toEqual([
    'GET /v3/workspaces/test-workspace/outline',
    'GET /v3/workspaces/other/outline',
  ])
})

test('get_workspace_outline tells an old server from a missing workspace', async () => {
  respond = () => Response.json({ detail: 'Not Found' }, { status: 404 })
  const old = await getOutline()
  expect(old.isError).toBe(true)
  expect(old.text).toContain('Upgrade')

  respond = () =>
    Response.json(
      { detail: 'Workspace test-workspace not found' },
      { status: 404 }
    )
  const missing = await getOutline()
  expect(missing.isError).toBe(true)
  expect(missing.text).toBe(
    'Failed to get workspace outline: Workspace test-workspace not found'
  )
})
