import { afterEach, beforeEach, expect, test } from 'bun:test'
import { Client } from '@modelcontextprotocol/sdk/client/index.js'
import { InMemoryTransport } from '@modelcontextprotocol/sdk/inMemory.js'
import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js'
import { honchoClients } from './config.js'
import { register as registerConclusions } from './tools/conclusions.js'
import { register as registerSessions } from './tools/sessions.js'

const would_delete = {
  sessions: 1,
  messages: 2,
  conclusions: { total: 3, direct: 2, derived: 1, by_level: { explicit: 3 } },
}
const row = {
  id: 'x',
  metadata: {},
  configuration: {},
  created_at: '2026-12-10T00:00:00Z',
}
const calls = [
  {
    name: 'delete_session',
    arguments: { session_id: 's1' },
    path: '/v3/workspaces/ws/sessions/s1',
  },
  {
    name: 'delete_conclusion',
    arguments: { peer_id: 'a', target_peer_id: 'b', conclusion_id: 'c1' },
    path: '/v3/workspaces/ws/conclusions/c1',
  },
]

const originalFetch = globalThis.fetch
let requests: string[]
let parameters: string[]
let ignoresDryRun: boolean
let client: Client
let server: McpServer

async function connect(baseUrl: string) {
  const config = { apiKey: 'test-key', baseUrl, workspaceId: 'ws' }
  server = new McpServer({ name: 'test', version: '1.0.0' })
  const context = { config, ...honchoClients(config) }
  registerSessions(server, context)
  registerConclusions(server, context)
  client = new Client({ name: 'test', version: '1.0.0' })
  const [clientTransport, serverTransport] =
    InMemoryTransport.createLinkedPair()
  await server.connect(serverTransport)
  await client.connect(clientTransport)
}

beforeEach(async () => {
  requests = []
  parameters = ['dry_run']
  ignoresDryRun = false
  globalThis.fetch = (async (input: unknown, init?: RequestInit) => {
    const url = new URL(input instanceof Request ? input.url : String(input))
    const method = init?.method ?? 'GET'
    requests.push(`${method} ${url.pathname}${url.search}`)
    if (url.pathname === '/openapi.json') {
      return Response.json({
        paths: {
          '/v3/workspaces/{workspace_id}': {
            delete: { parameters: parameters.map((name) => ({ name })) },
          },
        },
      })
    }
    if (method !== 'DELETE') return Response.json(row)
    return url.searchParams.has('dry_run') && !ignoresDryRun
      ? Response.json({ dry_run: true, would_delete })
      : new Response(null, { status: 204 })
  }) as typeof fetch
  await connect('https://honcho.test')
})

afterEach(async () => {
  globalThis.fetch = originalFetch
  await client.close()
  await server.close()
})

const text = (result: unknown) =>
  (result as { content: { text: string }[] }).content[0].text

for (const { name, arguments: args, path } of calls) {
  test(`${name} without confirm only counts`, async () => {
    const result = await client.callTool({ name, arguments: args })
    const body = JSON.parse(text(result))
    expect(body.deleted).toBe(false)
    expect(body.would_delete).toEqual(would_delete)
    expect(requests).toEqual([
      'GET /openapi.json',
      `DELETE ${path}?dry_run=true`,
    ])
  })

  test(`${name} without confirm sends nothing to an older server`, async () => {
    parameters = ['workspace_id']
    const result = await client.callTool({ name, arguments: args })
    expect(text(result)).toContain('Nothing was deleted')
    expect(requests).toEqual(['GET /openapi.json'])
  })

  test(`${name} says so when a server deletes on a dry run`, async () => {
    ignoresDryRun = true
    const result = await client.callTool({ name, arguments: args })
    expect(result.isError).toBe(true)
    expect(text(result)).toContain('performed the delete')
  })

  test(`${name} with confirm deletes`, async () => {
    await client.callTool({ name, arguments: { ...args, confirm: true } })
    expect(requests).toContain(`DELETE ${path}`)
    expect(requests.some((request) => request.includes('dry_run'))).toBe(false)
  })
}

test('hosted Honcho is not asked whether it supports dry_run', async () => {
  await client.close()
  await server.close()
  await connect('https://api.honcho.dev')
  await client.callTool(calls[0])
  expect(requests).toEqual([`DELETE ${calls[0].path}?dry_run=true`])
})
