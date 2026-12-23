import { afterEach, beforeEach, expect, test } from 'bun:test'
import { Client } from '@modelcontextprotocol/sdk/client/index.js'
import { InMemoryTransport } from '@modelcontextprotocol/sdk/inMemory.js'
import type { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js'
import { honchoClients } from './config.js'
import { createServer } from './server.js'

const config = {
  apiKey: 'test-key',
  baseUrl: 'https://honcho.test',
  workspaceId: 'ws',
}

/** The get-or-create routes. A read-only OAuth token gets a 403 on each. */
const CREATES = /^POST \/v3\/workspaces(\/[^/]+\/(peers|sessions|scopes))?$/

const requests: string[] = []
const originalFetch = globalThis.fetch
let respond: (path: string) => Response
let client: Client
let server: McpServer

beforeEach(async () => {
  requests.length = 0
  respond = () =>
    Response.json({
      content: '',
      representation: '',
      items: [{ id: 'x', metadata: { a: 1 } }],
    })
  globalThis.fetch = async (input, init) => {
    const { pathname } = new URL(String(input))
    requests.push(`${init?.method ?? 'GET'} ${pathname}`)
    return respond(pathname)
  }
  server = createServer({ config, ...honchoClients(config) })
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

async function getMetadata(args: Record<string, string>) {
  const result = (await client.callTool({
    name: 'get_metadata',
    arguments: args,
  })) as { content: { text: string }[]; isError?: boolean }
  return { text: result.content[0].text, isError: result.isError ?? false }
}

test('no read-only tool calls a get-or-create route', async () => {
  const { tools } = await client.listTools()
  const readOnly = tools.filter((t) => t.annotations?.readOnlyHint)
  expect(readOnly.length).toBeGreaterThan(0)

  for (const { name, inputSchema } of readOnly) {
    const properties = (inputSchema.properties ?? {}) as Record<
      string,
      { type?: string }
    >
    const required = Object.fromEntries(
      (inputSchema.required ?? []).map((key) => [
        key,
        properties[key].type === 'array' ? ['x'] : 'x',
      ])
    )
    // peer_id and session_id are optional on some tools and pick the route.
    const optional = ['peer_id', 'session_id'].filter((key) => properties[key])
    for (const extra of [{}, ...optional.map((key) => ({ [key]: 'x' }))]) {
      requests.length = 0
      await client.callTool({ name, arguments: { ...required, ...extra } })
      expect({ name, reached: requests.length > 0 }).toEqual({
        name,
        reached: true,
      })
      expect({
        name,
        creates: requests.filter((r) => CREATES.test(r)),
      }).toEqual({ name, creates: [] })
    }
  }
})

test('get_metadata reads each resource from its list', async () => {
  for (const args of [{}, { peer_id: 'x' }, { session_id: 'x' }]) {
    expect(await getMetadata(args)).toEqual({ text: '{"a":1}', isError: false })
  }
  expect(requests).toEqual([
    'POST /v3/workspaces/list',
    'POST /v3/workspaces/ws/peers/list',
    'POST /v3/workspaces/ws/sessions/list',
  ])
})

test('get_metadata reports a missing peer instead of creating it', async () => {
  respond = () => Response.json({ items: [] })
  expect(await getMetadata({ peer_id: 'typo' })).toEqual({
    text: 'Failed to get metadata: Peer typo not found',
    isError: true,
  })
})

test('get_metadata does not create a session with a key that may not list', async () => {
  respond = () => Response.json({ detail: 'not permitted' }, { status: 401 })
  expect((await getMetadata({ session_id: 'typo' })).isError).toBe(true)
  expect(requests.filter((r) => CREATES.test(r))).toEqual([])
})

test('get_metadata still works with a key that may not list', async () => {
  respond = (path) =>
    path.endsWith('/list')
      ? Response.json({ detail: 'not permitted' }, { status: 401 })
      : Response.json({ id: 'x', metadata: { own: true } })
  for (const args of [{}, { peer_id: 'x' }, { session_id: 'x' }]) {
    expect(await getMetadata(args)).toEqual({
      text: '{"own":true}',
      isError: false,
    })
  }
})
