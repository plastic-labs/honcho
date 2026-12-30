import { afterEach, beforeEach, expect, test } from 'bun:test'
import type { Message } from '@honcho-ai/sdk'
import { Client } from '@modelcontextprotocol/sdk/client/index.js'
import { InMemoryTransport } from '@modelcontextprotocol/sdk/inMemory.js'
import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js'
import { honchoClients } from '../config.js'
import { register, writeReceiptId } from './sessions.js'

const config = {
  apiKey: 'test-key',
  baseUrl: 'https://honcho.test',
  workspaceId: 'test-workspace',
}

const receipt = {
  id: 'r1',
  created_at: '2026-12-10T00:00:00Z',
  status: 'applied',
  entries: [
    {
      kind: 'representation',
      observer: 'bob',
      observed: 'alice',
      status: 'applied',
      error: null,
      completed_at: '2026-12-10T00:00:05Z',
      erased: false,
    },
  ],
}

const row = {
  metadata: {},
  configuration: {},
  created_at: '2026-12-10T00:00:00Z',
}

const requests: { method: string; path: string }[] = []
const originalFetch = globalThis.fetch
let receiptStatus: number
let messageReceiptId: string | null | undefined
let client: Client
let server: McpServer

beforeEach(async () => {
  requests.length = 0
  receiptStatus = 200
  messageReceiptId = 'r1'
  globalThis.fetch = async (input, init) => {
    const url = new URL(input instanceof Request ? input.url : String(input))
    requests.push({ method: init?.method ?? 'GET', path: url.pathname })
    if (url.pathname.includes('/receipts/')) {
      if (receiptStatus !== 200) {
        return Response.json(
          { detail: 'Receipt not found' },
          { status: receiptStatus }
        )
      }
      return Response.json(receipt)
    }
    if (url.pathname.endsWith('/messages')) {
      const body = JSON.parse(String(init?.body))
      return Response.json(
        body.messages.map(
          (m: { peer_id: string; content: string }, i: number) => ({
            ...row,
            id: `m${i}`,
            content: m.content,
            peer_id: m.peer_id,
            session_id: 's1',
            workspace_id: 'test-workspace',
            token_count: 1,
            receipt_id: messageReceiptId,
          })
        ),
        { status: 201 }
      )
    }
    return Response.json({ ...row, id: 'x' }) // get-or-create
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

const text = (result: unknown) =>
  (result as { content: { text: string }[] }).content[0].text
const payload = (result: unknown) => JSON.parse(text(result))

test('get_receipt reads the session receipt route', async () => {
  const result = await client.callTool({
    name: 'get_receipt',
    arguments: { session_id: 's1', receipt_id: 'r1' },
  })

  expect(payload(result)).toEqual(receipt)
  expect(requests).toEqual([
    {
      method: 'GET',
      path: '/v3/workspaces/test-workspace/sessions/s1/receipts/r1',
    },
  ])
})

test('get_receipt does not create the session', async () => {
  await client.callTool({
    name: 'get_receipt',
    arguments: { session_id: 's1', receipt_id: 'r1' },
  })

  expect(requests.some((r) => r.method === 'POST')).toBe(false)
})

test('get_receipt reports a missing receipt as an error', async () => {
  receiptStatus = 404

  const result = await client.callTool({
    name: 'get_receipt',
    arguments: { session_id: 's1', receipt_id: 'gone' },
  })

  expect((result as { isError?: boolean }).isError).toBe(true)
  expect(text(result)).toContain('Failed to get receipt gone')
})

test('get_receipt rejects ids that are not ids', async () => {
  for (const args of [
    { session_id: '../peers', receipt_id: 'r1' },
    { session_id: 's1', receipt_id: '../../peers/list' },
  ]) {
    const result = await client.callTool({
      name: 'get_receipt',
      arguments: args,
    })
    expect((result as { isError?: boolean }).isError).toBe(true)
  }
  expect(requests).toHaveLength(0)
})

const addTwoMessages = () =>
  client.callTool({
    name: 'add_messages_to_session',
    arguments: {
      session_id: 's1',
      messages: [
        { peer_id: 'alice', content: 'hi' },
        { peer_id: 'bob', content: 'hello' },
      ],
    },
  })

test('add_messages_to_session returns the receipt id of the write', async () => {
  const body = payload(await addTwoMessages())

  expect(body.result).toBe('Messages added to session successfully')
  expect(body.receipt_id).toBe('r1')
  expect(body.next).toContain('get_receipt')
})

test('add_messages_to_session returns a null receipt id from a server without receipts', async () => {
  messageReceiptId = undefined

  const body = payload(await addTwoMessages())

  expect(body.result).toBe('Messages added to session successfully')
  expect(body.receipt_id).toBeNull()
  expect('next' in body).toBe(false)
})

test('writeReceiptId reads the receipt id of a write', () => {
  const messages = [{ receiptId: 'r1' }, { receiptId: 'r1' }]
  expect(writeReceiptId(messages as unknown as Message[])).toBe('r1')
})

test('writeReceiptId is null without a receipt id', () => {
  expect(writeReceiptId([])).toBeNull()
  expect(writeReceiptId([{}] as unknown as Message[])).toBeNull()
  expect(
    writeReceiptId([{ receiptId: null }] as unknown as Message[])
  ).toBeNull()
})
