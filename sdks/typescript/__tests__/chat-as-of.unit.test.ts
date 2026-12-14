/**
 * Chat `asOf` Unit Tests
 *
 * Pins the wire shape of the chat `as_of` field on peer and workspace chat,
 * streaming and not, against a mocked HTTP client so no server is needed.
 */

import { describe, expect, test } from 'bun:test'
import { ZodError } from 'zod'
import { Honcho } from '../src'
import type { HonchoHTTPClient } from '../src/http/client'
import { Peer } from '../src/peer'

const AS_OF = new Date('2025-03-14T09:30:00.000Z')

/** The body as it goes over the wire: keys with undefined values are dropped. */
function wire(
  body: Record<string, unknown> | undefined
): Record<string, unknown> {
  return JSON.parse(JSON.stringify(body ?? {}))
}

function sseResponse(): Response {
  const frame = `data: ${JSON.stringify({ delta: { content: 'ok' }, done: false })}\n\n`
  return new Response(`${frame}data: {"done": true}\n\n`, {
    status: 200,
    headers: { 'Content-Type': 'text/event-stream' },
  })
}

/** An HTTP client that records the body of every chat request it is sent. */
function capturingHttp(): {
  http: HonchoHTTPClient
  bodies: Record<string, unknown>[]
} {
  const bodies: Record<string, unknown>[] = []
  const http = {
    post: async (
      _path: string,
      options?: { body?: Record<string, unknown> }
    ) => {
      bodies.push(wire(options?.body))
      return { content: 'ok' }
    },
    stream: async (
      _method: string,
      _path: string,
      options?: { body?: Record<string, unknown> }
    ) => {
      bodies.push(wire(options?.body))
      return sseResponse()
    },
  } as unknown as HonchoHTTPClient
  return { http, bodies }
}

function honchoWith(http: HonchoHTTPClient): Honcho {
  const honcho = new Honcho({ apiKey: 'test', workspaceId: 'ws' })
  ;(honcho as unknown as { _http: HonchoHTTPClient })._http = http
  ;(
    honcho as unknown as { _ensureWorkspace: () => Promise<void> }
  )._ensureWorkspace = async () => undefined
  return honcho
}

describe('peer chat asOf', () => {
  test('a Date is sent as its ISO string', async () => {
    const { http, bodies } = capturingHttp()
    await new Peer('alice', 'ws', http).chat('q', { asOf: AS_OF })
    expect(bodies[0].as_of).toBe('2025-03-14T09:30:00.000Z')
  })

  test('a string is sent as given', async () => {
    const { http, bodies } = capturingHttp()
    await new Peer('alice', 'ws', http).chat('q', {
      asOf: '2025-03-14T09:30:00',
    })
    expect(bodies[0].as_of).toBe('2025-03-14T09:30:00')
  })

  test('omitted, the body carries no as_of', async () => {
    const { http, bodies } = capturingHttp()
    await new Peer('alice', 'ws', http).chat('q')
    expect(bodies[0]).not.toHaveProperty('as_of')
  })

  test('streaming sends it too, and omits it when unset', async () => {
    const { http, bodies } = capturingHttp()
    const peer = new Peer('alice', 'ws', http)
    await peer.chatStream('q', { asOf: AS_OF })
    await peer.chatStream('q')
    expect(bodies[0].as_of).toBe('2025-03-14T09:30:00.000Z')
    expect(bodies[0].stream).toBe(true)
    expect(bodies[1]).not.toHaveProperty('as_of')
  })

  test('a value that is neither a Date nor a string is rejected', async () => {
    const { http, bodies } = capturingHttp()
    await expect(
      new Peer('alice', 'ws', http).chat('q', {
        asOf: 12 as unknown as string,
      })
    ).rejects.toBeInstanceOf(ZodError)
    expect(bodies).toEqual([])
  })
})

describe('workspace chat asOf', () => {
  test('a Date is sent as its ISO string, a string as given', async () => {
    const { http, bodies } = capturingHttp()
    const honcho = honchoWith(http)
    await honcho.chat('q', { asOf: AS_OF })
    await honcho.chat('q', { asOf: '2025-03-14' })
    expect(bodies[0].as_of).toBe('2025-03-14T09:30:00.000Z')
    expect(bodies[1].as_of).toBe('2025-03-14')
  })

  test('omitted, the body carries no as_of', async () => {
    const { http, bodies } = capturingHttp()
    await honchoWith(http).chat('q')
    expect(bodies[0]).not.toHaveProperty('as_of')
  })

  test('streaming sends it too, and omits it when unset', async () => {
    const { http, bodies } = capturingHttp()
    const honcho = honchoWith(http)
    await honcho.chatStream('q', { asOf: AS_OF })
    await honcho.chatStream('q')
    expect(bodies[0].as_of).toBe('2025-03-14T09:30:00.000Z')
    expect(bodies[0].stream).toBe(true)
    expect(bodies[1]).not.toHaveProperty('as_of')
  })
})
