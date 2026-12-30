/**
 * `dryRun` on deletes, against a mocked HTTP client: the request it sends, the
 * snake_case to camelCase mapping, and a server too old to know it.
 */

import { describe, expect, test } from 'bun:test'
import { Session } from '../src'
import type { HonchoHTTPClient } from '../src/http/client'

const preview = {
  dry_run: true,
  target: { type: 'session', id: 's1' },
  would_delete: {
    sessions: 1,
    messages: 2,
    conclusions: { total: 3, direct: 2, derived: 1, by_level: { explicit: 3 } },
    peer_cards: 2,
  },
}

const spec = (...names: string[]) => ({
  paths: {
    '/v3/workspaces/{workspace_id}': {
      delete: { parameters: names.map((name) => ({ name })) },
    },
  },
})

function recording(
  answer: unknown,
  openapi: unknown = spec('dry_run'),
  baseURL = 'http://honcho.test'
) {
  const calls: { method: string; path: string; query?: unknown }[] = []
  const http = {
    baseURL,
    get: async (path: string) => {
      calls.push({ method: 'GET', path })
      return openapi
    },
    delete: async (path: string, options?: { query?: unknown }) => {
      calls.push({ method: 'DELETE', path, query: options?.query })
      return answer
    },
  } as unknown as HonchoHTTPClient
  return { http, calls }
}

describe('dryRun', () => {
  test('returns the counts and sends only the dry run', async () => {
    const { http, calls } = recording(preview)
    const result = await new Session('s1', 'ws', http).delete({ dryRun: true })
    expect(result).toEqual({
      target: { type: 'session', id: 's1' },
      wouldDelete: {
        sessions: 1,
        messages: 2,
        conclusions: {
          total: 3,
          direct: 2,
          derived: 1,
          byLevel: { explicit: 3 },
        },
        peerCards: 2,
      },
    })
    expect(calls).toEqual([
      { method: 'GET', path: '/openapi.json' },
      {
        method: 'DELETE',
        path: '/v3/workspaces/ws/sessions/s1',
        query: { dry_run: true },
      },
    ])
  })

  test('says so when the server deleted instead', async () => {
    const { http } = recording({ message: 'Session deleted successfully' })
    await expect(
      new Session('s1', 'ws', http).delete({ dryRun: true })
    ).rejects.toThrow('performed the delete')
  })

  test('sends no delete to a server without dry_run', async () => {
    for (const openapi of [spec('workspace_id'), {}, null]) {
      const { http, calls } = recording(preview, openapi)
      await expect(
        new Session('s1', 'ws', http).delete({ dryRun: true })
      ).rejects.toThrow('Nothing was deleted')
      expect(calls.map((call) => call.method)).toEqual(['GET'])
    }
  })

  test('does not ask hosted Honcho', async () => {
    const { http, calls } = recording(
      preview,
      undefined,
      'https://api.honcho.dev'
    )
    await new Session('s1', 'ws', http).delete({ dryRun: true })
    expect(calls.map((call) => call.method)).toEqual(['DELETE'])
  })

  test('without dryRun, deletes', async () => {
    const { http, calls } = recording(undefined)
    const session = new Session('s1', 'ws', http)
    await session.delete()
    await session.delete({ dryRun: false })
    expect(calls.map((call) => call.query)).toEqual([undefined, undefined])
  })
})
