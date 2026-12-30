/**
 * Write Receipt Unit Tests
 *
 * `getReceipt()` and `waitForReceipt()` against a mocked HTTP client: the
 * path, the snake_case to camelCase mapping, and the polling and timeout rules.
 */

import { describe, expect, test } from 'bun:test'
import { Message, NotFoundError } from '../src'
import type { HonchoHTTPClient } from '../src/http/client'
import { Session } from '../src/session'
import type { MessageResponse, WriteReceiptResponse } from '../src/types/api'

function receiptResponse(
  status: WriteReceiptResponse['status']
): WriteReceiptResponse {
  return {
    id: 'r1',
    created_at: '2026-12-10T00:00:00Z',
    status,
    entries: [
      {
        kind: 'representation',
        observer: 'bob',
        observed: 'alice',
        status: status === 'pending' ? 'pending' : 'applied',
        error: null,
        completed_at: status === 'pending' ? null : '2026-12-10T00:00:05Z',
        erased: false,
      },
      { kind: 'summary_short', status: 'pending', erased: false },
    ],
  }
}

/** A session whose GETs answer with `statuses` in turn, recording each call. */
function sessionAnswering(
  statuses: (WriteReceiptResponse['status'] | Error)[]
) {
  const calls: { path: string; at: number }[] = []
  const http = {
    get: async (path: string) => {
      calls.push({ path, at: Date.now() })
      const next = statuses.length > 1 ? statuses.shift() : statuses[0]
      if (next instanceof Error) throw next
      return receiptResponse(next as WriteReceiptResponse['status'])
    },
  } as unknown as HonchoHTTPClient
  const session = new Session('s1', 'ws', http)
  return { session, calls }
}

describe('Message.receiptId', () => {
  const base: MessageResponse = {
    id: 'm1',
    content: 'hi',
    peer_id: 'alice',
    session_id: 's1',
    workspace_id: 'ws',
    metadata: {},
    created_at: '2026-12-10T00:00:00Z',
    token_count: 1,
  }

  test('maps receipt_id', () => {
    const message = Message.fromApiResponse({ ...base, receipt_id: 'r1' })
    expect(message.receiptId).toBe('r1')
  })

  test('is null when the server sends null or nothing', () => {
    expect(
      Message.fromApiResponse({ ...base, receipt_id: null }).receiptId
    ).toBeNull()
    expect(Message.fromApiResponse(base).receiptId).toBeNull()
  })
})

describe('getReceipt', () => {
  test('reads the session receipt route and maps it to camelCase', async () => {
    const { session, calls } = sessionAnswering(['applied'])

    const receipt = await session.getReceipt('r1')

    expect(calls.map((c) => c.path)).toEqual([
      '/v3/workspaces/ws/sessions/s1/receipts/r1',
    ])
    expect(receipt).toEqual({
      id: 'r1',
      createdAt: '2026-12-10T00:00:00Z',
      status: 'applied',
      entries: [
        {
          kind: 'representation',
          observer: 'bob',
          observed: 'alice',
          status: 'applied',
          error: null,
          completedAt: '2026-12-10T00:00:05Z',
          erased: false,
        },
        {
          kind: 'summary_short',
          observer: null,
          observed: null,
          status: 'pending',
          error: null,
          completedAt: null,
          erased: false,
        },
      ],
    })
  })
})

describe('waitForReceipt', () => {
  test('returns at once when the receipt is not pending', async () => {
    const { session, calls } = sessionAnswering(['failed'])

    const receipt = await session.waitForReceipt('r1')

    expect(receipt.status).toBe('failed')
    expect(calls).toHaveLength(1)
  })

  test('polls with doubling gaps until the receipt leaves pending', async () => {
    const { session, calls } = sessionAnswering([
      'pending',
      'pending',
      'applied',
    ])

    const receipt = await session.waitForReceipt('r1', { timeout: 10 })

    expect(receipt.status).toBe('applied')
    expect(calls).toHaveLength(3)
    const gaps = [calls[1].at - calls[0].at, calls[2].at - calls[1].at]
    expect(gaps[0]).toBeGreaterThanOrEqual(450)
    expect(gaps[0]).toBeLessThan(900)
    expect(gaps[1]).toBeGreaterThanOrEqual(950)
    expect(gaps[1]).toBeLessThan(1500)
  })

  test('returns the last pending receipt on timeout without throwing', async () => {
    const { session, calls } = sessionAnswering(['pending'])

    const started = Date.now()
    const receipt = await session.waitForReceipt('r1', { timeout: 0.8 })
    const elapsed = Date.now() - started

    expect(receipt.status).toBe('pending')
    // Polls at 0 and 0.5 s, then sleeps only the 0.3 s left before the last.
    expect(calls.length).toBeGreaterThanOrEqual(3)
    expect(elapsed).toBeGreaterThanOrEqual(750)
    expect(elapsed).toBeLessThan(1300)
  })

  test('a zero timeout reads the receipt once', async () => {
    const { session, calls } = sessionAnswering(['pending'])

    const receipt = await session.waitForReceipt('r1', { timeout: 0 })

    expect(receipt.status).toBe('pending')
    expect(calls).toHaveLength(1)
  })

  test('errors from getReceipt propagate', async () => {
    const { session, calls } = sessionAnswering([
      'pending',
      new NotFoundError('Receipt not found'),
    ])

    await expect(
      session.waitForReceipt('r1', { timeout: 10 })
    ).rejects.toBeInstanceOf(NotFoundError)
    expect(calls).toHaveLength(2)
  })
})
