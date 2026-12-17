/**
 * Write Receipt Tests
 *
 * Endpoints covered:
 * - POST /v3/workspaces/:workspaceId/sessions/:sessionId/messages (receipt_id on each message)
 * - POST /v3/workspaces/:workspaceId/sessions/:sessionId/messages/upload (receipt_id on each message)
 * - GET /v3/workspaces/:workspaceId/sessions/:sessionId/receipts/:receiptId
 *
 * The test server runs no deriver, so a receipt with queued work stays
 * `pending`; `waitForReceipt` is exercised on its timeout path.
 */

import { afterAll, beforeAll, describe, expect, test } from 'bun:test'
import { type Honcho, NotFoundError } from '../src'
import { createTestClient, requireServer } from './setup'

describe('Write receipts', () => {
  let client: Honcho
  let cleanup: () => Promise<void>

  beforeAll(async () => {
    await requireServer()
    const setup = await createTestClient('receipts')
    client = setup.client
    cleanup = setup.cleanup
  })

  afterAll(async () => {
    await cleanup()
  })

  test('a write returns one receipt id shared by its messages', async () => {
    const session = await client.session('receipt-batch-session')
    const alice = await client.peer('receipt-alice')
    const bob = await client.peer('receipt-bob')
    await session.addPeers([alice, bob])

    const messages = await session.addMessages([
      alice.message('First'),
      bob.message('Second'),
      alice.message('Third'),
    ])

    const receiptId = messages[0].receiptId
    expect(typeof receiptId).toBe('string')
    expect(messages.map((m) => m.receiptId)).toEqual([
      receiptId,
      receiptId,
      receiptId,
    ])

    const next = await session.addMessages(alice.message('Fourth'))
    expect(typeof next[0].receiptId).toBe('string')
    expect(next[0].receiptId).not.toBe(receiptId)
  })

  test('messages read back carry no receipt id', async () => {
    const session = await client.session('receipt-read-session')
    const peer = await client.peer('receipt-reader')
    await session.addPeers([peer])

    const [written] = await session.addMessages(peer.message('Hello'))
    expect(written.receiptId).not.toBeNull()

    const read = await session.getMessage(written.id)
    expect(read.receiptId).toBeNull()
  })

  test('getReceipt lists the pending work of the write', async () => {
    const session = await client.session('receipt-get-session')
    const peer = await client.peer('receipt-getter')
    await session.addPeers([peer])

    const [message] = await session.addMessages(peer.message('Remember me'))
    const receiptId = message.receiptId as string

    const receipt = await session.getReceipt(receiptId)

    expect(receipt.id).toBe(receiptId)
    expect(Number.isNaN(new Date(receipt.createdAt).getTime())).toBe(false)
    expect(receipt.status).toBe('pending')
    expect(receipt.entries.length).toBeGreaterThan(0)
    const representation = receipt.entries.find(
      (e) => e.kind === 'representation'
    )
    expect(representation).toBeDefined()
    expect(representation?.observed).toBe(peer.id)
    for (const entry of receipt.entries) {
      expect(entry.status).toBe('pending')
      expect(entry.error).toBeNull()
      expect(entry.completedAt).toBeNull()
      expect(entry.erased).toBe(false)
    }
  })

  test('uploaded messages carry the receipt id too', async () => {
    const session = await client.session('receipt-upload-session')
    const peer = await client.peer('receipt-uploader')
    await session.addPeers([peer])

    const messages = await session.uploadFile(
      {
        filename: 'notes.txt',
        content: Buffer.from('Some uploaded notes.'),
        content_type: 'text/plain',
      },
      peer
    )

    expect(messages.length).toBeGreaterThan(0)
    const receiptId = messages[0].receiptId as string
    expect(typeof receiptId).toBe('string')
    for (const m of messages) expect(m.receiptId).toBe(receiptId)
    expect((await session.getReceipt(receiptId)).id).toBe(receiptId)
  })

  test('waitForReceipt returns the pending receipt when the timeout passes', async () => {
    const session = await client.session('receipt-wait-session')
    const peer = await client.peer('receipt-waiter')
    await session.addPeers([peer])

    const [message] = await session.addMessages(peer.message('Still queued'))

    const started = Date.now()
    const receipt = await session.waitForReceipt(message.receiptId as string, {
      timeout: 1,
    })

    expect(receipt.status).toBe('pending')
    expect(receipt.id).toBe(message.receiptId as string)
    const elapsed = Date.now() - started
    expect(elapsed).toBeGreaterThanOrEqual(900)
    expect(elapsed).toBeLessThan(5000)
  })

  test('an unknown receipt is a NotFoundError', async () => {
    const session = await client.session('receipt-missing-session')

    await expect(session.getReceipt('no-such-receipt')).rejects.toBeInstanceOf(
      NotFoundError
    )
    await expect(
      session.waitForReceipt('no-such-receipt', { timeout: 1 })
    ).rejects.toBeInstanceOf(NotFoundError)
  })

  test("another session's receipt is a NotFoundError", async () => {
    const session = await client.session('receipt-owner-session')
    const other = await client.session('receipt-other-session')
    const peer = await client.peer('receipt-owner')
    await session.addPeers([peer])

    const [message] = await session.addMessages(peer.message('Mine'))

    await expect(
      other.getReceipt(message.receiptId as string)
    ).rejects.toBeInstanceOf(NotFoundError)
  })
})
