/**
 * Messages Tests
 *
 * Tests for Message operations.
 *
 * Endpoints covered:
 * - POST /v3/workspaces/:workspaceId/sessions/:sessionId/messages (create messages - batch)
 * - POST /v3/workspaces/:workspaceId/sessions/:sessionId/messages/list (list messages)
 * - GET /v3/workspaces/:workspaceId/sessions/:sessionId/messages/:messageId (get single message)
 * - PUT /v3/workspaces/:workspaceId/sessions/:sessionId/messages/:messageId (update message)
 * - POST /v3/workspaces/:workspaceId/sessions/:sessionId/messages/upload (file upload)
 */

import { afterAll, beforeAll, describe, expect, test } from 'bun:test'
import type { Honcho } from '../src'
import { assertMessageShape, collectAll } from './helpers'
import { createTestClient, requireServer } from './setup'

describe('Messages', () => {
  let client: Honcho
  let cleanup: () => Promise<void>

  beforeAll(async () => {
    await requireServer()
    const setup = await createTestClient('messages')
    client = setup.client
    cleanup = setup.cleanup
  })

  afterAll(async () => {
    await cleanup()
  })

  // ===========================================================================
  // Message Creation (POST /messages)
  // ===========================================================================

  describe('POST /messages (create)', () => {
    test('creates single message', async () => {
      const session = await client.session('single-msg-session', {
        metadata: {},
      })
      const peer = await client.peer('single-msg-peer')
      await session.addPeers([peer.id])

      const messages = await session.addMessages(peer.message('Hello world'))

      expect(messages.length).toBe(1)
      assertMessageShape(messages[0])
      expect(messages[0].content).toBe('Hello world')
      expect(messages[0].peerId).toBe(peer.id)
      expect(messages[0].sessionId).toBe(session.id)
    })

    test('creates batch of messages', async () => {
      const session = await client.session('batch-msg-session', {
        metadata: {},
      })
      const peer = await client.peer('batch-msg-peer')
      await session.addPeers([peer.id])

      const messages = await session.addMessages([
        peer.message('First'),
        peer.message('Second'),
        peer.message('Third'),
      ])

      expect(messages.length).toBe(3)
      expect(messages[0].content).toBe('First')
      expect(messages[1].content).toBe('Second')
      expect(messages[2].content).toBe('Third')
    })

    test('message with metadata', async () => {
      const session = await client.session('meta-msg-session', { metadata: {} })
      const peer = await client.peer('meta-msg-peer')
      await session.addPeers([peer.id])

      const messages = await session.addMessages(
        peer.message('With metadata', { metadata: { key: 'value', count: 42 } })
      )

      expect(messages[0].metadata).toEqual({ key: 'value', count: 42 })
    })

    test('message with configuration', async () => {
      const session = await client.session('config-msg-session', {
        metadata: {},
      })
      const peer = await client.peer('config-msg-peer')
      await session.addPeers([peer.id])

      const messages = await session.addMessages(
        peer.message('With config', {
          configuration: { reasoning: { enabled: true } },
        })
      )

      expect(messages[0]).toBeDefined()
      // Configuration is used server-side, may not be returned
    })

    test('message with custom createdAt', async () => {
      const session = await client.session('timestamp-msg-session', {
        metadata: {},
      })
      const peer = await client.peer('timestamp-msg-peer')
      await session.addPeers([peer.id])

      const customDate = new Date('2024-01-15T10:30:00Z')
      const messages = await session.addMessages(
        peer.message('Custom timestamp', { createdAt: customDate })
      )

      // Server should use our timestamp
      expect(new Date(messages[0].createdAt).toISOString()).toBe(
        customDate.toISOString()
      )
    })

    test('messages from multiple peers', async () => {
      const session = await client.session('multi-peer-msg-session', {
        metadata: {},
      })
      const alice = await client.peer('alice')
      const bob = await client.peer('bob')
      await session.addPeers([alice.id, bob.id])

      const messages = await session.addMessages([
        alice.message('Hello from Alice'),
        bob.message('Hello from Bob'),
        alice.message('Nice to meet you'),
      ])

      expect(messages[0].peerId).toBe(alice.id)
      expect(messages[1].peerId).toBe(bob.id)
      expect(messages[2].peerId).toBe(alice.id)
    })

    test('batch up to 100 messages', async () => {
      const session = await client.session('large-batch-session', {
        metadata: {},
      })
      const peer = await client.peer('large-batch-peer')
      await session.addPeers([peer.id])

      const batch = Array.from({ length: 50 }, (_, i) =>
        peer.message(`Message ${i + 1}`)
      )

      const messages = await session.addMessages(batch)

      expect(messages.length).toBe(50)
      expect(messages[0].content).toBe('Message 1')
      expect(messages[49].content).toBe('Message 50')
    })

    test('tokenCount is calculated', async () => {
      const session = await client.session('token-count-session', {
        metadata: {},
      })
      const peer = await client.peer('token-count-peer')
      await session.addPeers([peer.id])

      const messages = await session.addMessages(
        peer.message('This is a test message with several words')
      )

      expect(messages[0].tokenCount).toBeGreaterThan(0)
    })
  })

  // ===========================================================================
  // Message Listing (POST /messages/list)
  // ===========================================================================

  describe('POST /messages/list', () => {
    test('returns paginated list', async () => {
      const session = await client.session('list-msg-session', { metadata: {} })
      const peer = await client.peer('list-msg-peer')
      await session.addPeers([peer.id])
      await session.addMessages([
        peer.message('One'),
        peer.message('Two'),
        peer.message('Three'),
      ])

      const page = await session.messages()

      expect(page.items.length).toBe(3)
      expect(page.page).toBe(1)
      expect(page.total).toBe(3)
    })

    test('pagination works', async () => {
      const session = await client.session('paginate-msg-session', {
        metadata: {},
      })
      const peer = await client.peer('paginate-msg-peer')
      await session.addPeers([peer.id])

      // Create 15 messages
      const batch = Array.from({ length: 15 }, (_, i) =>
        peer.message(`Msg ${i + 1}`)
      )
      await session.addMessages(batch)

      // Get first page with small size
      const page = await session.messages()

      expect(page.total).toBe(15)
    })

    test('Page is async iterable', async () => {
      const session = await client.session('iter-msg-session', { metadata: {} })
      const peer = await client.peer('iter-msg-peer')
      await session.addPeers([peer.id])
      await session.addMessages([
        peer.message('A'),
        peer.message('B'),
        peer.message('C'),
      ])

      const page = await session.messages()
      const contents = await collectAll(page)

      expect(contents.map((m) => m.content)).toContain('A')
      expect(contents.map((m) => m.content)).toContain('B')
      expect(contents.map((m) => m.content)).toContain('C')
    })

    test('filter by peer', async () => {
      const session = await client.session('filter-peer-msg-session', {
        metadata: {},
      })
      const alice = await client.peer('filter-alice')
      const bob = await client.peer('filter-bob')
      await session.addPeers([alice.id, bob.id])
      await session.addMessages([
        alice.message('From Alice'),
        bob.message('From Bob'),
      ])

      const page = await session.messages({ filters: { peer_id: alice.id } })

      expect(page.items.length).toBe(1)
      expect(page.items[0].peerId).toBe(alice.id)
    })

    test('filter by metadata', async () => {
      const session = await client.session('filter-meta-msg-session', {
        metadata: {},
      })
      const peer = await client.peer('filter-meta-peer')
      await session.addPeers([peer.id])
      await session.addMessages([
        peer.message('Tagged', { metadata: { category: 'important' } }),
        peer.message('Untagged'),
      ])

      const page = await session.messages({
        filters: { metadata: { category: 'important' } },
      })

      expect(page.items.length).toBe(1)
      expect(page.items[0].metadata.category).toBe('important')
    })

    test('accepts legacy raw filter objects', async () => {
      const session = await client.session('legacy-filter-msg-session', {
        metadata: {},
      })
      const alice = await client.peer('legacy-filter-alice')
      const bob = await client.peer('legacy-filter-bob')
      await session.addPeers([alice.id, bob.id])
      await session.addMessages([
        alice.message('Legacy Alice'),
        bob.message('Legacy Bob'),
      ])

      const page = await session.messages({ peer_id: alice.id })

      expect(page.items.length).toBe(1)
      expect(page.items[0].peerId).toBe(alice.id)
    })
  })

  // ===========================================================================
  // Message Update (PUT /messages/:id)
  // ===========================================================================

  describe('PUT /messages/:id (update)', () => {
    test('updateMessage with MessageResponse', async () => {
      const session = await client.session('update-msg-response-session', {
        metadata: {},
      })
      const peer = await client.peer('update-msg-response-peer')
      await session.addPeers([peer.id])

      const [message] = await session.addMessages(peer.message('Original'))

      const updated = await session.updateMessage(message, {
        status: 'reviewed',
        reviewedAt: Date.now(),
      })

      expect(updated.metadata.status).toBe('reviewed')
      expect(updated.metadata.reviewedAt).toBeDefined()
    })

    test('updateMessage with string ID', async () => {
      const session = await client.session('update-msg-string-session', {
        metadata: {},
      })
      const peer = await client.peer('update-msg-string-peer')
      await session.addPeers([peer.id])

      const [message] = await session.addMessages(peer.message('To update'))

      const updated = await session.updateMessage(message.id, { flag: true })

      expect(updated.metadata.flag).toBe(true)
    })

    test('updateMessage replaces metadata entirely', async () => {
      const session = await client.session('update-msg-replace-session', {
        metadata: {},
      })
      const peer = await client.peer('update-msg-replace-peer')
      await session.addPeers([peer.id])

      const [message] = await session.addMessages(
        peer.message('With meta', { metadata: { old: 'value' } })
      )

      const updated = await session.updateMessage(message, { new: 'value' })

      expect(updated.metadata).toEqual({ new: 'value' })
      expect(updated.metadata.old).toBeUndefined()
    })
  })

  // ===========================================================================
  // File Upload (POST /messages/upload)
  // ===========================================================================

  describe('POST /messages/upload', () => {
    test('upload text file creates messages', async () => {
      const session = await client.session('upload-session', { metadata: {} })
      const peer = await client.peer('upload-peer')
      await session.addPeers([peer.id])

      const fileContent = 'Line 1\nLine 2\nLine 3'
      const file = new Blob([fileContent], { type: 'text/plain' })

      const messages = await session.uploadFile(file, peer)

      expect(messages.length).toBeGreaterThan(0)
      assertMessageShape(messages[0])
    })

    test('upload with metadata', async () => {
      const session = await client.session('upload-meta-session', {
        metadata: {},
      })
      const peer = await client.peer('upload-meta-peer')
      await session.addPeers([peer.id])

      const file = new Blob(['Test content'], { type: 'text/plain' })

      const messages = await session.uploadFile(file, peer, {
        metadata: { source: 'upload-test' },
      })

      expect(messages.length).toBeGreaterThan(0)
    })

    test('upload with buffer-style object', async () => {
      const session = await client.session('upload-buffer-session', {
        metadata: {},
      })
      const peer = await client.peer('upload-buffer-peer')
      await session.addPeers([peer.id])

      const content = new TextEncoder().encode('Buffer content here')

      const messages = await session.uploadFile(
        {
          filename: 'test.txt',
          content: content,
          content_type: 'text/plain',
        },
        peer
      )

      expect(messages.length).toBeGreaterThan(0)
    })

    test('upload with peer ID string', async () => {
      const session = await client.session('upload-peer-string-session', {
        metadata: {},
      })
      await session.addPeers(['upload-string-peer'])

      const file = new Blob(['Content'], { type: 'text/plain' })

      const messages = await session.uploadFile(file, 'upload-string-peer')

      expect(messages.length).toBeGreaterThan(0)
    })
  })

  // ===========================================================================
  // Message Shape Validation
  // ===========================================================================

  describe('Response shape validation', () => {
    test('message has all required fields', async () => {
      const session = await client.session('shape-session', { metadata: {} })
      const peer = await client.peer('shape-peer')
      await session.addPeers([peer.id])

      const [message] = await session.addMessages(peer.message('Shape test'))

      // Validate all fields exist and have correct types
      expect(typeof message.id).toBe('string')
      expect(message.id.length).toBeGreaterThan(0)
      expect(typeof message.content).toBe('string')
      expect(typeof message.peerId).toBe('string')
      expect(typeof message.sessionId).toBe('string')
      expect(typeof message.workspaceId).toBe('string')
      expect(typeof message.metadata).toBe('object')
      expect(typeof message.createdAt).toBe('string')
      expect(typeof message.tokenCount).toBe('number')

      // Validate date format
      const date = new Date(message.createdAt)
      expect(Number.isNaN(date.getTime())).toBe(false)
      expect(date.getTime()).toBeGreaterThan(0)
    })

    test('message IDs are unique', async () => {
      const session = await client.session('unique-id-session', {
        metadata: {},
      })
      const peer = await client.peer('unique-id-peer')
      await session.addPeers([peer.id])

      const messages = await session.addMessages([
        peer.message('One'),
        peer.message('Two'),
        peer.message('Three'),
      ])

      const ids = messages.map((m) => m.id)
      const uniqueIds = new Set(ids)
      expect(uniqueIds.size).toBe(ids.length)
    })
  })

  // ===========================================================================
  // Get Single Message (GET /messages/:id)
  // ===========================================================================

  describe('GET /messages/:id (getMessage)', () => {
    test('getMessage returns message by ID', async () => {
      const session = await client.session('get-msg-session', { metadata: {} })
      const peer = await client.peer('get-msg-peer')
      await session.addPeers([peer.id])

      const [created] = await session.addMessages(peer.message('Retrievable'))
      const fetched = await session.getMessage(created.id)

      expect(fetched.id).toBe(created.id)
      expect(fetched.content).toBe('Retrievable')
      expect(fetched.peerId).toBe(peer.id)
      expect(fetched.sessionId).toBe(session.id)
    })

    test('getMessage preserves metadata', async () => {
      const session = await client.session('get-msg-meta-session', {
        metadata: {},
      })
      const peer = await client.peer('get-msg-meta-peer')
      await session.addPeers([peer.id])

      const [created] = await session.addMessages(
        peer.message('With metadata', { metadata: { key: 'value' } })
      )
      const fetched = await session.getMessage(created.id)

      expect(fetched.metadata).toEqual({ key: 'value' })
    })
  })

  // ===========================================================================
  // Pagination Controls
  // ===========================================================================

  describe('Pagination controls', () => {
    test('messages with custom page size', async () => {
      const session = await client.session('page-size-session', {
        metadata: {},
      })
      const peer = await client.peer('page-size-peer')
      await session.addPeers([peer.id])

      // Create 3 messages
      await session.addMessages([
        peer.message('One'),
        peer.message('Two'),
        peer.message('Three'),
      ])

      // Fetch with size=2
      const page = await session.messages({ size: 2 })
      const items = await collectAll(page)

      // Should get all 3 via auto-pagination, but first page had only 2
      expect(items.length).toBe(3)
    })

    test('messages with explicit page number', async () => {
      const session = await client.session('page-num-session', { metadata: {} })
      const peer = await client.peer('page-num-peer')
      await session.addPeers([peer.id])

      await session.addMessages([
        peer.message('A'),
        peer.message('B'),
        peer.message('C'),
      ])

      // Fetch page 1 with size 2
      const page1 = await session.messages({ page: 1, size: 2 })
      expect(page1.items.length).toBe(2)

      // Fetch page 2
      const page2 = await session.messages({ page: 2, size: 2 })
      expect(page2.items.length).toBe(1)
    })

    test('messages with reverse ordering', async () => {
      const session = await client.session('reverse-session', { metadata: {} })
      const peer = await client.peer('reverse-peer')
      await session.addPeers([peer.id])

      await session.addMessages([
        peer.message('First'),
        peer.message('Second'),
        peer.message('Third'),
      ])

      const normal = await session.messages()
      const reversed = await session.messages({ reverse: true })

      const normalItems = await collectAll(normal)
      const reversedItems = await collectAll(reversed)

      expect(normalItems.length).toBe(reversedItems.length)
      // Reversed order should have different first element
      expect(normalItems[0].content).not.toBe(reversedItems[0].content)
    })
  })
})
