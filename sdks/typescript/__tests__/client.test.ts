/**
 * Client Tests
 *
 * Tests for workspace-level operations via the Honcho client.
 *
 * Endpoints covered:
 * - POST /v3/workspaces (get-or-create workspace)
 * - POST /v3/workspaces/list (list workspaces)
 * - PUT /v3/workspaces/:workspaceId (update workspace)
 * - DELETE /v3/workspaces/:workspaceId (delete workspace)
 * - POST /v3/workspaces/:workspaceId/search (search messages)
 * - GET /v3/workspaces/:workspaceId/outline (workspace outline)
 * - GET /v3/workspaces/:workspaceId/queue/status (queue status)
 */

import { afterAll, beforeAll, describe, expect, test } from 'bun:test'
import { Honcho } from '../src'
import { testMetadata } from './helpers'
import {
  createTestClient,
  generateId,
  generateWorkspaceId,
  requireServer,
  TEST_CONFIG,
} from './setup'

describe('Honcho Client', () => {
  let client: Honcho
  let cleanup: () => Promise<void>

  beforeAll(async () => {
    await requireServer()
    const setup = await createTestClient('client')
    client = setup.client
    cleanup = setup.cleanup
  })

  afterAll(async () => {
    await cleanup()
  })

  // ===========================================================================
  // Workspace Creation and Configuration
  // ===========================================================================

  describe('POST /workspaces (create/get)', () => {
    test('client constructor creates workspace on first access', async () => {
      // Workspace was created in beforeAll via getMetadata()
      expect(client.workspaceId).toBeDefined()
      expect(client.workspaceId).toContain('test-client-')
    })

    test('getMetadata returns empty object for new workspace', async () => {
      const metadata = await client.getMetadata()
      expect(metadata).toEqual({})
    })

    test('getConfiguration returns empty object for new workspace', async () => {
      const config = await client.getConfiguration()
      expect(config).toEqual({})
    })
  })

  describe('PUT /workspaces/:id (update)', () => {
    test('setMetadata updates workspace metadata', async () => {
      const metadata = testMetadata({ custom: 'value' })
      await client.setMetadata(metadata)

      const fetched = await client.getMetadata()
      expect(fetched).toEqual(metadata)
    })

    test('setConfiguration updates workspace configuration', async () => {
      const config = {
        reasoning: { enabled: true },
      }
      await client.setConfiguration(config)

      const fetched = await client.getConfiguration()
      expect(fetched).toEqual(config)
    })

    test('setConfiguration replaces and clears persisted configuration', async () => {
      for (const replacement of [{ summary: { enabled: false } }, {}]) {
        const initial = {
          reasoning: { enabled: false },
          summary: { enabled: true },
        }
        await client.setConfiguration(initial)
        expect(await client.getConfiguration()).toEqual(initial)

        await client.setConfiguration(replacement)
        expect(client.configuration).toEqual(replacement)
        expect(await client.getConfiguration()).toEqual(replacement)
        await client.refresh()
        expect(client.configuration).toEqual(replacement)
      }
    })

    test('cached metadata is updated after setMetadata', async () => {
      const metadata = testMetadata({ cached: true })
      await client.setMetadata(metadata)

      // Check cached value without API call
      expect(client.metadata).toEqual(metadata)
    })

    test('refresh updates both metadata and configuration', async () => {
      // Set values
      await client.setMetadata({ a: 1 })
      await client.setConfiguration({ reasoning: { enabled: true } })

      // Create new client with same workspace (simulates stale cache)
      const freshClient = new Honcho({
        baseURL: TEST_CONFIG.baseURL,
        apiKey: TEST_CONFIG.apiKey,
        workspaceId: client.workspaceId,
      })

      // Before refresh, cache is empty
      expect(freshClient.metadata).toBeUndefined()
      expect(freshClient.configuration).toBeUndefined()

      // After refresh, cache is populated
      await freshClient.refresh()
      expect(freshClient.metadata).toEqual({ a: 1 })
      expect(freshClient.configuration).toMatchObject({
        reasoning: { enabled: true },
      })
    })
  })

  // ===========================================================================
  // Workspace Listing
  // ===========================================================================

  describe('POST /workspaces/list', () => {
    test('workspaces returns Page with workspace IDs', async () => {
      const page = await client.workspaces()

      expect(Array.isArray(page.items)).toBe(true)
    })

    test('workspaces with filter narrows results', async () => {
      // Create a workspace with specific metadata
      const uniqueValue = `filter-test-${Date.now()}`
      const testClient = new Honcho({
        baseURL: TEST_CONFIG.baseURL,
        apiKey: TEST_CONFIG.apiKey,
        workspaceId: generateWorkspaceId('filter'),
      })

      try {
        await testClient.setMetadata({ filterKey: uniqueValue })

        // Filter should find this workspace
        const page = await client.workspaces({
          metadata: { filterKey: uniqueValue },
        })

        expect(page.items).toContain(testClient.workspaceId)
      } finally {
        await testClient.deleteWorkspace(testClient.workspaceId)
      }
    })

    test('workspaces with options.filters narrows results', async () => {
      const uniqueValue = `filter-options-${Date.now()}`
      const testClient = new Honcho({
        baseURL: TEST_CONFIG.baseURL,
        apiKey: TEST_CONFIG.apiKey,
        workspaceId: generateWorkspaceId('filter-options'),
      })

      try {
        await testClient.setMetadata({ filterKey: uniqueValue })

        const page = await client.workspaces({
          filters: { metadata: { filterKey: uniqueValue } },
        })

        expect(page.items).toContain(testClient.workspaceId)
      } finally {
        await testClient.deleteWorkspace(testClient.workspaceId)
      }
    })
  })

  // ===========================================================================
  // Workspace Deletion
  // ===========================================================================

  describe('DELETE /workspaces/:id', () => {
    test('deleteWorkspace accepts deletion', async () => {
      // Create a workspace to delete
      const tempWorkspaceId = generateWorkspaceId('delete')
      const tempClient = new Honcho({
        baseURL: TEST_CONFIG.baseURL,
        apiKey: TEST_CONFIG.apiKey,
        workspaceId: tempWorkspaceId,
      })

      // Ensure it exists
      await tempClient.getMetadata()

      // Delete it (returns 202 Accepted — deletion is processed in the background)
      await client.deleteWorkspace(tempWorkspaceId)
    })
  })

  // ===========================================================================
  // Peer and Session Access
  // ===========================================================================

  describe('Peer access', () => {
    test('peer() returns Peer instance with cached data', async () => {
      const peer = await client.peer('lazy-peer')

      expect(peer.id).toBe('lazy-peer')
      expect(peer.workspaceId).toBe(client.workspaceId)
      expect(peer.createdAt).toBeDefined()
    })

    test('peer() with metadata makes API call', async () => {
      const peer = await client.peer('eager-peer', {
        metadata: { created: true },
      })

      expect(peer.id).toBe('eager-peer')
      expect(peer.metadata).toEqual({ created: true })
    })

    test('peers returns paginated list', async () => {
      // Create some peers
      await client.peer('list-peer-1', { metadata: {} })
      await client.peer('list-peer-2', { metadata: {} })

      const page = await client.peers()

      expect(page.items.length).toBeGreaterThanOrEqual(2)
      expect(page.total).toBeGreaterThanOrEqual(2)

      const ids = page.items.map((p) => p.id)
      expect(ids).toContain('list-peer-1')
      expect(ids).toContain('list-peer-2')
    })
  })

  describe('Session access', () => {
    test('session() returns Session instance with cached data', async () => {
      const session = await client.session('lazy-session', { metadata: {} })

      expect(session.id).toBe('lazy-session')
      expect(session.workspaceId).toBe(client.workspaceId)
      expect(session.createdAt).toBeDefined()
      expect(session.isActive).toBe(true)
    })

    test('session() with metadata makes API call', async () => {
      const session = await client.session('eager-session', {
        metadata: { created: true },
      })

      expect(session.id).toBe('eager-session')
      expect(session.metadata).toEqual({ created: true })
    })

    test('sessions returns paginated list', async () => {
      // Create some sessions
      await client.session('list-session-1', { metadata: {} })
      await client.session('list-session-2', { metadata: {} })

      const page = await client.sessions()

      expect(page.items.length).toBeGreaterThanOrEqual(2)

      const ids = page.items.map((s) => s.id)
      expect(ids).toContain('list-session-1')
      expect(ids).toContain('list-session-2')
    })
  })

  // ===========================================================================
  // Search
  // ===========================================================================

  describe('POST /workspaces/:id/search', () => {
    test('search returns matching messages', async () => {
      // Setup: create session with messages
      const session = await client.session('search-session', { metadata: {} })
      const peer = await client.peer('search-peer')

      await session.addPeers([peer.id])
      await session.addMessages([
        peer.message('The quick brown fox jumps over the lazy dog'),
        peer.message('Hello world, this is a test message'),
      ])

      // Search for content
      const results = await client.search('quick brown fox')

      // Note: Vector search may return results based on semantic similarity
      expect(Array.isArray(results)).toBe(true)
    })

    test('search with filters scopes results', async () => {
      const session = await client.session('search-filtered-session', {
        metadata: {},
      })
      const peer = await client.peer('search-filtered-peer')

      await session.addPeers([peer.id])
      await session.addMessages([
        peer.message('Unique searchable content xyz123'),
      ])

      const results = await client.search('unique searchable', {
        filters: { session_id: session.id },
      })

      // All results should be from the specified session
      for (const msg of results) {
        expect(msg.sessionId).toBe(session.id)
      }
    })

    test('search with limit constrains results', async () => {
      const results = await client.search('test', { limit: 5 })

      expect(results.length).toBeLessThanOrEqual(5)
    })
  })

  // ===========================================================================
  // Experimental Features
  // ===========================================================================

  describe('GET /experimental', () => {
    test('experimentalFeatures lists each feature and whether it is on', async () => {
      const features = await client.experimentalFeatures()

      // The test server turns auto workspaces on (scripts/run_ts_sdk_tests.py).
      expect(features.map((f) => [f.name, f.enabled])).toEqual([
        ['auto_workspaces', true],
      ])
      expect(typeof features[0].description).toBe('string')
    })
  })

  // ===========================================================================
  // Workspace Outline
  // ===========================================================================

  describe('GET /workspaces/:id/outline', () => {
    test('outline returns text and the same rows as data', async () => {
      const { client: honcho, cleanup } = await createTestClient('outline')
      const session = await honcho.session('launch')
      const names = ['ana', 'ben', 'cleo', 'dev']
      const peers = await Promise.all(names.map((name) => honcho.peer(name)))
      await session.addPeers(peers)
      await session.addMessages([
        peers[0].message('hello', { createdAt: '2026-01-02T03:04:05Z' }),
        peers[1].message('hi', { createdAt: '2026-01-02T03:05:00Z' }),
      ])
      const scope = await honcho.scope('team')
      await scope.addSessions(['launch'])

      const outline = await honcho.outline()
      expect(outline.totals).toEqual({ peers: 4, sessions: 1, scopes: 1 })
      expect(outline.peers[0]).toEqual({
        id: 'ben',
        sessionCount: 1,
        lastMessageAt: new Date('2026-01-02T03:05:00Z'),
      })
      // has sent nothing
      expect(outline.peers[3]).toEqual({ id: 'dev', sessionCount: 1 })
      expect(outline.scopes).toEqual([
        {
          id: 'team',
          sessionCount: 1,
          lastMessageAt: new Date('2026-01-02T03:05:00Z'),
        },
      ])
      expect(outline.sessions[0].peerIds).toHaveLength(3)
      expect(outline.sessions[0]).toMatchObject({
        id: 'launch',
        peerCount: 4,
        messageCount: 2,
        lastMessageAt: new Date('2026-01-02T03:05:00Z'),
      })
      expect(outline.content).toContain('Peers (recent)\n- ben | 1 session | ')
      expect(outline.content).toContain(', +1 | 2 msgs | ')

      const full = await honcho.outline({ full: true })
      expect(full.sessions[0].peerIds.toSorted()).toEqual(names)
      expect(full.content).toContain(
        'Peers\n- ben | 1 session | last active 2026-01-02 03:05:00 UTC'
      )
      await cleanup()
    })
  })

  // ===========================================================================
  // Queue Status
  // ===========================================================================

  describe('GET /workspaces/:id/queue/status', () => {
    test('queueStatus returns status object', async () => {
      const status = await client.queueStatus()

      expect(typeof status.totalWorkUnits).toBe('number')
      expect(typeof status.completedWorkUnits).toBe('number')
      expect(typeof status.failedWorkUnits).toBe('number')
      expect(typeof status.inProgressWorkUnits).toBe('number')
      expect(typeof status.pendingWorkUnits).toBe('number')
    })

    test('queueStatus with observer filter', async () => {
      const peer = await client.peer('queue-observer')

      const status = await client.queueStatus({
        observer: peer,
      })

      expect(typeof status.totalWorkUnits).toBe('number')
    })

    test('queueStatus with session filter', async () => {
      const session = await client.session('queue-session', { metadata: {} })

      const status = await client.queueStatus({
        session: session,
      })

      expect(typeof status.totalWorkUnits).toBe('number')
    })
  })

  // ===========================================================================
  // Client Configuration
  // ===========================================================================

  describe('Client configuration', () => {
    test('baseURL is accessible', () => {
      expect(client.baseURL).toBe(TEST_CONFIG.baseURL)
    })

    test('http client is accessible', () => {
      expect(client.http).toBeDefined()
      expect(client.http.baseURL).toBe(TEST_CONFIG.baseURL)
    })

    test('toString returns readable representation', () => {
      const str = client.toString()
      expect(str).toContain('Honcho')
      expect(str).toContain(client.workspaceId)
    })

    test('environment option sets local URL', () => {
      const localClient = new Honcho({
        environment: 'local',
        workspaceId: 'test',
      })

      expect(localClient.baseURL).toBe('http://localhost:8000')
    })
  })
})
