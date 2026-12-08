/**
 * Conclusions Tests
 *
 * Tests for Conclusion operations via ConclusionsView.
 *
 * Endpoints covered:
 * - POST /v3/workspaces/:workspaceId/conclusions (create conclusions)
 * - POST /v3/workspaces/:workspaceId/conclusions/list (list conclusions)
 * - POST /v3/workspaces/:workspaceId/conclusions/query (semantic search)
 * - DELETE /v3/workspaces/:workspaceId/conclusions/:conclusionId (delete conclusion)
 */

import { afterAll, beforeAll, describe, expect, test } from 'bun:test'
import {
  Conclusion,
  ConclusionsView,
  type Honcho,
  WorkspaceConclusions,
} from '../src'
import { NotFoundError } from '../src/http/errors'
import { assertConclusionShape } from './helpers'
import { createTestClient, requireServer } from './setup'

describe('Conclusions', () => {
  let client: Honcho
  let cleanup: () => Promise<void>

  beforeAll(async () => {
    await requireServer()
    const setup = await createTestClient('conclusions')
    client = setup.client
    cleanup = setup.cleanup
  })

  afterAll(async () => {
    await cleanup()
  })

  // ===========================================================================
  // ConclusionsView Access
  // ===========================================================================

  describe('ConclusionsView access', () => {
    test('peer.conclusions returns self-scope', async () => {
      const peer = await client.peer('self-scope-peer')

      const scope = peer.conclusions

      expect(scope).toBeInstanceOf(ConclusionsView)
      expect(scope.observer).toBe(peer.id)
      expect(scope.observed).toBe(peer.id)
      expect(scope.workspaceId).toBe(client.workspaceId)
    })

    test('peer.conclusionsOf returns target scope', async () => {
      const observer = await client.peer('observer-peer')
      const target = await client.peer('target-peer')

      const scope = observer.conclusionsOf(target)

      expect(scope.observer).toBe(observer.id)
      expect(scope.observed).toBe(target.id)
    })

    test('conclusionsOf with string ID', async () => {
      const peer = await client.peer('string-target-peer')

      const scope = peer.conclusionsOf('some-target-id')

      expect(scope.observed).toBe('some-target-id')
    })
  })

  // ===========================================================================
  // Conclusion Creation (POST /conclusions)
  // ===========================================================================

  describe('POST /conclusions (create)', () => {
    test('create single conclusion', async () => {
      // Pass metadata to ensure peer is created on server
      const peer = await client.peer('create-single-conclusion-peer', {
        metadata: {},
      })
      const session = await client.session('create-single-conclusion-session', {
        metadata: {},
      })

      const conclusions = await peer.conclusions.create({
        content: 'User prefers dark mode',
        sessionId: session.id,
      })

      expect(conclusions.length).toBe(1)
      expect(conclusions[0]).toBeInstanceOf(Conclusion)
      expect(conclusions[0].content).toBe('User prefers dark mode')
      expect(conclusions[0].observerId).toBe(peer.id)
      expect(conclusions[0].observedId).toBe(peer.id)
    })

    test('create multiple conclusions', async () => {
      const peer = await client.peer('create-multi-conclusion-peer', {
        metadata: {},
      })
      const session = await client.session('create-multi-conclusion-session', {
        metadata: {},
      })

      const conclusions = await peer.conclusions.create([
        { content: 'Likes TypeScript', sessionId: session },
        { content: 'Uses VS Code', sessionId: session.id },
        { content: 'Prefers tabs over spaces', sessionId: session },
      ])

      expect(conclusions.length).toBe(3)
      expect(conclusions[0].content).toBe('Likes TypeScript')
      expect(conclusions[1].content).toBe('Uses VS Code')
      expect(conclusions[2].content).toBe('Prefers tabs over spaces')
    })

    test('create conclusion for target peer', async () => {
      const observer = await client.peer('conclusion-observer', {
        metadata: {},
      })
      const observed = await client.peer('conclusion-observed', {
        metadata: {},
      })
      const session = await client.session('conclusion-target-session', {
        metadata: {},
      })

      const scope = observer.conclusionsOf(observed)
      const conclusions = await scope.create({
        content: 'Observed peer likes coffee',
        sessionId: session,
      })

      expect(conclusions[0].observerId).toBe(observer.id)
      expect(conclusions[0].observedId).toBe(observed.id)
    })
  })

  // ===========================================================================
  // Conclusion Listing (POST /conclusions/list)
  // ===========================================================================

  describe('POST /conclusions/list', () => {
    test('list returns conclusions in scope', async () => {
      const peer = await client.peer('list-conclusion-peer', { metadata: {} })
      const session = await client.session('list-conclusion-session', {
        metadata: {},
      })

      // Create some conclusions first
      await peer.conclusions.create([
        { content: 'Conclusion A', sessionId: session },
        { content: 'Conclusion B', sessionId: session },
      ])

      const page = await peer.conclusions.list()
      const conclusions = page.items

      expect(conclusions.length).toBeGreaterThanOrEqual(2)
      // All should be self-conclusions
      for (const c of conclusions) {
        expect(c.observerId).toBe(peer.id)
        expect(c.observedId).toBe(peer.id)
      }
    })

    test('list with pagination', async () => {
      const peer = await client.peer('paginate-conclusion-peer', {
        metadata: {},
      })
      const session = await client.session('paginate-conclusion-session', {
        metadata: {},
      })

      // Create several conclusions
      await peer.conclusions.create(
        Array.from({ length: 5 }, (_, i) => ({
          content: `Paginated conclusion ${i + 1}`,
          sessionId: session,
        }))
      )

      // Get with small page size using options object
      const page1 = await peer.conclusions.list({ page: 1, size: 2 })

      expect(page1.items.length).toBeLessThanOrEqual(2)
    })

    test('list scoped to session', async () => {
      const peer = await client.peer('session-scope-conclusion-peer', {
        metadata: {},
      })
      const session1 = await client.session('conclusion-session-1', {
        metadata: {},
      })
      const session2 = await client.session('conclusion-session-2', {
        metadata: {},
      })

      await peer.conclusions.create([
        { content: 'Session 1 conclusion', sessionId: session1 },
        { content: 'Session 2 conclusion', sessionId: session2 },
      ])

      const page = await peer.conclusions.list({
        page: 1,
        size: 50,
        session: session1,
      })
      const conclusions = page.items

      // All results should be from session1
      for (const c of conclusions) {
        expect(c.sessionId).toBe(session1.id)
      }
    })

    test('list for target peer scope', async () => {
      const observer = await client.peer('list-target-observer', {
        metadata: {},
      })
      const target = await client.peer('list-target-target', { metadata: {} })
      const session = await client.session('list-target-session', {
        metadata: {},
      })

      await observer.conclusionsOf(target).create({
        content: 'About the target',
        sessionId: session,
      })

      const page = await observer.conclusionsOf(target).list()
      const conclusions = page.items

      expect(conclusions.length).toBeGreaterThanOrEqual(1)
      for (const c of conclusions) {
        expect(c.observerId).toBe(observer.id)
        expect(c.observedId).toBe(target.id)
      }
    })
  })

  // ===========================================================================
  // Conclusion Query (POST /conclusions/query)
  // ===========================================================================

  describe('POST /conclusions/query', () => {
    test('query returns semantically similar conclusions', async () => {
      const peer = await client.peer('query-conclusion-peer', { metadata: {} })
      const session = await client.session('query-conclusion-session', {
        metadata: {},
      })

      // Create conclusions with distinct topics
      await peer.conclusions.create([
        { content: 'User enjoys programming in Python', sessionId: session },
        { content: 'User likes hiking in mountains', sessionId: session },
        { content: 'User prefers tea over coffee', sessionId: session },
      ])

      const results = await peer.conclusions.query('programming languages')

      expect(Array.isArray(results)).toBe(true)
      // Results should be semantically relevant to the query
    })

    test('query with topK limit', async () => {
      const peer = await client.peer('topk-conclusion-peer', { metadata: {} })
      const session = await client.session('topk-conclusion-session', {
        metadata: {},
      })

      await peer.conclusions.create(
        Array.from({ length: 10 }, (_, i) => ({
          content: `Conclusion about topic ${i}`,
          sessionId: session,
        }))
      )

      const results = await peer.conclusions.query('topic', 3)

      expect(results.length).toBeLessThanOrEqual(3)
    })

    test('query with distance threshold', async () => {
      const peer = await client.peer('distance-conclusion-peer', {
        metadata: {},
      })
      const session = await client.session('distance-conclusion-session', {
        metadata: {},
      })

      await peer.conclusions.create({
        content: 'Very specific unique content xyz123',
        sessionId: session,
      })

      const results = await peer.conclusions.query(
        'specific unique xyz123',
        10,
        0.5 // Strict distance threshold
      )

      expect(Array.isArray(results)).toBe(true)
    })

    test('query scoped to target peer', async () => {
      const observer = await client.peer('query-target-observer', {
        metadata: {},
      })
      const target = await client.peer('query-target-target', { metadata: {} })
      const session = await client.session('query-target-session', {
        metadata: {},
      })

      await observer.conclusionsOf(target).create({
        content: 'Target likes machine learning',
        sessionId: session,
      })

      const results = await observer.conclusionsOf(target).query('ML AI')

      for (const c of results) {
        expect(c.observerId).toBe(observer.id)
        expect(c.observedId).toBe(target.id)
      }
    })
  })

  // ===========================================================================
  // Scope-reserved filter guard
  // ===========================================================================

  describe('reserved filter keys', () => {
    test('list rejects observer/observed scope keys in filters', async () => {
      const peer = await client.peer('reserved-list-peer', { metadata: {} })

      for (const key of [
        'observer',
        'observed',
        'observer_id',
        'observed_id',
      ]) {
        await expect(
          peer.conclusions.list({ filters: { [key]: 'someone-else' } })
        ).rejects.toThrow(/managed by this conclusions view/)
      }
    })

    test('list rejects session keys in filters (use the session option)', async () => {
      const peer = await client.peer('reserved-list-session-peer', {
        metadata: {},
      })

      await expect(
        peer.conclusions.list({ filters: { session_id: 'sess' } })
      ).rejects.toThrow(/managed by this conclusions view/)
      await expect(
        peer.conclusions.list({ filters: { session: 'sess' } })
      ).rejects.toThrow(/managed by this conclusions view/)
    })

    test('query rejects observer/observed scope keys in filters', async () => {
      const peer = await client.peer('reserved-query-peer', { metadata: {} })

      for (const key of [
        'observer',
        'observed',
        'observer_id',
        'observed_id',
      ]) {
        await expect(
          peer.conclusions.query('q', 10, undefined, { [key]: 'someone-else' })
        ).rejects.toThrow(/managed by this conclusions view/)
      }
    })

    test('query allows session_id in filters (no dedicated session param)', async () => {
      const peer = await client.peer('reserved-query-session-peer', {
        metadata: {},
      })

      // Should not throw the reserved-key guard; session_id is a normal filter
      // for query. The call may return no matches, which is fine.
      await expect(
        peer.conclusions.query('q', 10, undefined, { session_id: 'sess' })
      ).resolves.toBeDefined()
    })

    test('non-reserved filters (level) still work on list', async () => {
      const peer = await client.peer('reserved-allowed-peer', { metadata: {} })

      await expect(
        peer.conclusions.list({ filters: { level: 'explicit' } })
      ).resolves.toBeDefined()
    })
  })

  // ===========================================================================
  // Single Conclusion Retrieval
  // ===========================================================================

  describe('get', () => {
    test('get returns conclusion with attribution fields', async () => {
      const peer = await client.peer('get-conclusion-peer', { metadata: {} })
      const session = await client.session('get-conclusion-session', {
        metadata: {},
      })

      const [created] = await peer.conclusions.create({
        content: 'Conclusion to fetch',
        sessionId: session,
      })

      const fetched = await peer.conclusions.get(created.id)

      expect(fetched).toBeInstanceOf(Conclusion)
      expect(fetched.id).toBe(created.id)
      expect(fetched.content).toBe('Conclusion to fetch')
      expect(fetched.observerId).toBe(peer.id)
      expect(fetched.observedId).toBe(peer.id)
      expect(fetched.level).toBe('explicit')
      // User-created conclusions are explicit: no premises, derived once
      expect(fetched.sourceIds).toEqual([])
      expect(fetched.timesDerived).toBe(1)
    })
  })

  // ===========================================================================
  // Batch Retrieval (getMany)
  // ===========================================================================

  describe('getMany', () => {
    test('fetches multiple conclusions by ID', async () => {
      const peer = await client.peer('get-many-conclusion-peer', {
        metadata: {},
      })
      const session = await client.session('get-many-conclusion-session', {
        metadata: {},
      })

      const created = await peer.conclusions.create([
        { content: 'First batch conclusion', sessionId: session },
        { content: 'Second batch conclusion', sessionId: session },
        { content: 'Third batch conclusion', sessionId: session },
      ])

      const fetched = await peer.conclusions.getMany(created.map((c) => c.id))

      expect(fetched.length).toBe(3)
      for (const conclusion of fetched) {
        expect(conclusion).toBeInstanceOf(Conclusion)
      }
      expect(new Set(fetched.map((c) => c.id))).toEqual(
        new Set(created.map((c) => c.id))
      )
    })

    test('empty input returns empty array', async () => {
      const peer = await client.peer('get-many-empty-peer', { metadata: {} })

      const fetched = await peer.conclusions.getMany([])

      expect(fetched).toEqual([])
    })
  })

  // ===========================================================================
  // Derived Conclusions (list + source_ids contains)
  // ===========================================================================

  describe('honcho.conclusions (workspace-wide)', () => {
    test('lists and fetches across observer/observed pairs', async () => {
      const alice = await client.peer('ws-conc-alice', { metadata: {} })
      const bob = await client.peer('ws-conc-bob', { metadata: {} })
      const session = await client.session('ws-conc-session', { metadata: {} })

      const [aliceSelf] = await alice.conclusions.create({
        content: 'Alice self conclusion',
        sessionId: session,
      })
      const [aboutBob] = await alice.conclusionsOf(bob).create({
        content: 'Alice about Bob',
        sessionId: session,
      })

      expect(client.conclusions).toBeInstanceOf(WorkspaceConclusions)

      const page = await client.conclusions.list({ size: 100 })
      const ids = new Set(page.items.map((c) => c.id))
      expect(ids.has(aliceSelf.id)).toBe(true)
      expect(ids.has(aboutBob.id)).toBe(true)

      const aboutBobOnly = await client.conclusions.list({
        filters: { observed_id: bob.id },
        size: 100,
      })
      expect(aboutBobOnly.items.every((c) => c.observedId === bob.id)).toBe(
        true
      )
      expect(
        new Set(aboutBobOnly.items.map((c) => c.id)).has(aboutBob.id)
      ).toBe(true)

      const sessionPage = await client.conclusions.list({
        filters: { session_id: session.id },
        size: 100,
      })
      const sessionIds = new Set(sessionPage.items.map((c) => c.id))
      expect(sessionIds.has(aliceSelf.id)).toBe(true)
      expect(sessionIds.has(aboutBob.id)).toBe(true)

      const fetched = await client.conclusions.get(aboutBob.id)
      expect(fetched.id).toBe(aboutBob.id)
      expect(fetched.observerId).toBe(alice.id)
      expect(fetched.observedId).toBe(bob.id)

      const batch = await client.conclusions.getMany([
        aliceSelf.id,
        aboutBob.id,
      ])
      expect(new Set(batch.map((c) => c.id))).toEqual(
        new Set([aliceSelf.id, aboutBob.id])
      )

      await expect(alice.conclusions.get(aboutBob.id)).rejects.toBeInstanceOf(
        NotFoundError
      )
    })
  })

  describe('derived() via source_ids contains', () => {
    test('leaf conclusion has no derived conclusions', async () => {
      const peer = await client.peer('derived-conclusion-peer', {
        metadata: {},
      })
      const session = await client.session('derived-conclusion-session', {
        metadata: {},
      })

      // User-created (explicit) conclusions have nothing derived from them
      const [created] = await peer.conclusions.create({
        content: 'Leaf conclusion',
        sessionId: session,
      })

      const page = await peer.conclusions.derived(created.id)

      expect(page.items).toEqual([])
      expect(page.total).toBe(0)
    })
  })

  // ===========================================================================
  // Conclusion Deletion (DELETE /conclusions/:id)
  // ===========================================================================

  describe('DELETE /conclusions/:id', () => {
    test('delete removes conclusion', async () => {
      const peer = await client.peer('delete-conclusion-peer', { metadata: {} })
      const session = await client.session('delete-conclusion-session', {
        metadata: {},
      })

      const [conclusion] = await peer.conclusions.create({
        content: 'To be deleted',
        sessionId: session,
      })

      // Delete it
      await peer.conclusions.delete(conclusion.id)

      // Should not appear in list
      const page = await peer.conclusions.list()
      const ids = page.items.map((c) => c.id)
      expect(ids).not.toContain(conclusion.id)
    })
  })

  // ===========================================================================
  // Representation from Scope
  // ===========================================================================

  describe('representation from scope', () => {
    test('returns representation for self-scope', async () => {
      const peer = await client.peer('repr-self-scope-peer', { metadata: {} })
      const session = await client.session('repr-self-scope-session', {
        metadata: {},
      })

      await peer.conclusions.create({
        content: 'User is a software engineer',
        sessionId: session,
      })

      const representation = await peer.conclusions.representation()

      expect(typeof representation).toBe('string')
    })

    test('returns representation for target scope', async () => {
      const observer = await client.peer('repr-target-scope-observer', {
        metadata: {},
      })
      const target = await client.peer('repr-target-scope-target', {
        metadata: {},
      })
      const session = await client.session('repr-target-scope-session', {
        metadata: {},
      })

      await observer.conclusionsOf(target).create({
        content: 'Target is friendly',
        sessionId: session,
      })

      const representation = await observer
        .conclusionsOf(target)
        .representation()

      expect(typeof representation).toBe('string')
    })

    test('representation with options', async () => {
      const peer = await client.peer('repr-options-scope-peer', {
        metadata: {},
      })

      const representation = await peer.conclusions.representation({
        searchQuery: 'preferences',
        searchTopK: 5,
        maxConclusions: 20,
      })

      expect(typeof representation).toBe('string')
    })
  })

  // ===========================================================================
  // Conclusion Class
  // ===========================================================================

  describe('Conclusion class', () => {
    test('fromApiResponse creates instance', () => {
      const response = {
        id: 'test-id',
        content: 'Test content',
        observer_id: 'observer',
        observed_id: 'observed',
        session_id: 'session',
        created_at: '2024-01-15T10:00:00Z',
      }

      const conclusion = Conclusion.fromApiResponse(response)

      expect(conclusion.id).toBe('test-id')
      expect(conclusion.content).toBe('Test content')
      expect(conclusion.observerId).toBe('observer')
      expect(conclusion.observedId).toBe('observed')
      expect(conclusion.sessionId).toBe('session')
      expect(conclusion.createdAt).toBe('2024-01-15T10:00:00Z')
      // Attribution fields default when absent from the response
      expect(conclusion.sourceIds).toBeNull()
      expect(conclusion.sourceMessageIds).toBeNull()
      expect(conclusion.timesDerived).toBe(1)
    })

    test('fromApiResponse carries attribution fields', () => {
      const response = {
        id: 'derived-id',
        content: 'Derived conclusion',
        observer_id: 'observer',
        observed_id: 'observed',
        session_id: null,
        level: 'deductive' as const,
        source_ids: ['premise-1', 'premise-2'],
        times_derived: 3,
        created_at: '2024-01-15T10:00:00Z',
      }

      const conclusion = Conclusion.fromApiResponse(response)

      expect(conclusion.level).toBe('deductive')
      expect(conclusion.sourceIds).toEqual(['premise-1', 'premise-2'])
      expect(conclusion.sourceMessageIds).toBeNull()
      expect(conclusion.timesDerived).toBe(3)
    })

    test('fromApiResponse carries cited message ids', () => {
      const conclusion = Conclusion.fromApiResponse({
        id: 'explicit-id',
        content: 'alice chose SQLite',
        observer_id: 'observer',
        observed_id: 'alice',
        session_id: 'session',
        level: 'explicit' as const,
        source_ids: null,
        source_message_ids: ['msg-question', 'msg-answer'],
        times_derived: 1,
        created_at: '2024-01-15T10:00:00Z',
      })

      expect(conclusion.sourceIds).toBeNull()
      expect(conclusion.sourceMessageIds).toEqual([
        'msg-question',
        'msg-answer',
      ])
    })

    test('toString returns readable format', async () => {
      const peer = await client.peer('tostring-conclusion-peer', {
        metadata: {},
      })
      const session = await client.session('tostring-conclusion-session', {
        metadata: {},
      })

      const [conclusion] = await peer.conclusions.create({
        content: 'A longer conclusion that should be truncated in toString',
        sessionId: session,
      })

      const str = conclusion.toString()

      expect(str).toContain('Conclusion')
      expect(str).toContain(conclusion.id)
    })

    test('toString truncates long content', () => {
      const conclusion = new Conclusion(
        'id',
        'A'.repeat(100),
        'observer',
        'observed',
        'session',
        '2024-01-01'
      )

      const str = conclusion.toString()

      expect(str).toContain('...')
      expect(str.length).toBeLessThan(100)
    })
  })

  // ===========================================================================
  // ConclusionsView toString
  // ===========================================================================

  describe('ConclusionsView toString', () => {
    test('returns readable format', async () => {
      const peer = await client.peer('scope-tostring-peer')

      const str = peer.conclusions.toString()

      expect(str).toContain('ConclusionsView')
      expect(str).toContain(peer.id)
      expect(str).toContain(client.workspaceId)
    })
  })

  // ===========================================================================
  // Sessionless Conclusions (Optional session_id)
  // ===========================================================================

  describe('sessionless conclusions (optional session_id)', () => {
    test('create conclusion without sessionId', async () => {
      const peer = await client.peer('sessionless-create-peer', {
        metadata: {},
      })

      // Create conclusion without sessionId
      const conclusions = await peer.conclusions.create({
        content: 'Global conclusion without session',
        // No sessionId - this is the key test
      })

      expect(conclusions.length).toBe(1)
      expect(conclusions[0]).toBeInstanceOf(Conclusion)
      expect(conclusions[0].content).toBe('Global conclusion without session')
      expect(conclusions[0].sessionId).toBeNull()
    })

    test('create multiple conclusions without sessionId', async () => {
      const peer = await client.peer('sessionless-multi-peer', { metadata: {} })

      const conclusions = await peer.conclusions.create([
        { content: 'Global observation 1' },
        { content: 'Global observation 2' },
        { content: 'Global observation 3' },
      ])

      expect(conclusions.length).toBe(3)
      for (const c of conclusions) {
        expect(c.sessionId).toBeNull()
      }
    })

    test('create mixed session and sessionless conclusions', async () => {
      const peer = await client.peer('sessionless-mixed-peer', { metadata: {} })
      const session = await client.session('sessionless-mixed-session', {
        metadata: {},
      })

      const conclusions = await peer.conclusions.create([
        { content: 'Session-scoped conclusion', sessionId: session },
        { content: 'Global conclusion without session' },
      ])

      expect(conclusions.length).toBe(2)

      const sessionConclusion = conclusions.find(
        (c) => c.content === 'Session-scoped conclusion'
      )
      const globalConclusion = conclusions.find(
        (c) => c.content === 'Global conclusion without session'
      )

      expect(sessionConclusion?.sessionId).toBe(session.id)
      expect(globalConclusion?.sessionId).toBeNull()
    })

    test('list includes sessionless conclusions', async () => {
      const peer = await client.peer('sessionless-list-peer', { metadata: {} })

      // Create a sessionless conclusion
      const [created] = await peer.conclusions.create({
        content: 'Sessionless conclusion for list test',
      })

      // List all conclusions (no session filter)
      const page = await peer.conclusions.list()

      const found = page.items.find((c) => c.id === created.id)
      expect(found).toBeDefined()
      expect(found?.sessionId).toBeNull()
    })

    test('Conclusion.fromApiResponse handles null session_id', () => {
      const response = {
        id: 'test-id',
        content: 'Test content',
        observer_id: 'observer',
        observed_id: 'observed',
        session_id: null,
        created_at: '2024-01-15T10:00:00Z',
      }

      const conclusion = Conclusion.fromApiResponse(response)

      expect(conclusion.sessionId).toBeNull()
      expect(conclusion.id).toBe('test-id')
      expect(conclusion.content).toBe('Test content')
    })

    test('Conclusion constructor accepts null sessionId', () => {
      const conclusion = new Conclusion(
        'id',
        'content',
        'observer',
        'observed',
        null,
        '2024-01-01'
      )

      expect(conclusion.sessionId).toBeNull()
    })
  })
})
