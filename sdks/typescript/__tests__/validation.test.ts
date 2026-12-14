/**
 * Validation Schema Tests
 *
 * Unit tests for Zod validation schemas. No server required.
 */

import { describe, expect, test } from 'bun:test'
import { ZodError, z } from 'zod'
import {
  ChatQuerySchema,
  ContextParamsSchema,
  FileUploadSchema,
  HonchoConfigSchema,
  ingestRecordToApi,
  MessageInputSchema,
  PeerAdditionToApiSchema,
  RepresentationOptionsSchema,
} from '../src/validation'

// =============================================================================
// ChatQuerySchema
// =============================================================================

describe('ChatQuerySchema', () => {
  // --- Valid inputs ---

  test('minimal valid query', () => {
    const result = ChatQuerySchema.parse({ query: 'hello' })
    expect(result.query).toBe('hello')
    expect(result.target).toBeUndefined()
    expect(result.session).toBeUndefined()
    expect(result.reasoningLevel).toBeUndefined()
  })

  test('query with all optional fields', () => {
    const result = ChatQuerySchema.parse({
      query: 'hello',
      target: 'peer-1',
      session: 'session-1',
      reasoningLevel: 'high',
    })
    expect(result.query).toBe('hello')
    expect(result.target).toBe('peer-1')
    expect(result.session).toBe('session-1')
    expect(result.reasoningLevel).toBe('high')
  })

  test('target as object with id is transformed to string', () => {
    const result = ChatQuerySchema.parse({
      query: 'hello',
      target: { id: 'peer-1' },
    })
    expect(result.target).toBe('peer-1')
  })

  test('session as object with id is transformed to string', () => {
    const result = ChatQuerySchema.parse({
      query: 'hello',
      session: { id: 'session-1' },
    })
    expect(result.session).toBe('session-1')
  })

  test.each([
    'minimal',
    'low',
    'medium',
    'high',
    'max',
  ] as const)('reasoning level "%s" is valid', (level) => {
    const result = ChatQuerySchema.parse({
      query: 'hello',
      reasoningLevel: level,
    })
    expect(result.reasoningLevel).toBe(level)
  })

  test('responseFormat as plain JSON schema object is valid', () => {
    const schema = { type: 'object', properties: { a: { type: 'string' } } }
    const result = ChatQuerySchema.parse({
      query: 'hello',
      responseFormat: schema,
    })
    expect(result.responseFormat).toEqual(schema)
  })

  test('responseFormat as Zod schema instance is valid and passed through', () => {
    const schema = z.object({ a: z.string() })
    const result = ChatQuerySchema.parse({
      query: 'hello',
      responseFormat: schema,
    })
    expect(result.responseFormat).toBe(schema)
  })

  test('responseFormat as a non-object throws', () => {
    expect(() =>
      ChatQuerySchema.parse({ query: 'hello', responseFormat: 'not-a-schema' })
    ).toThrow(ZodError)
  })

  // --- Missing required fields ---

  test('missing query throws', () => {
    expect(() => ChatQuerySchema.parse({})).toThrow(ZodError)
  })

  test('empty query throws', () => {
    expect(() => ChatQuerySchema.parse({ query: '' })).toThrow(ZodError)
  })

  test('whitespace-only query throws', () => {
    expect(() => ChatQuerySchema.parse({ query: '   ' })).toThrow(ZodError)
  })

  // --- Invalid field values ---

  test('invalid reasoning level throws', () => {
    expect(() =>
      ChatQuerySchema.parse({ query: 'hello', reasoningLevel: 'ultra' })
    ).toThrow(ZodError)
  })

  test('empty target string throws', () => {
    expect(() => ChatQuerySchema.parse({ query: 'hello', target: '' })).toThrow(
      ZodError
    )
  })

  test('empty session string throws', () => {
    expect(() =>
      ChatQuerySchema.parse({ query: 'hello', session: '' })
    ).toThrow(ZodError)
  })

  test('target with special characters throws', () => {
    expect(() =>
      ChatQuerySchema.parse({ query: 'hello', target: 'peer with spaces' })
    ).toThrow(ZodError)
  })

  test('session with special characters throws', () => {
    expect(() =>
      ChatQuerySchema.parse({ query: 'hello', session: 'session/bad' })
    ).toThrow(ZodError)
  })

  // --- Strict mode: unknown fields ---

  test('unknown field throws (strict)', () => {
    expect(() =>
      ChatQuerySchema.parse({ query: 'hello', typo: 'oops' })
    ).toThrow(ZodError)
  })

  test('misspelled field throws (strict)', () => {
    expect(() =>
      ChatQuerySchema.parse({ query: 'hello', reasoning_level: 'high' })
    ).toThrow(ZodError)
  })

  test('extra field alongside valid fields throws (strict)', () => {
    expect(() =>
      ChatQuerySchema.parse({
        query: 'hello',
        target: 'peer-1',
        session: 'session-1',
        reasoningLevel: 'low',
        extra: true,
      })
    ).toThrow(ZodError)
  })
})

// =============================================================================
// HonchoConfigSchema (strict validation)
// =============================================================================

describe('HonchoConfigSchema (strict)', () => {
  test('baseUrl (wrong casing) throws', () => {
    expect(() =>
      HonchoConfigSchema.parse({
        baseUrl: 'http://localhost:8000',
        workspaceId: 'test',
      })
    ).toThrow(ZodError)
  })

  test('baseURL (correct casing) passes', () => {
    const result = HonchoConfigSchema.parse({
      baseURL: 'http://localhost:8000',
      workspaceId: 'test',
    })
    expect(result.baseURL).toBe('http://localhost:8000')
  })

  test('unknown option throws', () => {
    expect(() =>
      HonchoConfigSchema.parse({
        workspaceId: 'test',
        retries: 3,
      })
    ).toThrow(ZodError)
  })
})

// =============================================================================
// MessageInputSchema (strict validation)
// =============================================================================

describe('MessageInputSchema (strict)', () => {
  test('valid message input', () => {
    const result = MessageInputSchema.parse({
      peerId: 'peer-1',
      content: 'hello',
      metadata: { key: 'value' },
    })
    expect(result.peerId).toBe('peer-1')
    expect(result.content).toBe('hello')
  })

  test('snake_case peerId alias throws (strict)', () => {
    expect(() =>
      MessageInputSchema.parse({
        peer_id: 'peer-1',
        content: 'hello',
      })
    ).toThrow(ZodError)
  })

  test('unknown field throws (strict)', () => {
    expect(() =>
      MessageInputSchema.parse({
        peerId: 'peer-1',
        content: 'hello',
        role: 'user',
      })
    ).toThrow(ZodError)
  })
})

// =============================================================================
// ContextParamsSchema (searchQuery in representationOptions)
// =============================================================================

describe('ContextParamsSchema', () => {
  test('top-level searchQuery throws (strict)', () => {
    expect(() =>
      ContextParamsSchema.parse({
        peerTarget: 'peer-1',
        searchQuery: 'hello',
      })
    ).toThrow(ZodError)
  })

  test('searchQuery inside representationOptions passes', () => {
    const result = ContextParamsSchema.parse({
      peerTarget: 'peer-1',
      representationOptions: { searchQuery: 'hello' },
    })
    expect(result.representationOptions?.searchQuery).toBe('hello')
  })

  test('representationOptions.searchQuery requires peerTarget', () => {
    expect(() =>
      ContextParamsSchema.parse({
        representationOptions: { searchQuery: 'hello' },
      })
    ).toThrow(ZodError)
  })

  test('minimal valid context params', () => {
    const result = ContextParamsSchema.parse({})
    expect(result.summary).toBeUndefined()
    expect(result.peerTarget).toBeUndefined()
  })

  test('all valid options', () => {
    const result = ContextParamsSchema.parse({
      summary: true,
      tokens: 1000,
      peerTarget: 'peer-1',
      peerPerspective: 'peer-2',
      limitToSession: true,
      representationOptions: {
        searchQuery: 'preferences',
        searchTopK: 10,
        searchMaxDistance: 0.5,
        includeMostFrequent: true,
        maxConclusions: 25,
      },
    })
    expect(result.summary).toBe(true)
    expect(result.peerTarget).toBe('peer-1')
    expect(result.representationOptions?.searchQuery).toBe('preferences')
    expect(result.representationOptions?.searchTopK).toBe(10)
  })

  test('peerPerspective without peerTarget throws', () => {
    expect(() =>
      ContextParamsSchema.parse({ peerPerspective: 'peer-2' })
    ).toThrow(ZodError)
  })
})

// =============================================================================
// RepresentationOptionsSchema
// =============================================================================

describe('RepresentationOptionsSchema', () => {
  test('string searchQuery passes', () => {
    const result = RepresentationOptionsSchema.parse({ searchQuery: 'hello' })
    expect(result.searchQuery).toBe('hello')
  })

  test('content-like object searchQuery passes', () => {
    const result = RepresentationOptionsSchema.parse({
      searchQuery: {
        id: 'msg-1',
        content: 'hello world',
        created_at: '2024-01-01T00:00:00Z',
        peer_id: 'peer-1',
        session_id: 'session-1',
        token_count: 2,
        workspace_id: 'ws-1',
        metadata: {},
      },
    })
    expect(result.searchQuery).toBeDefined()
  })

  test('whitespace-only string searchQuery throws', () => {
    expect(() =>
      RepresentationOptionsSchema.parse({ searchQuery: '   ' })
    ).toThrow(ZodError)
  })

  test('whitespace-only object content searchQuery throws', () => {
    expect(() =>
      RepresentationOptionsSchema.parse({
        searchQuery: { content: '   ' },
      })
    ).toThrow(ZodError)
  })

  test('invalid object searchQuery throws', () => {
    expect(() =>
      RepresentationOptionsSchema.parse({
        searchQuery: { foo: 'bar' },
      })
    ).toThrow(ZodError)
  })

  test('numeric searchQuery throws', () => {
    expect(() =>
      RepresentationOptionsSchema.parse({
        searchQuery: 42,
      })
    ).toThrow(ZodError)
  })

  test('unknown field throws (strict)', () => {
    expect(() =>
      RepresentationOptionsSchema.parse({
        searchQuery: 'hello',
        typo: true,
      })
    ).toThrow(ZodError)
  })
})

// =============================================================================
// FileUploadSchema
// =============================================================================

describe('FileUploadSchema', () => {
  test('Blob upload passes', () => {
    const result = FileUploadSchema.parse({
      file: new Blob(['hello'], { type: 'text/plain' }),
      peer: 'peer-1',
    })

    expect(result.file).toBeInstanceOf(Blob)
  })

  test('custom upload object passes', () => {
    const result = FileUploadSchema.parse({
      file: {
        filename: 'test.txt',
        content: new TextEncoder().encode('hello'),
        content_type: 'text/plain',
      },
      peer: 'peer-1',
    })

    expect(result.file).toBeDefined()
  })

  test('custom upload object accepts Buffer content', () => {
    const result = FileUploadSchema.parse({
      file: {
        filename: 'test.txt',
        content: Buffer.from('hello'),
        content_type: 'text/plain',
      },
      peer: 'peer-1',
    })

    expect(result.file).toBeDefined()
  })

  test('top-level Uint8Array throws', () => {
    expect(() =>
      FileUploadSchema.parse({
        file: new Uint8Array([1, 2, 3]),
        peer: 'peer-1',
      })
    ).toThrow(ZodError)
  })

  test('top-level Buffer throws', () => {
    expect(() =>
      FileUploadSchema.parse({
        file: Buffer.from('hello'),
        peer: 'peer-1',
      })
    ).toThrow(ZodError)
  })

  test('arbitrary object throws', () => {
    expect(() =>
      FileUploadSchema.parse({
        file: { filename: 'test.txt' },
        peer: 'peer-1',
      })
    ).toThrow(ZodError)
  })
})

describe('PeerAdditionToApiSchema joinedAt', () => {
  test('sends joinedAt as joined_at, alone or with other settings', () => {
    const joinedAt = '2020-01-01T00:00:00Z'
    expect(
      PeerAdditionToApiSchema.parse([
        ['alice', { joinedAt }],
        [{ id: 'bob' }, { observeMe: false, joinedAt }],
        'carol',
      ])
    ).toEqual({
      alice: { joined_at: joinedAt },
      bob: { observe_me: false, joined_at: joinedAt },
      carol: {},
    })
    // A lone [peer, config] tuple is one entry, not a list of two peers.
    expect(PeerAdditionToApiSchema.parse(['alice', { joinedAt }])).toEqual({
      alice: { joined_at: joinedAt },
    })
  })
})

describe('ingestRecordToApi linkable', () => {
  const record = {
    source: 'granola',
    sourceInstance: 'default',
    sourceId: 'turn-1',
    createdAt: '2026-11-04T10:00:00Z',
    content: "We'll ship it Friday.",
  }

  test('sends an account marked unlinkable', () => {
    const api = ingestRecordToApi({
      ...record,
      author: { id: 'room:1', name: 'Product Sync (room)', linkable: false },
    }) as { author: Record<string, unknown> }
    expect(api.author.linkable).toBe(false)
  })

  test('leaves linkable out when it is not set', () => {
    const api = ingestRecordToApi({
      ...record,
      author: { id: 'u1', name: 'Alex' },
    }) as { author: Record<string, unknown> }
    expect(api.author.linkable).toBeUndefined()
  })
})
