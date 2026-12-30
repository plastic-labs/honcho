import type { Message } from '@honcho-ai/sdk'
import type { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js'
import { z } from 'zod'
import { confirmSchema, previewResult } from '../deletion.js'
import type { ToolContext } from '../types.js'
import {
  failedResult,
  formatMessage,
  formatMessages,
  formatSessionSummaries,
  textResult,
  workspaceIdSchema,
} from '../types.js'

/** The receipt the get_receipt route returns, as the server sends it. */
interface WriteReceiptResponse {
  id: string
  created_at: string
  status: 'pending' | 'applied' | 'failed' | 'erased'
  entries: {
    kind: 'representation' | 'summary_short' | 'summary_long'
    observer: string | null
    observed: string | null
    status: 'pending' | 'applied' | 'failed' | 'cancelled'
    error: string | null
    completed_at: string | null
    erased: boolean
  }[]
}

/** Session and receipt ids go into the route path, so only id characters pass. */
const resourceIdSchema = z
  .string()
  .min(1)
  .regex(/^[A-Za-z0-9_-]+$/, 'Only letters, numbers, underscores, and hyphens')

const RECEIPT_HINT =
  "Pass receipt_id to get_receipt to check whether this write's background work has been stored."

/**
 * The receipt id of one write: every message it created carries the same one.
 * Read structurally so this compiles against SDKs that predate the field,
 * which report null.
 */
export function writeReceiptId(messages: Message[]): string | null {
  const [first] = messages as (Message & { receiptId?: string | null })[]
  return first?.receiptId ?? null
}

export function register(server: McpServer, ctx: ToolContext) {
  // ── create_session ──────────────────────────────────────────────────
  server.registerTool(
    'create_session',
    {
      annotations: {
        title: 'Create Session',
        readOnlyHint: false,
        destructiveHint: false,
        openWorldHint: false,
      },
      description: [
        'Get or create a session with the given ID.',
        'Use this to create or get a session with the given ID.',
        "Optionally join scopes at creation: each named scope is created if missing, and an existing session's messages are backfilled asynchronously (see get_scope_status).",
        'Returns the session ID.',
      ].join('\n'),
      inputSchema: {
        workspace_id: workspaceIdSchema(ctx),
        session_id: z.string().describe('Unique identifier for the session.'),
        scopes: z
          .array(z.string())
          .min(1)
          .max(100)
          .optional()
          .describe(
            'Optional: scope names this session should join (max 100). Equivalent to create_session followed by add_sessions_to_scope for each.'
          ),
      },
    },
    async ({ workspace_id, session_id, scopes }) => {
      try {
        const session = await ctx
          .clientFor(workspace_id)
          .session(session_id, scopes ? { scopes } : undefined)
        return textResult({ session_id: session.id })
      } catch (e) {
        return failedResult(ctx, `Failed to create session`, e)
      }
    }
  )

  // ── list_sessions ───────────────────────────────────────────────────
  server.registerTool(
    'list_sessions',
    {
      annotations: {
        title: 'List Sessions',
        readOnlyHint: true,
        destructiveHint: false,
        openWorldHint: false,
      },
      description: [
        'List sessions in the given workspace (paginated).',
        'Use this to discover existing conversations.',
        'Returns session IDs with pagination metadata; pass page/size to walk past the first page.',
      ].join('\n'),
      inputSchema: {
        workspace_id: workspaceIdSchema(ctx),
        page: z
          .number()
          .int()
          .min(1)
          .optional()
          .describe('Page number (1-indexed).'),
        size: z
          .number()
          .int()
          .min(1)
          .max(100)
          .optional()
          .describe('Results per page (max 100).'),
        reverse: z.boolean().optional().describe('Newest first when true.'),
      },
    },
    async ({ workspace_id, page: pageNum, size, reverse }) => {
      try {
        const page = await ctx
          .readerFor(workspace_id)
          .sessions({ page: pageNum, size, reverse })
        return textResult({
          sessions: page.items.map((s) => ({ id: s.id })),
          total: page.total,
          page: page.page,
          pages: page.pages,
        })
      } catch (e) {
        return failedResult(ctx, `Failed to list sessions`, e)
      }
    }
  )

  // ── delete_session ──────────────────────────────────────────────────
  server.registerTool(
    'delete_session',
    {
      annotations: {
        title: 'Delete Session',
        readOnlyHint: false,
        destructiveHint: true,
        openWorldHint: false,
      },
      description: [
        'Delete a session, all its messages, and the conclusions Honcho drew from them, including conclusions elsewhere that rest on those.',
        'This cannot be undone. Without confirm: true, nothing is deleted and the result says how much would be.',
      ].join('\n'),
      inputSchema: {
        workspace_id: workspaceIdSchema(ctx),
        session_id: z.string().describe('The session to delete.'),
        confirm: confirmSchema,
      },
    },
    async ({ workspace_id, session_id, confirm }) => {
      try {
        const honcho = ctx.clientFor(workspace_id)
        if (!confirm) {
          return await previewResult(
            honcho,
            `/v3/workspaces/${honcho.workspaceId}/sessions/${encodeURIComponent(session_id)}`
          )
        }
        const session = await honcho.session(session_id)
        await session.delete()
        return textResult('Session deleted successfully')
      } catch (e) {
        return failedResult(ctx, `Failed to delete session`, e)
      }
    }
  )

  // ── clone_session ───────────────────────────────────────────────────
  server.registerTool(
    'clone_session',
    {
      annotations: {
        title: 'Clone Session',
        readOnlyHint: false,
        destructiveHint: false,
        openWorldHint: false,
      },
      description: [
        'Clone a session, optionally up to a specific message.',
        'Use this to fork a conversation — e.g. to explore a different branch.',
        'Returns the new cloned session ID.',
      ].join('\n'),
      inputSchema: {
        workspace_id: workspaceIdSchema(ctx),
        session_id: z.string().describe('The session to clone.'),
        message_id: z
          .string()
          .optional()
          .describe(
            'Optional: clone only up to and including this message. Omit to clone everything.'
          ),
      },
    },
    async ({ workspace_id, session_id, message_id }) => {
      try {
        const session = await ctx.clientFor(workspace_id).session(session_id)
        const cloned = await session.clone(message_id)
        return textResult({ session_id: cloned.id })
      } catch (e) {
        return failedResult(ctx, `Failed to clone session`, e)
      }
    }
  )

  // ── add_peers_to_session ────────────────────────────────────────────
  server.registerTool(
    'add_peers_to_session',
    {
      annotations: {
        title: 'Add Peers to Session',
        readOnlyHint: false,
        destructiveHint: false,
        openWorldHint: false,
      },
      description: [
        'Add one or more peers to a session.',
        'Use this to bring participants into a conversation.',
      ].join('\n'),
      inputSchema: {
        workspace_id: workspaceIdSchema(ctx),
        session_id: z.string().describe('The session to add peers to.'),
        peers: z
          .array(
            z.union([
              z.string().describe('Peer ID with default config.'),
              z
                .object({
                  peer_id: z.string().describe('Peer ID.'),
                  observe_me: z
                    .boolean()
                    .nullable()
                    .optional()
                    .describe(
                      "Whether this peer's messages trigger derivation in this session."
                    ),
                  observe_others: z
                    .boolean()
                    .nullable()
                    .optional()
                    .describe(
                      "Whether this peer observes other peers' messages in this session."
                    ),
                })
                .describe('Peer with per-session config.'),
            ])
          )
          .describe(
            'Peers to add — plain IDs or objects with per-session config.'
          ),
      },
    },
    async ({ workspace_id, session_id, peers }) => {
      try {
        const honcho = ctx.clientFor(workspace_id)
        const session = await honcho.session(session_id)
        const additions = peers.map((p) => {
          if (typeof p === 'string') return p
          const config: {
            observeMe?: boolean | null
            observeOthers?: boolean | null
          } = {}
          if (p.observe_me !== undefined) config.observeMe = p.observe_me
          if (p.observe_others !== undefined)
            config.observeOthers = p.observe_others
          return Object.keys(config).length > 0
            ? ([p.peer_id, config] as [string, typeof config])
            : p.peer_id
        })
        await session.addPeers(additions)
        return textResult('Peers added to session successfully')
      } catch (e) {
        return failedResult(ctx, `Failed to add peers`, e)
      }
    }
  )

  // ── remove_peers_from_session ───────────────────────────────────────
  server.registerTool(
    'remove_peers_from_session',
    {
      annotations: {
        title: 'Remove Peers from Session',
        readOnlyHint: false,
        destructiveHint: true,
        openWorldHint: false,
      },
      description: [
        'Remove one or more peers from a session.',
        'Membership ends at the current time; messages the peer already wrote stay in the session, and its representation is not deleted.',
        'Scopes are not removed this way — use remove_session_from_scope.',
      ].join('\n'),
      inputSchema: {
        workspace_id: workspaceIdSchema(ctx),
        session_id: z.string().describe('The session to remove peers from.'),
        peer_ids: z.array(z.string()).describe('Peer IDs to remove.'),
      },
    },
    async ({ workspace_id, session_id, peer_ids }) => {
      try {
        const session = await ctx.clientFor(workspace_id).session(session_id)
        await session.removePeers(peer_ids)
        return textResult('Peers removed from session successfully')
      } catch (e) {
        return failedResult(ctx, `Failed to remove peers`, e)
      }
    }
  )

  // ── get_session_peers ───────────────────────────────────────────────
  server.registerTool(
    'get_session_peers',
    {
      annotations: {
        title: 'Get Session Peers',
        readOnlyHint: true,
        destructiveHint: false,
        openWorldHint: false,
      },
      description: [
        'Get all peers participating in a session.',
        'Use this to see who is in a conversation.',
        'Returns an array of peer IDs.',
      ].join('\n'),
      inputSchema: {
        workspace_id: workspaceIdSchema(ctx),
        session_id: z.string().describe('The session to query.'),
      },
    },
    async ({ workspace_id, session_id }) => {
      try {
        const session = await ctx.readerFor(workspace_id).session(session_id)
        const peers = await session.peers()
        return textResult(peers.map((p) => p.id))
      } catch (e) {
        return failedResult(ctx, `Failed to get session peers`, e)
      }
    }
  )

  // ── inspect_session ─────────────────────────────────────────────────
  server.registerTool(
    'inspect_session',
    {
      annotations: {
        title: 'Inspect Session',
        readOnlyHint: true,
        destructiveHint: false,
        openWorldHint: false,
      },
      description: [
        'Inspect a session at a glance.',
        'Aggregates peer IDs, message count, and available summaries.',
        'Returns a single JSON object.',
      ].join('\n'),
      inputSchema: {
        workspace_id: workspaceIdSchema(ctx),
        session_id: z.string().describe('The session to inspect.'),
      },
    },
    async ({ workspace_id, session_id }) => {
      try {
        const session = await ctx.readerFor(workspace_id).session(session_id)
        const [peers, messagePage, summaries] = await Promise.all([
          session.peers(),
          session.messages(),
          session.summaries(),
        ])

        return textResult({
          session_id,
          peers: peers.map((peer) => ({ id: peer.id })),
          message_count: messagePage.total,
          summaries: formatSessionSummaries(summaries),
        })
      } catch (e) {
        return failedResult(ctx, `Failed to inspect session`, e)
      }
    }
  )

  // ── add_messages_to_session ─────────────────────────────────────────
  server.registerTool(
    'add_messages_to_session',
    {
      annotations: {
        title: 'Add Messages to Session',
        readOnlyHint: false,
        destructiveHint: false,
        openWorldHint: false,
      },
      description: [
        'Add messages to a session from specific peers.',
        'Use this to record conversation turns. Each message must specify the peer_id of the author.',
        'Returns receipt_id, the write receipt of the background work this write queued: pass it to get_receipt to check whether that work has been stored. receipt_id is null when the server or the Honcho SDK this server runs predates receipts.',
      ].join('\n'),
      inputSchema: {
        workspace_id: workspaceIdSchema(ctx),
        session_id: z.string().describe('The session to add messages to.'),
        messages: z
          .array(
            z.object({
              peer_id: z.string().describe('Peer ID authoring this message.'),
              content: z.string().describe('Message text.'),
              metadata: z
                .looseObject({})
                .optional()
                .describe('Optional metadata.'),
            })
          )
          .describe('Messages to add.'),
      },
    },
    async ({ workspace_id, session_id, messages }) => {
      try {
        const honcho = ctx.clientFor(workspace_id)
        const session = await honcho.session(session_id)
        const peerCache = new Map<
          string,
          Awaited<ReturnType<typeof honcho.peer>>
        >()
        const sessionMessages = []
        for (const msg of messages) {
          let peer = peerCache.get(msg.peer_id)
          if (!peer) {
            peer = await honcho.peer(msg.peer_id)
            peerCache.set(msg.peer_id, peer)
          }
          sessionMessages.push(
            msg.metadata
              ? peer.message(msg.content, { metadata: msg.metadata })
              : peer.message(msg.content)
          )
        }
        const added = await session.addMessages(sessionMessages)
        const receiptId = writeReceiptId(added)
        return textResult({
          result: 'Messages added to session successfully',
          receipt_id: receiptId,
          ...(receiptId ? { next: RECEIPT_HINT } : {}),
        })
      } catch (e) {
        return failedResult(ctx, `Failed to add messages`, e)
      }
    }
  )

  // ── get_receipt ─────────────────────────────────────────────────────
  server.registerTool(
    'get_receipt',
    {
      annotations: {
        title: 'Get Write Receipt',
        readOnlyHint: true,
        destructiveHint: false,
        openWorldHint: false,
      },
      description: [
        'Get the write receipt of an add_messages_to_session call: what background work the write queued, and how each part ended.',
        'Use this to check whether Honcho has stored what it learned from your own write, rather than polling get_queue_status.',
        'Returns status, one entry per representation (observer and observed peer) and per session-summary tier, each with its own status, error, and completed_at.',
        'status is `pending` while any part is pending, then `applied`, or `failed` if any part failed. `applied` means the result is stored, not necessarily searchable yet. `erased` means the session was deleted.',
        'Receipts are deleted some days after their write; an unknown or expired receipt is an error (404).',
      ].join('\n'),
      inputSchema: {
        workspace_id: workspaceIdSchema(ctx),
        session_id: resourceIdSchema.describe(
          'The session the messages were written to.'
        ),
        receipt_id: resourceIdSchema
          .max(64)
          .describe('The receipt_id add_messages_to_session returned.'),
      },
    },
    async ({ workspace_id, session_id, receipt_id }) => {
      try {
        const honcho = ctx.readerFor(workspace_id)
        const receipt = await honcho.http.get<WriteReceiptResponse>(
          `/v3/workspaces/${honcho.workspaceId}/sessions/${session_id}/receipts/${receipt_id}`
        )
        return textResult(receipt)
      } catch (e) {
        return failedResult(ctx, `Failed to get receipt ${receipt_id}`, e)
      }
    }
  )

  // ── get_session_messages ────────────────────────────────────────────
  server.registerTool(
    'get_session_messages',
    {
      annotations: {
        title: 'Get Session Messages',
        readOnlyHint: true,
        destructiveHint: false,
        openWorldHint: false,
      },
      description: [
        'Get messages from a session (paginated), with optional metadata filtering.',
        'Use this to read the conversation history.',
        'Returns one page of messages with pagination metadata; pass page/size to walk past the first page.',
      ].join('\n'),
      inputSchema: {
        workspace_id: workspaceIdSchema(ctx),
        session_id: z.string().describe('The session to get messages from.'),
        filters: z
          .looseObject({})
          .optional()
          .describe('Optional metadata filter criteria.'),
        page: z
          .number()
          .int()
          .min(1)
          .optional()
          .describe('Page number (1-indexed).'),
        size: z
          .number()
          .int()
          .min(1)
          .max(100)
          .optional()
          .describe('Results per page (max 100).'),
        reverse: z.boolean().optional().describe('Newest first when true.'),
      },
    },
    async ({
      workspace_id,
      session_id,
      filters,
      page: pageNum,
      size,
      reverse,
    }) => {
      try {
        const session = await ctx.readerFor(workspace_id).session(session_id)
        const page = await session.messages({
          filters,
          page: pageNum,
          size,
          reverse,
        })
        return textResult({
          messages: formatMessages(page.items),
          total: page.total,
          page: page.page,
          pages: page.pages,
        })
      } catch (e) {
        return failedResult(ctx, `Failed to get messages`, e)
      }
    }
  )

  // ── get_session_message ─────────────────────────────────────────────
  server.registerTool(
    'get_session_message',
    {
      annotations: {
        title: 'Get Session Message',
        readOnlyHint: true,
        destructiveHint: false,
        openWorldHint: false,
      },
      description: [
        'Get a single message from a session by ID.',
        'Use this when you already know the message ID and need the exact record.',
        'Returns the message object.',
      ].join('\n'),
      inputSchema: {
        workspace_id: workspaceIdSchema(ctx),
        session_id: z.string().describe('The session the message belongs to.'),
        message_id: z.string().describe('The message ID to fetch.'),
      },
    },
    async ({ workspace_id, session_id, message_id }) => {
      try {
        const session = await ctx.readerFor(workspace_id).session(session_id)
        const message = await session.getMessage(message_id)
        return textResult(formatMessage(message))
      } catch (e) {
        return failedResult(ctx, `Failed to get message`, e)
      }
    }
  )

  // ── get_session_context ─────────────────────────────────────────────
  server.registerTool(
    'get_session_context',
    {
      annotations: {
        title: 'Get Session Context',
        readOnlyHint: true,
        destructiveHint: false,
        openWorldHint: false,
      },
      description: [
        'Get optimized context for a session, suitable for LLM prompts.',
        'Includes recent messages and an optional summary of older ones.',
        "Pass peer_target to also include that peer's representation and card, read from peer_perspective's view, from a scope's view (scope), or from the global view (neither).",
        'Use this to build a context window for the next LLM call.',
        'Returns messages, summary, session ID, and (with peer_target) peer_representation and peer_card.',
      ].join('\n'),
      inputSchema: {
        workspace_id: workspaceIdSchema(ctx),
        session_id: z.string().describe('The session to get context for.'),
        summary: z
          .boolean()
          .optional()
          .describe('Include a summary of older messages? Default: true.'),
        tokens: z
          .number()
          .optional()
          .describe('Target token budget for the context window.'),
        peer_target: z
          .string()
          .optional()
          .describe(
            'Optional: peer whose representation and card to include. Required by peer_perspective, scope, and limit_to_session.'
          ),
        peer_perspective: z
          .string()
          .optional()
          .describe(
            "Optional: read peer_target's representation from this observer peer's view. Mutually exclusive with scope."
          ),
        scope: z
          .string()
          .optional()
          .describe(
            "Optional: read peer_target's representation and card from what this scope observed. Mutually exclusive with peer_perspective; requires a workspace-level key."
          ),
        limit_to_session: z
          .boolean()
          .optional()
          .describe(
            "Optional: restrict peer_target's representation to conclusions from this session only."
          ),
      },
    },
    async ({
      workspace_id,
      session_id,
      summary,
      tokens,
      peer_target,
      peer_perspective,
      scope,
      limit_to_session,
    }) => {
      try {
        const session = await ctx.readerFor(workspace_id).session(session_id)
        const context = await session.context({
          summary,
          tokens,
          peerTarget: peer_target,
          peerPerspective: peer_perspective,
          scope,
          limitToSession: limit_to_session,
        })
        return textResult({
          session_id: context.sessionId,
          summary: context.summary,
          messages: formatMessages(context.messages),
          ...(peer_target
            ? {
                peer_representation: context.peerRepresentation,
                peer_card: context.peerCard,
              }
            : {}),
        })
      } catch (e) {
        return failedResult(ctx, `Failed to get context`, e)
      }
    }
  )
}
