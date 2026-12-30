import {
  BadRequestError,
  HonchoError,
  NotFoundError,
  type PageResponse,
  UnprocessableEntityError,
  type WorkspaceResponse,
} from '@honcho-ai/sdk'
import type { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js'
import { z } from 'zod'
import { resolveWorkspaceId } from '../config.js'
import type { ToolContext } from '../types.js'
import {
  errorResult,
  failedResult,
  formatMessages,
  isTokenRejected,
  textResult,
  workspaceIdSchema,
} from '../types.js'

/**
 * Admin-only routes return 401/403 to a scoped API key; say so. A rejected
 * OAuth token is a different failure and goes through `failedResult`.
 */
function adminResult(ctx: ToolContext, prefix: string, e: unknown) {
  if (isTokenRejected(e, ctx.config.apiKey)) return failedResult(ctx, prefix, e)
  const message = e instanceof Error ? e.message : String(e)
  const denied =
    e instanceof HonchoError && (e.status === 401 || e.status === 403)
  if (!denied) return errorResult(`${prefix}: ${message}`)
  return errorResult(
    `${prefix}: ${message}. This operation is only possible with an admin API key.`
  )
}

function formatWorkspace(workspace: WorkspaceResponse) {
  return {
    id: workspace.id,
    metadata: workspace.metadata ?? {},
    created_at: workspace.created_at,
  }
}

export function register(server: McpServer, ctx: ToolContext) {
  // ── inspect_workspace ───────────────────────────────────────────────
  server.registerTool(
    'inspect_workspace',
    {
      annotations: {
        title: 'Inspect Workspace',
        readOnlyHint: true,
        destructiveHint: false,
        openWorldHint: false,
      },
      description: [
        'Inspect a workspace at a glance.',
        'Aggregates workspace metadata, configuration, peer IDs, and session IDs.',
        'Returns the first page of peers/sessions with total counts.',
      ].join('\n'),
      inputSchema: {
        workspace_id: workspaceIdSchema(ctx),
      },
    },
    async ({ workspace_id }) => {
      try {
        const honcho = ctx.readerFor(workspace_id)
        const [metadata, configuration, peerPage, sessionPage] =
          await Promise.all([
            honcho.getMetadata(),
            honcho.getConfiguration(),
            honcho.peers(),
            honcho.sessions(),
          ])

        return textResult({
          workspace_id: honcho.workspaceId,
          metadata,
          configuration,
          peer_count: peerPage.total,
          peers: peerPage.items.map((p) => ({ id: p.id })),
          session_count: sessionPage.total,
          sessions: sessionPage.items.map((s) => ({ id: s.id })),
        })
      } catch (e) {
        return failedResult(ctx, `Failed to inspect workspace`, e)
      }
    }
  )

  // ── get_workspace_outline ───────────────────────────────────────────
  server.registerTool(
    'get_workspace_outline',
    {
      annotations: {
        title: 'Get Workspace Outline',
        readOnlyHint: true,
        destructiveHint: false,
        openWorldHint: false,
      },
      description: [
        'Get a short map of who and what is in a workspace: its recently active peers, scopes, and sessions, with counts and times.',
        'Use this first, when you do not yet know which peer, scope, or session IDs to ask about; then read them with the other tools.',
        'Holds IDs and counts only, never message content. Returns about 500 tokens of text.',
        'Needs a workspace or admin key.',
      ].join('\n'),
      inputSchema: {
        workspace_id: workspaceIdSchema(ctx),
      },
    },
    async ({ workspace_id }) => {
      const prefix = 'Failed to get workspace outline'
      try {
        const honcho = ctx.readerFor(workspace_id)
        const outline = await honcho.http.get<{ content: string }>(
          `/v3/workspaces/${honcho.workspaceId}/outline`
        )
        return textResult(outline.content)
      } catch (e) {
        // The web framework's own 404, for a route it doesn't have. A missing
        // workspace names the workspace instead.
        if (e instanceof NotFoundError && e.message === 'Not Found') {
          return errorResult(
            `${prefix}: this Honcho server doesn't have workspace outlines. Upgrade it to use this tool.`
          )
        }
        return failedResult(ctx, prefix, e)
      }
    }
  )

  // ── list_workspaces ─────────────────────────────────────────────────
  server.registerTool(
    'list_workspaces',
    {
      annotations: {
        title: 'List Workspaces',
        readOnlyHint: true,
        destructiveHint: false,
        openWorldHint: false,
      },
      description: [
        'List workspaces accessible to the current credentials (paginated).',
        'Skip this if the connection already set X-Honcho-Workspace-ID — that header is the workspace; omit workspace_id on other tools.',
        "Use this only when the header is unset and you don't already know the workspace ID.",
        "Returns each workspace's id, metadata, and created_at. If none fit, call create_workspace.",
      ].join('\n'),
      inputSchema: {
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
      },
    },
    async ({ page, size }) => {
      try {
        const result = await ctx.unscoped.http.post<
          PageResponse<WorkspaceResponse>
        >('/v3/workspaces/list', {
          body: {},
          query: { page, size },
        })
        return textResult({
          workspaces: result.items.map(formatWorkspace),
          total: result.total,
          page: result.page,
          pages: result.pages,
        })
      } catch (e) {
        return adminResult(ctx, 'Failed to list workspaces', e)
      }
    }
  )

  // ── create_workspace ────────────────────────────────────────────────
  server.registerTool(
    'create_workspace',
    {
      annotations: {
        title: 'Create Workspace',
        readOnlyHint: false,
        destructiveHint: false,
        openWorldHint: false,
      },
      description: [
        'Get or create a workspace with the given ID.',
        'Skip this if the connection already set X-Honcho-Workspace-ID — that header pins the workspace without a create call.',
        'Use this only when the header is unset and list_workspaces has no suitable workspace.',
        'Optional metadata helps future list_workspaces calls identify what the workspace is for.',
        'Returns the workspace id, metadata, and created_at.',
      ].join('\n'),
      inputSchema: {
        workspace_id: workspaceIdSchema(ctx),
        metadata: z
          .looseObject({})
          .optional()
          .describe(
            'Optional key-value metadata to store on the workspace (e.g. project, purpose).'
          ),
      },
    },
    async ({ workspace_id, metadata }) => {
      try {
        const id = resolveWorkspaceId(ctx.config, workspace_id)
        const workspace = await ctx.unscoped.http.post<WorkspaceResponse>(
          '/v3/workspaces',
          {
            body: {
              id,
              metadata,
            },
          }
        )
        return textResult(formatWorkspace(workspace))
      } catch (e) {
        return adminResult(ctx, 'Failed to create workspace', e)
      }
    }
  )

  // ── search ────────────────────────────────────────────────────────
  server.registerTool(
    'search',
    {
      annotations: {
        title: 'Search Workspace',
        readOnlyHint: true,
        destructiveHint: false,
        openWorldHint: false,
      },
      description: [
        "Semantic search across messages and, when peer_id is given, that peer's saved conclusions.",
        'Message scope is determined by which optional params are provided:',
        '- No scope params: search all messages in the workspace.',
        '- peer_id only: search messages authored by that peer across all sessions.',
        '- session_id only: search messages within that session.',
        "- scope: search messages in that scope's member sessions (optionally narrowed to peer_id's messages). Not combinable with session_id.",
        'Conclusions require peer_id (self-conclusions are searched; conclusion IDs are usable with delete_conclusion).',
        'Returns {messages, conclusions}.',
      ].join('\n'),
      inputSchema: {
        workspace_id: workspaceIdSchema(ctx),
        query: z.string().describe('Search query.'),
        peer_id: z
          .string()
          .optional()
          .describe('Optional: scope search to messages by this peer.'),
        session_id: z
          .string()
          .optional()
          .describe('Optional: scope search to messages in this session.'),
        scope: z
          .string()
          .optional()
          .describe(
            "Optional: restrict message search to this scope's member sessions. A scope with no members matches nothing. Mutually exclusive with session_id."
          ),
        message_limit: z
          .number()
          .optional()
          .describe('Optional: max message results (1-100, default 10).'),
        message_filters: z
          .looseObject({})
          .optional()
          .describe(
            'Optional: filters for the message search, e.g. {"created_at": {"gte": "2026-01-01"}}. See https://honcho.dev/docs/v3/documentation/features/advanced/using-filters'
          ),
        conclusion_top_k: z
          .number()
          .optional()
          .describe('Optional: max conclusion results (default 10).'),
        conclusion_filters: z
          .looseObject({})
          .optional()
          .describe(
            'Optional: filters for the conclusion search, e.g. {"level": ["deductive", "inductive"]} to only return conclusions derived during dreaming. Levels: explicit (extracted directly from messages), deductive, inductive, contradiction. The session_id param does not scope conclusions; use {"session_id": ...} here for that.'
          ),
      },
    },
    async ({
      workspace_id,
      query,
      peer_id,
      session_id,
      scope,
      message_limit,
      message_filters,
      conclusion_top_k,
      conclusion_filters,
    }) => {
      if (scope !== undefined && session_id) {
        return errorResult(
          'Search failed: `scope` and `session_id` are mutually exclusive — a scope already names a set of sessions.'
        )
      }
      try {
        const honcho = ctx.readerFor(workspace_id)
        const peer = peer_id ? await honcho.peer(peer_id) : null
        const messageOptions = {
          filters: message_filters,
          limit: message_limit,
        }

        const searchMessages = async () => {
          if (scope !== undefined) {
            // The scope-aware route is workspace-level; a peer narrows it via
            // the message filter rather than the peer-level search route.
            return honcho.search(query, {
              ...messageOptions,
              scope,
              filters: peer_id
                ? { ...message_filters, peer_id }
                : message_filters,
            })
          }
          if (session_id) {
            const session = await honcho.session(session_id)
            return session.search(query, messageOptions)
          }
          if (peer) {
            return peer.search(query, messageOptions)
          }
          return honcho.search(query, messageOptions)
        }

        // Conclusion search needs an (observer, observed) pair, so it only
        // runs when peer_id is given.
        const searchConclusions = async () => {
          if (!peer) {
            return []
          }
          try {
            return await peer.conclusions.query(
              query,
              conclusion_top_k,
              undefined,
              conclusion_filters
            )
          } catch (e) {
            if (
              conclusion_filters &&
              (e instanceof BadRequestError ||
                e instanceof UnprocessableEntityError)
            ) {
              throw e
            }
            return []
          }
        }

        const [messages, conclusions] = await Promise.all([
          searchMessages(),
          searchConclusions(),
        ])
        return textResult({
          messages: formatMessages(messages),
          conclusions: conclusions.map((c) => ({
            id: c.id,
            content: c.content,
            level: c.level,
            created_at: c.createdAt,
          })),
        })
      } catch (e) {
        return failedResult(ctx, `Search failed`, e)
      }
    }
  )

  // ── workspace_chat ──────────────────────────────────────────────
  server.registerTool(
    'workspace_chat',
    {
      annotations: {
        title: 'Ask About a Workspace',
        readOnlyHint: true,
        destructiveHint: false,
        openWorldHint: false,
      },
      description: [
        "Ask a natural-language question about the whole workspace and get an answer from Honcho's reasoning system.",
        'Reasons across ALL peers and their conclusions — use for cross-peer analysis, common themes, or questions not tied to one peer.',
        'For questions about a single peer, use `chat` instead.',
        "Returns a natural-language answer, or 'None' if no relevant information exists.",
        'With `include_evidence`, returns an object instead: the answer plus what the agent read to produce it.',
      ].join('\n'),
      inputSchema: {
        workspace_id: workspaceIdSchema(ctx),
        query: z.string().describe('Natural-language question.'),
        session_id: z
          .string()
          .optional()
          .describe('Optional: scope the query to a specific session.'),
        scope: z
          .union([z.string(), z.array(z.string()).max(100)])
          .optional()
          .describe(
            "Optional: confine recall to a scope. A single scope name answers from that scope's own reasoned view (all conclusion levels). A list of scope names is an allowlist: explicit conclusions from the union of their sessions only."
          ),
        reasoning_level: z
          .enum(['minimal', 'low', 'medium', 'high', 'max'])
          .optional()
          .describe('Reasoning effort. Higher = more detailed but slower.'),
        include_evidence: z
          .boolean()
          .optional()
          .describe(
            'Return what the answer was built from: the conclusions and messages the agent read and the tools it called. Collated from what the agent accessed rather than reported by the model, so it over-reports — a listed conclusion was read, which is not proof the answer leaned on it. Costs no extra model tokens.'
          ),
      },
    },
    async ({
      workspace_id,
      query,
      session_id,
      scope,
      reasoning_level,
      include_evidence,
    }) => {
      try {
        const client = ctx.readerFor(workspace_id)
        const options = {
          session: session_id,
          scope,
          reasoningLevel: reasoning_level,
        }
        if (!include_evidence) {
          const result = await client.chat(query, options)
          return textResult(result ?? 'None')
        }
        const { content, evidence } = await client.chat(query, {
          ...options,
          includeEvidence: true,
        })
        return textResult({ content: content ?? 'None', evidence })
      } catch (e) {
        return failedResult(ctx, `Workspace chat failed`, e)
      }
    }
  )

  // ── get_metadata ──────────────────────────────────────────────────
  server.registerTool(
    'get_metadata',
    {
      annotations: {
        title: 'Get Metadata',
        readOnlyHint: true,
        destructiveHint: false,
        openWorldHint: false,
      },
      description: [
        'Get metadata for a resource. Scope is determined by which optional params are provided:',
        '- No scope params: get workspace metadata.',
        '- peer_id only: get peer metadata.',
        '- session_id only: get session metadata.',
      ].join('\n'),
      inputSchema: {
        workspace_id: workspaceIdSchema(ctx),
        peer_id: z
          .string()
          .optional()
          .describe('Optional: get metadata for this peer.'),
        session_id: z
          .string()
          .optional()
          .describe('Optional: get metadata for this session.'),
      },
    },
    async ({ workspace_id, peer_id, session_id }) => {
      try {
        const honcho = ctx.readerFor(workspace_id)
        let metadata: Record<string, unknown>
        if (session_id) {
          metadata = await honcho.sessionMetadata(session_id)
        } else if (peer_id) {
          metadata = await honcho.peerMetadata(peer_id)
        } else {
          metadata = await honcho.getMetadata()
        }
        return textResult(metadata)
      } catch (e) {
        return failedResult(ctx, `Failed to get metadata`, e)
      }
    }
  )

  // ── set_metadata ──────────────────────────────────────────────────
  server.registerTool(
    'set_metadata',
    {
      annotations: {
        title: 'Set Metadata',
        readOnlyHint: false,
        destructiveHint: true,
        openWorldHint: false,
      },
      description: [
        'Set metadata for a resource. Overwrites existing metadata.',
        'Scope is determined by which optional params are provided:',
        '- No scope params: set workspace metadata.',
        '- peer_id only: set peer metadata.',
        '- session_id only: set session metadata.',
      ].join('\n'),
      inputSchema: {
        workspace_id: workspaceIdSchema(ctx),
        metadata: z
          .looseObject({})
          .describe('Key-value pairs to set as metadata.'),
        peer_id: z
          .string()
          .optional()
          .describe('Optional: set metadata for this peer.'),
        session_id: z
          .string()
          .optional()
          .describe('Optional: set metadata for this session.'),
      },
    },
    async ({ workspace_id, metadata, peer_id, session_id }) => {
      try {
        const honcho = ctx.clientFor(workspace_id)
        if (session_id) {
          const session = await honcho.session(session_id)
          await session.setMetadata(metadata)
          return textResult('Session metadata set successfully')
        } else if (peer_id) {
          const peer = await honcho.peer(peer_id)
          await peer.setMetadata(metadata)
          return textResult('Peer metadata set successfully')
        } else {
          await honcho.setMetadata(metadata)
          return textResult('Workspace metadata set successfully')
        }
      } catch (e) {
        return failedResult(ctx, `Failed to set metadata`, e)
      }
    }
  )
}
