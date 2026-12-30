import type { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js'
import { z } from 'zod'
import type { ToolContext } from '../types.js'
import { failedResult, textResult, workspaceIdSchema } from '../types.js'

export function register(server: McpServer, ctx: ToolContext) {
  // ── create_peer ─────────────────────────────────────────────────────
  server.registerTool(
    'create_peer',
    {
      annotations: {
        title: 'Create Peer',
        readOnlyHint: false,
        destructiveHint: false,
        openWorldHint: false,
      },
      description: [
        'Get or create a peer with the given ID.',
        'Use this to register a new participant (user or agent) in the workspace.',
        'Returns the peer ID and any configuration that was set.',
      ].join('\n'),
      inputSchema: {
        workspace_id: workspaceIdSchema(ctx),
        peer_id: z.string().describe('Unique identifier for the peer.'),
        configuration: z
          .object({
            observeMe: z
              .boolean()
              .nullable()
              .optional()
              .describe(
                "Whether derivation tasks should be created for this peer's messages. Default: true."
              ),
          })
          .optional()
          .describe('Optional peer configuration.'),
      },
    },
    async ({ workspace_id, peer_id, configuration }) => {
      try {
        const peer = await ctx.clientFor(workspace_id).peer(peer_id, {
          configuration,
        })
        return textResult({
          peer_id: peer.id,
          configuration: peer.configuration,
        })
      } catch (e) {
        return failedResult(ctx, `Failed to create peer`, e)
      }
    }
  )

  // ── list_peers ──────────────────────────────────────────────────────
  server.registerTool(
    'list_peers',
    {
      annotations: {
        title: 'List Peers',
        readOnlyHint: true,
        destructiveHint: false,
        openWorldHint: false,
      },
      description: [
        'List peers in the given workspace (paginated).',
        'Use this to discover which users and agents exist.',
        'Returns peer IDs with pagination metadata; pass page/size to walk past the first page.',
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
          .peers({ page: pageNum, size, reverse })
        return textResult({
          peers: page.items.map((p) => ({ id: p.id })),
          total: page.total,
          page: page.page,
          pages: page.pages,
        })
      } catch (e) {
        return failedResult(ctx, `Failed to list peers`, e)
      }
    }
  )

  // ── chat ────────────────────────────────────────────────────────────
  server.registerTool(
    'chat',
    {
      annotations: {
        title: 'Ask About a Peer',
        readOnlyHint: true,
        destructiveHint: false,
        openWorldHint: false,
      },
      description: [
        "Ask a natural-language question about ONE peer and get an answer from Honcho's reasoning system.",
        "Requires `peer_id`. Answers from that peer's representation only — not the rest of the workspace.",
        'For cross-peer themes or questions not tied to one peer, use `workspace_chat`.',
        "Returns a natural-language answer, or 'None' if no relevant information exists.",
        'With `include_evidence`, returns an object instead: the answer plus what the agent read to produce it.',
      ].join('\n'),
      inputSchema: {
        workspace_id: workspaceIdSchema(ctx),
        peer_id: z.string().describe('The peer to query about.'),
        query: z.string().describe('Natural-language question.'),
        target_peer_id: z
          .string()
          .optional()
          .describe(
            'Optional: query what peer_id knows about this target peer instead of their global representation.'
          ),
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
        sessions: z
          .array(z.string())
          .max(1000)
          .optional()
          .describe(
            'Optional: allowlist of session IDs to confine recall to (explicit conclusions only). Use for an ad hoc boundary without provisioning a scope.'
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
      peer_id,
      query,
      target_peer_id,
      session_id,
      scope,
      sessions,
      reasoning_level,
      include_evidence,
    }) => {
      try {
        const peer = await ctx.readerFor(workspace_id).peer(peer_id)
        const options = {
          target: target_peer_id,
          session: session_id,
          scope,
          sessions,
          reasoningLevel: reasoning_level,
        }
        if (!include_evidence) {
          const result = await peer.chat(query, options)
          return textResult(result ?? 'None')
        }
        const response = await peer.chat(query, {
          ...options,
          includeEvidence: true,
        })
        // An SDK older than 2.5.0 ignores includeEvidence and resolves to the
        // bare answer string, which destructures to no content and no evidence.
        if (typeof response === 'string' || response === null) {
          throw new Error(
            "this server's Honcho SDK does not support include_evidence (needs @honcho-ai/sdk 2.5.0+)"
          )
        }
        const { content, evidence } = response
        return textResult({ content: content ?? 'None', evidence })
      } catch (e) {
        return failedResult(ctx, `Chat failed`, e)
      }
    }
  )

  // ── get_peer_card ───────────────────────────────────────────────────
  server.registerTool(
    'get_peer_card',
    {
      annotations: {
        title: 'Get Peer Card',
        readOnlyHint: true,
        destructiveHint: false,
        openWorldHint: false,
      },
      description: [
        'Get the peer card — a compact set of biographical facts about a peer.',
        'Use this when you need a quick summary of who someone is.',
        'Returns an array of fact strings, or null if no card exists yet.',
      ].join('\n'),
      inputSchema: {
        workspace_id: workspaceIdSchema(ctx),
        peer_id: z.string().describe('The observer peer.'),
        target_peer_id: z
          .string()
          .optional()
          .describe(
            "Optional: get this peer's card about the target instead of their own."
          ),
      },
    },
    async ({ workspace_id, peer_id, target_peer_id }) => {
      try {
        const peer = await ctx.readerFor(workspace_id).peer(peer_id)
        const card = await peer.getCard(target_peer_id)
        return textResult(card ?? 'No peer card found.')
      } catch (e) {
        return failedResult(ctx, `Failed to get peer card`, e)
      }
    }
  )

  // ── set_peer_card ───────────────────────────────────────────────────
  server.registerTool(
    'set_peer_card',
    {
      annotations: {
        title: 'Set Peer Card',
        readOnlyHint: false,
        destructiveHint: true,
        openWorldHint: false,
      },
      description: [
        'Set or update the peer card — a list of biographical facts about a peer.',
        'Use this to manually establish or correct facts about a peer.',
        'Returns the updated peer card.',
      ].join('\n'),
      inputSchema: {
        workspace_id: workspaceIdSchema(ctx),
        peer_id: z.string().describe('The observer peer.'),
        peer_card: z
          .array(z.string())
          .describe('Array of fact strings to set as the peer card.'),
        target_peer_id: z
          .string()
          .optional()
          .describe(
            "Optional: set this peer's card about the target instead of their own."
          ),
      },
    },
    async ({ workspace_id, peer_id, peer_card, target_peer_id }) => {
      try {
        const peer = await ctx.clientFor(workspace_id).peer(peer_id)
        const result = await peer.setCard(peer_card, target_peer_id)
        return textResult(result ?? 'Peer card set successfully')
      } catch (e) {
        return failedResult(ctx, `Failed to set peer card`, e)
      }
    }
  )

  // ── get_peer_context ────────────────────────────────────────────────
  server.registerTool(
    'get_peer_context',
    {
      annotations: {
        title: 'Get Peer Context',
        readOnlyHint: true,
        destructiveHint: false,
        openWorldHint: false,
      },
      description: [
        'Get comprehensive context for a peer — combines their representation (conclusions) and peer card.',
        'Use this when you need the full picture of what Honcho knows about someone.',
        'Returns an object with representation, peer_card, peer_id, and target_id.',
      ].join('\n'),
      inputSchema: {
        workspace_id: workspaceIdSchema(ctx),
        peer_id: z.string().describe('The observer peer.'),
        target_peer_id: z
          .string()
          .optional()
          .describe('Optional: get context about this target peer.'),
        search_query: z
          .string()
          .optional()
          .describe(
            'Optional: semantic search to filter relevant conclusions.'
          ),
        max_conclusions: z
          .number()
          .optional()
          .describe('Optional: max number of conclusions to include.'),
      },
    },
    async ({
      workspace_id,
      peer_id,
      target_peer_id,
      search_query,
      max_conclusions,
    }) => {
      try {
        const peer = await ctx.readerFor(workspace_id).peer(peer_id)
        const context = await peer.context({
          target: target_peer_id,
          searchQuery: search_query,
          maxConclusions: max_conclusions,
        })
        return textResult({
          peer_id: context.peerId,
          target_id: context.targetId,
          representation: context.representation,
          peer_card: context.peerCard,
        })
      } catch (e) {
        return failedResult(ctx, `Failed to get peer context`, e)
      }
    }
  )

  // ── get_representation ──────────────────────────────────────────────
  server.registerTool(
    'get_representation',
    {
      annotations: {
        title: 'Get Peer Representation',
        readOnlyHint: true,
        destructiveHint: false,
        openWorldHint: false,
      },
      description: [
        'Get the formatted representation for a peer — a text summary built from their conclusions.',
        'Use this when you want the textual representation without the peer card.',
        'Returns a formatted string of conclusions.',
      ].join('\n'),
      inputSchema: {
        workspace_id: workspaceIdSchema(ctx),
        peer_id: z.string().describe('The observer peer.'),
        target_peer_id: z
          .string()
          .optional()
          .describe('Optional: get representation about this target peer.'),
        session_id: z
          .string()
          .optional()
          .describe('Optional: scope to a specific session.'),
        scope: z
          .union([z.string(), z.array(z.string()).max(100)])
          .optional()
          .describe(
            "Optional: confine the representation to a scope. A single scope name reads that scope's own reasoned view (all conclusion levels). A list of scope names is an allowlist: explicit conclusions from the union of their sessions only."
          ),
        sessions: z
          .array(z.string())
          .max(1000)
          .optional()
          .describe(
            'Optional: allowlist of session IDs to confine the representation to (explicit conclusions only). Use for an ad hoc boundary without provisioning a scope.'
          ),
        search_query: z
          .string()
          .optional()
          .describe('Optional: semantic search to filter conclusions.'),
        max_conclusions: z
          .number()
          .optional()
          .describe('Optional: max number of conclusions.'),
      },
    },
    async ({
      workspace_id,
      peer_id,
      target_peer_id,
      session_id,
      scope,
      sessions,
      search_query,
      max_conclusions,
    }) => {
      try {
        const peer = await ctx.readerFor(workspace_id).peer(peer_id)
        const rep = await peer.representation({
          target: target_peer_id,
          session: session_id,
          scope,
          sessions,
          searchQuery: search_query,
          maxConclusions: max_conclusions,
        })
        return textResult(rep)
      } catch (e) {
        return failedResult(ctx, `Failed to get representation`, e)
      }
    }
  )
}
