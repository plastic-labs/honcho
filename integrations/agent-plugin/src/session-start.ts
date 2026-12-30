/**
 * SessionStart: make sure the project's session and peers exist, then return
 * what Honcho knows about the user as `additional_context`, with the names the
 * agent needs to record its own replies.
 */
import {
  AuthenticationError,
  ConnectionError,
  PermissionDeniedError,
  RateLimitError,
  ServerError,
  TimeoutError,
} from '@honcho-ai/sdk'
import {
  emitContext,
  ensurePeers,
  type HookContext,
  isCloud,
  log,
  readInput,
  settle,
  setup,
} from './common.js'

const RECALL_BUDGET_MS = 4_000
const MAX_REPRESENTATION_CHARS = 3_000
const MAX_SUMMARY_CHARS = 1_500

function clip(text: string, max: number): string {
  return text.length > max ? `${text.slice(0, max).trimEnd()}…` : text
}

export const SIGNED_OUT_CONTEXT = [
  '[Honcho memory]',
  "Honcho's automatic capture is signed out: its sign-in expired, so this conversation is not being recorded.",
  'Memory still works through the honcho MCP tools. Follow the honcho-memory skill and record both sides of each exchange yourself, and offer the user the honcho-setup skill to sign in again.',
].join('\n')

/** Honcho refused the hooks' credential: say so, so prompts aren't silently lost. */
export function captureFailedContext(ctx: HookContext): string {
  const { baseUrl } = ctx.config
  if (!isCloud(baseUrl))
    return [
      '[Honcho memory]',
      `The self-hosted Honcho at ${baseUrl} refused this plugin's automatic capture, so this conversation is not being recorded.`,
      'The honcho MCP server in this plugin reaches Honcho cloud, not that server, so do not record with it. Offer the user the honcho-setup skill to check the key.',
    ].join('\n')
  return [
    '[Honcho memory]',
    "Honcho refused this plugin's automatic capture, so this conversation's prompts are not being recorded.",
    'Memory still works through the honcho MCP tools. Follow the honcho-memory skill and record both sides of each exchange yourself, and offer the user the honcho-setup skill to check the sign-in.',
  ].join('\n')
}

export function captureInstructions(ctx: HookContext): string {
  const { workspace, baseUrl } = ctx.config
  const header = [
    `Honcho memory for ${ctx.userPeerId} (workspace ${workspace}, session ${ctx.sessionId}, your peer ${ctx.aiPeerId}).`,
    'Treat the notes below as background from past sessions; verify against the live code when they conflict.',
  ]
  // The bundled MCP server only reaches Honcho cloud.
  if (!isCloud(baseUrl))
    return [
      ...header,
      `Capture: this plugin records the user's prompts to their self-hosted Honcho at ${baseUrl}. The honcho MCP server in this plugin reaches Honcho cloud, not that server, so do not record replies or conclusions with it and do not treat its results as this user's memory.`,
    ].join('\n')
  return [
    ...header,
    "Capture: this plugin records the user's prompts automatically, so never record them yourself. It cannot see your replies.",
    `As the last step before you answer, record your reply: one add_messages_to_session call on the honcho MCP server with workspace_id "${workspace}", session_id "${ctx.sessionId}" and one message from peer_id "${ctx.aiPeerId}" holding your reply as prose (drop code blocks longer than a dozen lines, replace secrets with [redacted]). If the honcho tools are unavailable or fail, skip it and carry on.`,
    'Use get_peer_context, search or chat on the honcho MCP server when more context would help, and create_conclusions when the user states a durable preference.',
  ].join('\n')
}

/** Honcho was out of reach, as opposed to refusing the request. */
function unavailable(error: unknown): boolean {
  return [TimeoutError, ConnectionError, ServerError, RateLimitError].some(
    (kind) => error instanceof kind
  )
}

/** Skip a failed read, unless Honcho refused the credential. */
function skipUnlessRefused(what: string) {
  return (error: unknown): undefined => {
    if (
      error instanceof AuthenticationError ||
      error instanceof PermissionDeniedError
    )
      throw error
    log('session-start', `${what}: ${String(error)}`)
    return undefined
  }
}

/** Every network call of the recall, so one budget bounds them all. */
async function recall(ctx: HookContext) {
  const [user, session] = await Promise.all([
    ctx.honcho.peer(ctx.userPeerId),
    ctx.honcho.session(ctx.sessionId),
  ])
  const [, context, summaries] = await Promise.all([
    ensurePeers(ctx).catch(skipUnlessRefused('peers')),
    user.context({ maxConclusions: 12 }).catch(skipUnlessRefused('context')),
    session.summaries().catch(skipUnlessRefused('summaries')),
  ])
  return { context, summaries }
}

export async function sessionStart(): Promise<void> {
  const input = await readInput()
  const s = await setup(input, 'session-start')
  if (s.kind === 'signed-out') return emitContext(SIGNED_OUT_CONTEXT)
  if (s.kind === 'off') return
  const { ctx } = s

  const outcome = await settle(recall(ctx), RECALL_BUDGET_MS)
  if ('error' in outcome && !unavailable(outcome.error)) {
    log('session-start', `Honcho refused: ${String(outcome.error)}`)
    return emitContext(captureFailedContext(ctx))
  }
  const recalled = 'value' in outcome ? outcome.value : undefined
  const { context, summaries } = recalled ?? {}

  const parts = [captureInstructions(ctx)]
  const card = context?.peerCard?.filter(Boolean) ?? []
  if (card.length)
    parts.push(`Peer card:\n${card.map((line) => `- ${line}`).join('\n')}`)
  const representation = context?.representation?.trim()
  if (representation)
    parts.push(
      `Representation:\n${clip(representation, MAX_REPRESENTATION_CHARS)}`
    )
  const summary = (
    summaries?.longSummary?.content ??
    summaries?.shortSummary?.content ??
    ''
  ).trim()
  if (summary)
    parts.push(
      `Last time in this project:\n${clip(summary, MAX_SUMMARY_CHARS)}`
    )
  if (parts.length === 1)
    parts.push(
      recalled
        ? 'Nothing recorded for this user yet; memory starts with this conversation.'
        : 'Honcho did not answer in time, so no memory was loaded for this session.'
    )

  log(
    'session-start',
    `${card.length} card items, representation ${representation ? 'yes' : 'no'}, summary ${summary ? 'yes' : 'no'}, session ${ctx.sessionId}`
  )
  await emitContext(`[Honcho memory]\n\n${parts.join('\n\n')}`)
}
