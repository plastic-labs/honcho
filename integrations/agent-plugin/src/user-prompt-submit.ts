/**
 * UserPromptSubmit: record the user's prompt (secrets redacted). With
 * `promptContext: true` in `hosts.agent-plugin`, also return the conclusions
 * about the user that match the prompt. Never denies a prompt.
 */
import {
  emitContext,
  type HookContext,
  hostSettings,
  log,
  messageMetadata,
  readInput,
  record,
  setup,
  withTimeout,
} from './common.js'
import { redactSecrets } from './redact.js'

const BUDGET_MS = 4_000
const MAX_PROMPT_CHARS = 8_000
const SEARCH_TOP_K = 5

/** At most `max` UTF-16 units, never half a surrogate pair, which Honcho can't store. */
export function clip(text: string, max: number): string {
  const cut = text.slice(0, max)
  return /[\uD800-\uDBFF]$/.test(cut) ? cut.slice(0, -1) : cut
}

async function relevantConclusions(
  ctx: HookContext,
  query: string
): Promise<string | undefined> {
  const user = await ctx.honcho.peer(ctx.userPeerId)
  const found = await user.conclusions.query(query, SEARCH_TOP_K)
  const lines = found.map((c) => c.content.trim()).filter(Boolean)
  return lines.length
    ? `[Honcho memory] What Honcho knows about ${ctx.userPeerId} that matches this prompt:\n${lines.map((l) => `- ${l}`).join('\n')}`
    : undefined
}

export async function userPromptSubmit(): Promise<void> {
  const input = await readInput()
  const prompt = (input.prompt ?? '').trim()
  if (!prompt) return
  const s = await setup(input, 'user-prompt-submit')
  if (s.kind !== 'ready') return
  const { ctx } = s

  const content = clip(redactSecrets(prompt), MAX_PROMPT_CHARS)
  const recorded = withTimeout(
    record(
      ctx,
      ctx.userPeerId,
      content,
      messageMetadata('UserPromptSubmit', input)
    ).then(() => true),
    BUDGET_MS
  )
  const recall = hostSettings().promptContext
    ? withTimeout(relevantConclusions(ctx, content), BUDGET_MS)
    : Promise.resolve(undefined)
  const [done, context] = await Promise.all([recorded, recall])
  log(
    'user-prompt-submit',
    `${done ? `recorded ${content.length} chars` : 'upload timed out or failed'}${context ? ', added context' : ''}`
  )
  await emitContext(context)
}
