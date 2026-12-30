/** Out of credits: Honcho refuses messages with a 402. Said once per conversation. */
import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { configPath } from '@honcho-ai/harness-plugin-core'
import { HonchoError } from '@honcho-ai/sdk'
import { sanitizeId } from './common.js'
import { HOST } from './names.js'

/** Honcho's own words, with the link to fix it, when the error is a 402. */
export function outOfCredits(error: unknown): string | undefined {
  if (!(error instanceof HonchoError) || error.status !== 402) return undefined
  return (
    error.message.replace(/^Payment required:\s*/, '') ||
    'The Honcho account is out of credits.'
  )
}

/** What to tell the agent when this conversation pauses or resumes; undefined when nothing changed. */
export function pauseContext(
  conversation: string | undefined,
  reason?: string
): string | undefined {
  const dir = process.env.PLUGIN_DATA || join(dirname(configPath()), HOST)
  const path = join(dir, `paused-${sanitizeId(conversation ?? '')}`)
  let before: string | undefined
  try {
    before = readFileSync(path, 'utf8')
  } catch {}
  if (before === reason) return undefined
  if (!reason) {
    rmSync(path, { force: true })
    return '[Honcho memory]\nHoncho is saving this conversation again. Messages from while it was paused were not saved. Tell the user so in one line, and record your replies again as before.'
  }
  mkdirSync(dir, { recursive: true })
  writeFileSync(path, reason)
  return `[Honcho memory]\nHoncho refused to save this prompt: ${reason}\nMemory is paused and this conversation is not being saved. Tell the user so in one line, with the link, at the start of your reply. Do not record your replies until you are told that Honcho is saving again.`
}
