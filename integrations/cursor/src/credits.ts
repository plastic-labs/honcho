/** Out of credits: Honcho refuses messages with a 402. The next sessionStart passes the reason on. */
import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { configPath } from '@honcho-ai/harness-plugin-core'
import { HonchoError } from '@honcho-ai/sdk'

/** Honcho's own words, with the link to fix it, when the error is a 402. */
export function outOfCredits(error: unknown): string | undefined {
  if (!(error instanceof HonchoError) || error.status !== 402) return undefined
  return (
    error.message.replace(/^Payment required:\s*/, '') ||
    'The Honcho account is out of credits.'
  )
}

const pausePath = () => join(dirname(configPath()), 'cursor', 'paused')

/** Remember why the last message was refused, or forget it once one is saved. */
export function setPaused(reason?: string): void {
  rmSync(pausePath(), { force: true })
  if (!reason) return
  mkdirSync(dirname(pausePath()), { recursive: true })
  writeFileSync(pausePath(), reason)
}

export function pauseReason(): string | undefined {
  try {
    return readFileSync(pausePath(), 'utf8') || undefined
  } catch {
    return undefined
  }
}
