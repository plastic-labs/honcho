/**
 * Single entry point for every hook. hooks.json runs
 * `node ${PLUGIN_ROOT}/dist/hook.mjs <event>`; the event name picks the
 * handler. Any failure exits 0 with no output, so memory never blocks the agent.
 */
import { log } from './common.js'
import { sessionStart } from './session-start.js'
import { userPromptSubmit } from './user-prompt-submit.js'

const HARD_DEADLINE_MS = 10_000

const handlers: Record<string, () => Promise<void>> = {
  'session-start': sessionStart,
  'user-prompt-submit': userPromptSubmit,
}

const event = process.argv[2] ?? ''
const handler = handlers[event]
if (!handler) {
  console.error(
    `agent-plugin-honcho: unknown hook "${event}" (expected one of ${Object.keys(handlers).join(', ')})`
  )
  process.exit(0)
}

// Last resort if a request outlives its own timeout: the agent never waits on memory.
setTimeout(() => process.exit(0), HARD_DEADLINE_MS).unref()

handler()
  .catch((e) =>
    log(event, `failed: ${e instanceof Error ? e.message : String(e)}`)
  )
  .finally(() => process.exit(0))
