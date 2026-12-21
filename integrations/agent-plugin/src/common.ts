/**
 * Shared plumbing for the portable hooks: config, Honcho client, naming,
 * stdin, output. Everything fails open: a hook that cannot run exits 0 with
 * nothing on stdout, which Agent Plugins reads as "no opinion".
 */
import { spawnSync } from 'node:child_process'
import { basename } from 'node:path'
import {
  type Credential,
  configPath,
  effectiveBlock,
  ensureFreshCredential,
  isCloud,
  loadConfig,
  type ResolvedConfig,
  readConfigFile,
  telemetryHeaders,
} from '@honcho-ai/harness-plugin-core'
import { Honcho, NotFoundError } from '@honcho-ai/sdk'
import { signInExpired } from './credential.js'
import {
  AI_PEER,
  HOST,
  legacy,
  PLUGIN_NAME,
  PLUGIN_VERSION,
  toPeerId,
} from './names.js'

export { AI_PEER, HOST, isCloud, PLUGIN_NAME, PLUGIN_VERSION }

/** Per request, so one slow call can't eat a hook's whole budget. */
const REQUEST_TIMEOUT_MS = 3_000
/** Once signed in, the hook exits by then whatever is still pending. */
const HARD_DEADLINE_MS = 10_000

/** The portable input. Every event has the first three; UserPromptSubmit adds `prompt`. */
export interface HookInput {
  hook_event_name?: string
  session_id?: string
  cwd?: string
  prompt?: string
}

export interface HookContext {
  config: ResolvedConfig
  honcho: Honcho
  userPeerId: string
  aiPeerId: string
  sessionId: string
}

export type Setup =
  | { kind: 'ready'; ctx: HookContext }
  | { kind: 'signed-out' }
  | { kind: 'off' }

export async function readInput(): Promise<HookInput> {
  try {
    const chunks: Buffer[] = []
    for await (const chunk of process.stdin) chunks.push(chunk as Buffer)
    const raw = Buffer.concat(chunks).toString('utf8')
    const parsed: unknown = raw.trim() ? JSON.parse(raw) : {}
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
      ? (parsed as HookInput)
      : {}
  } catch {
    return {}
  }
}

/** Session ids allow only letters, digits, `_` and `-`, and are lowercase. */
export function sanitizeId(value: string, fallback = 'default'): string {
  const cleaned = value
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, '-')
    .replace(/-{2,}/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 100)
  return cleaned || fallback
}

/** `owner-repo` from the project's git `origin` remote, or undefined. */
export function originSlug(root: string): string | undefined {
  try {
    const result = spawnSync(
      'git',
      ['-C', root, 'remote', 'get-url', 'origin'],
      {
        encoding: 'utf8',
        stdio: ['ignore', 'pipe', 'ignore'],
        timeout: 1_500,
      }
    )
    if (result.status !== 0) return undefined
    const match = result.stdout
      .trim()
      .match(/[:/]([^/:]+)\/([^/]+?)(?:\.git)?\/?$/)
    return match ? `${sanitizeId(match[1])}-${sanitizeId(match[2])}` : undefined
  } catch {
    return undefined
  }
}

/** One session per project, as the honcho-memory skill names it: `agent-<owner>-<repo>`, else `agent-<folder>`. */
export function sessionIdFor(cwd: string | undefined): string {
  if (!cwd) return 'agent-project'
  return `agent-${originSlug(cwd) ?? sanitizeId(basename(cwd), 'project')}`
}

export function log(hook: string, message: string): void {
  if (process.env.HONCHO_HOOK_DEBUG)
    console.error(`[${PLUGIN_NAME} ${hook}] ${message}`)
}

/** This plugin's own keys in `hosts.agent-plugin`, beside the shared ones. */
export function hostSettings(): { promptContext: boolean } {
  const block = effectiveBlock(readConfigFile(), HOST, legacy)
  return { promptContext: block.promptContext === true }
}

/** Like withTimeout, but tells a rejection apart from running out of time. */
export function settle<T>(
  promise: Promise<T>,
  ms: number
): Promise<{ value: T } | { error: unknown } | { timedOut: true }> {
  return new Promise((resolve) => {
    const timer = setTimeout(() => resolve({ timedOut: true }), ms)
    promise.then(
      (value) => {
        clearTimeout(timer)
        resolve({ value })
      },
      (error) => {
        clearTimeout(timer)
        resolve({ error })
      }
    )
  })
}

export function withTimeout<T>(
  promise: Promise<T>,
  ms: number
): Promise<T | undefined> {
  return new Promise((resolve) => {
    const timer = setTimeout(() => resolve(undefined), ms)
    promise.then(
      (v) => {
        clearTimeout(timer)
        resolve(v)
      },
      () => {
        clearTimeout(timer)
        resolve(undefined)
      }
    )
  })
}

/**
 * Resolve `hosts.agent-plugin` in `~/.honcho/config.json` (HONCHO_* env wins)
 * and a credential for it. `signed-out` means the sign-in expired; `off` means
 * there was never a credential, so the skills carry the whole memory loop.
 */
export async function setup(input: HookInput, hook: string): Promise<Setup> {
  const config = loadConfig({
    host: HOST,
    defaults: { aiPeer: AI_PEER },
    legacy,
  })
  // No timeout here: a refresh rotates the refresh token, so exiting before the
  // new grant is saved would sign the user out. The refresh bounds itself.
  const cred: Credential | null = await ensureFreshCredential({
    path: configPath(),
    host: HOST,
    baseUrl: config.baseUrl,
    legacy,
  }).catch(() => null)
  if (!cred) {
    log(hook, 'no credential; skipping')
    return { kind: 'off' }
  }
  if (signInExpired(cred)) {
    log(hook, `sign-in expired (${cred.error ?? 'no refresh token'})`)
    return { kind: 'signed-out' }
  }
  // Armed only after the credential step, so it never cuts a refresh short.
  setTimeout(() => process.exit(0), HARD_DEADLINE_MS).unref()
  const honcho = new Honcho({
    apiKey: cred.token,
    baseURL: config.baseUrl,
    workspaceId: config.workspace,
    timeout: REQUEST_TIMEOUT_MS,
    maxRetries: 0,
    defaultHeaders: telemetryHeaders({
      host: HOST,
      plugin: PLUGIN_NAME,
      pluginVersion: PLUGIN_VERSION,
    }),
  })
  return {
    kind: 'ready',
    ctx: {
      config,
      honcho,
      userPeerId: toPeerId(config.peerName),
      aiPeerId: toPeerId(config.aiPeer),
      sessionId: sessionIdFor(input.cwd),
    },
  }
}

export function messageMetadata(
  hook: string,
  input: HookInput
): Record<string, unknown> {
  const meta: Record<string, unknown> = { source: PLUGIN_NAME, hook }
  if (input.session_id) meta.client_session_id = input.session_id
  return meta
}

/** Add the user and agent peers to the session. Idempotent; errors are the caller's. */
export async function ensurePeers(ctx: HookContext): Promise<void> {
  const session = await ctx.honcho.session(ctx.sessionId)
  await session.addPeers([
    [ctx.userPeerId, { observeMe: true, observeOthers: false }],
    [ctx.aiPeerId, { observeMe: false, observeOthers: false }],
  ])
}

/** Record one message; if the session or a peer is missing, add the peers and retry once. */
export async function record(
  ctx: HookContext,
  peerId: string,
  content: string,
  metadata: Record<string, unknown>
): Promise<void> {
  const session = await ctx.honcho.session(ctx.sessionId)
  const peer = await ctx.honcho.peer(peerId)
  const message = peer.message(content, { metadata })
  try {
    await session.addMessages([message])
  } catch (first) {
    // After a timeout or a server error the message may already be stored.
    if (!(first instanceof NotFoundError)) throw first
    log('record', `session or peer missing, retrying: ${String(first)}`)
    await ensurePeers(ctx)
    await session.addMessages([message])
  }
}

/**
 * Write a result and wait for it to flush (pipes are async on macOS, and the
 * hook exits right after). Empty means no opinion; `{}` would be invalid.
 */
export function emitContext(text: string | undefined): Promise<void> {
  const trimmed = text?.trim()
  if (!trimmed) return Promise.resolve()
  const line = `${JSON.stringify({ additional_context: trimmed })}\n`
  return new Promise((resolve) => process.stdout.write(line, () => resolve()))
}
