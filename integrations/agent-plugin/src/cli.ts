/**
 * Setup helper the honcho-setup skill runs: `node scripts/honcho.mjs <command>`.
 * It signs the hooks in to Honcho and edits `hosts.agent-plugin` in
 * `~/.honcho/config.json`. It never prints a token or key.
 */
import { spawn } from 'node:child_process'
import {
  existsSync,
  mkdirSync,
  readFileSync,
  unlinkSync,
  writeFileSync,
} from 'node:fs'
import { dirname, join } from 'node:path'
import {
  type Credential,
  configPath,
  type DeviceCode,
  effectiveBlock,
  ensureFreshCredential,
  type HostConfig,
  isCloud,
  loadConfig,
  normalizeBaseUrl,
  OAuthError,
  pollForToken,
  readConfigFile,
  requestDeviceCode,
  saveGrant,
  saveHost,
} from '@honcho-ai/harness-plugin-core'
import { signInExpired } from './credential.js'
import { AI_PEER, HOST, legacy, toPeerId } from './names.js'

const CLIENT_ID = 'agent-plugin-honcho'
// Until CLIENT_ID is registered in Honcho cloud, sign in as the honcho CLI.
const FALLBACK_CLIENT_ID = 'honcho-cli'
const SOURCE = 'agent-plugin'
const CHECK_SECONDS = 25
const ID = /^[A-Za-z0-9_-]+$/

interface Pending extends DeviceCode {
  clientId: string
  expiresAt: number
}

const script = process.argv[1] ?? 'honcho.mjs'
const pendingPath = () =>
  join(dirname(configPath()), 'agent-plugin-signin.json')

function out(...lines: string[]): void {
  for (const line of lines) console.log(line)
}

function readPending(): Pending | null {
  try {
    const p = JSON.parse(readFileSync(pendingPath(), 'utf8')) as Pending
    return p.expiresAt > Date.now() / 1000 ? p : null
  } catch {
    return null
  }
}

function clearPending(): void {
  if (existsSync(pendingPath())) unlinkSync(pendingPath())
}

function openBrowser(url: string): void {
  const cmd =
    process.platform === 'darwin'
      ? 'open'
      : process.platform === 'win32'
        ? 'explorer'
        : 'xdg-open'
  try {
    spawn(cmd, [url], { stdio: 'ignore', detached: true })
      .on('error', () => {})
      .unref()
  } catch {
    // headless: the printed link is enough
  }
}

// The OS user-name fallback stays unprinted: CodeQL treats it as sensitive.
function peerLine(set: string | undefined): string {
  if (!set)
    return 'not set (the hooks fall back to your OS user name, with characters other than letters, digits, "_" and "-" replaced by "-")'
  const id = toPeerId(set)
  return id === set
    ? set
    : `${id} (the configured "${set}" has characters Honcho ids do not allow; run use --peer to pick one)`
}

function captureLine(cred: Credential | null): string {
  if (!cred) return 'off (not signed in)'
  if (cred.source === 'env')
    return 'on (HONCHO_API_KEY in this shell; hooks see it only if the client passes it through)'
  if (cred.source === 'apiKey') return 'on (API key)'
  if (signInExpired(cred))
    return 'off (signed out: the sign-in expired, so sign in again)'
  if (cred.expired && cred.expiresAt)
    return `on (signed in, but the last token refresh failed${cred.error ? ` with ${cred.error}` : ''}; the hooks retry it)`
  return cred.expiresAt
    ? 'on (signed in; the token refreshes on its own)'
    : 'on (signed in)'
}

async function status(): Promise<void> {
  const block = effectiveBlock(readConfigFile(), HOST, legacy)
  const config = loadConfig({
    host: HOST,
    defaults: { aiPeer: AI_PEER },
    legacy,
  })
  // Refreshes a sign-in that is due, the way the hooks do, so a dead one shows.
  const cred = await ensureFreshCredential({
    path: configPath(),
    host: HOST,
    baseUrl: config.baseUrl,
    legacy,
  }).catch(() => null)
  out(
    `config: ${configPath()} (hosts.${HOST})`,
    `capture: ${captureLine(cred)}`,
    `server: ${config.baseUrl}`,
    `workspace: ${config.workspace}`,
    `user peer: ${peerLine(block.peerName)}`,
    `agent peer: ${config.aiPeer}`,
    `prompt context: ${block.promptContext === true ? 'on' : 'off'}`,
    ...config.warnings.map((w) => `warning: ${w}`)
  )
}

async function startSignIn(): Promise<void> {
  const config = loadConfig({
    host: HOST,
    defaults: { aiPeer: AI_PEER },
    legacy,
  })
  if (!isCloud(config.baseUrl)) {
    out(
      `Sign-in is for Honcho cloud; ${config.baseUrl} uses an API key.`,
      `Ask the user to run this in their own terminal and paste the key there: node ${script} set-key`
    )
    return
  }
  let clientId = CLIENT_ID
  let device: DeviceCode
  try {
    device = await requestDeviceCode({ clientId, source: SOURCE })
  } catch (e) {
    if (
      !(e instanceof OAuthError) ||
      !['invalid_client', 'unauthorized_client'].includes(e.code)
    )
      throw e
    clientId = FALLBACK_CLIENT_ID
    device = await requestDeviceCode({ clientId, source: SOURCE })
  }
  const pending: Pending = {
    ...device,
    clientId,
    expiresAt: Math.floor(Date.now() / 1000) + device.expiresIn,
  }
  mkdirSync(dirname(pendingPath()), { recursive: true })
  writeFileSync(pendingPath(), JSON.stringify(pending), { mode: 0o600 })
  openBrowser(device.verificationUriComplete)
  out(
    `Open ${device.verificationUriComplete} and confirm the code ${device.userCode}.`,
    ...(clientId === FALLBACK_CLIENT_ID
      ? [
          'The approval page will say "Honcho CLI"; the sign-in is still this plugin\'s own.',
        ]
      : []),
    `The code expires in ${Math.round(device.expiresIn / 60)} minutes. Then run: node ${script} check`
  )
}

async function checkSignIn(): Promise<void> {
  const pending = readPending()
  if (!pending) {
    out(
      'none: no sign-in in progress. Start one with: node ' +
        script +
        ' sign-in'
    )
    return
  }
  const remaining = pending.expiresAt - Math.floor(Date.now() / 1000)
  try {
    const tokens = await pollForToken(
      { ...pending, expiresIn: Math.min(remaining, CHECK_SECONDS) },
      { clientId: pending.clientId }
    )
    await saveGrant(configPath(), HOST, tokens)
  } catch (e) {
    if (!(e instanceof OAuthError)) throw e
    if (e.code === 'expired_token' && remaining > CHECK_SECONDS) {
      out(`waiting: not approved yet. Run node ${script} check again.`)
      return
    }
    clearPending()
    out(
      e.code === 'access_denied'
        ? 'denied: the user declined the sign-in.'
        : 'expired: the code expired. Start again with: node ' +
            script +
            ' sign-in'
    )
    return
  }
  clearPending()
  out('approved: signed in. Automatic capture starts with the next session.')
}

function flag(args: string[], name: string): string | undefined {
  const i = args.indexOf(`--${name}`)
  return i >= 0 ? args[i + 1] : undefined
}

async function use(args: string[]): Promise<void> {
  const patch: Partial<HostConfig> & { promptContext?: boolean } = {}
  const ids: Array<[keyof HostConfig, string]> = [
    ['workspace', 'workspace'],
    ['peerName', 'peer'],
    ['aiPeer', 'ai-peer'],
  ]
  for (const [key, name] of ids) {
    const v = flag(args, name)
    if (v === undefined) continue
    if (!ID.test(v)) {
      out(`--${name} may contain only letters, digits, "_" and "-": "${v}"`)
      process.exitCode = 1
      return
    }
    ;(patch as Record<string, unknown>)[key] = v
  }
  const baseUrl = flag(args, 'base-url')
  if (baseUrl !== undefined)
    patch.baseUrl = isCloud(baseUrl) ? undefined : normalizeBaseUrl(baseUrl)
  const pc = flag(args, 'prompt-context')
  if (pc !== undefined) patch.promptContext = pc === 'on'
  if (!Object.keys(patch).length) {
    out(
      'Nothing to change. Flags: --workspace, --peer, --ai-peer, --base-url, --prompt-context on|off'
    )
    process.exitCode = 1
    return
  }
  await saveHost(configPath(), HOST, patch as Partial<HostConfig>, legacy)
  await status()
}

async function readSecret(): Promise<string> {
  let key = ''
  if (!process.stdin.isTTY) {
    for await (const chunk of process.stdin) key += String(chunk)
    return key.trim()
  }
  // Raw mode hides the key, so line editing is ours: Backspace, Ctrl-C, Enter.
  process.stderr.write('Honcho API key (input hidden): ')
  process.stdin.setRawMode?.(true)
  let done = false
  try {
    for await (const chunk of process.stdin) {
      for (const ch of String(chunk)) {
        if (ch === '\u0003') {
          process.stdin.setRawMode?.(false)
          process.stderr.write('\n')
          process.exit(1)
        }
        if (ch === '\r' || ch === '\n') {
          done = true
          break
        }
        if (ch === '\u007f' || ch === '\b') key = key.slice(0, -1)
        else if (ch >= ' ') key += ch
      }
      if (done) break
    }
  } finally {
    process.stdin.setRawMode?.(false)
    process.stderr.write('\n')
  }
  return key.trim()
}

async function setKey(): Promise<void> {
  const key = await readSecret()
  if (!key) {
    out('No key entered; nothing changed.')
    process.exitCode = 1
    return
  }
  await saveHost(configPath(), HOST, { apiKey: key }, legacy)
  out(`Saved the key to hosts.${HOST}.`)
  await status()
}

async function signOut(): Promise<void> {
  await saveGrant(configPath(), HOST, null)
  await saveHost(configPath(), HOST, { apiKey: undefined }, legacy)
  clearPending()
  out(
    'Signed out: automatic capture is off. The skills keep working through the MCP tools.'
  )
}

const commands: Record<string, (args: string[]) => void | Promise<void>> = {
  status,
  'sign-in': startSignIn,
  check: checkSignIn,
  use,
  'set-key': setKey,
  'sign-out': signOut,
}

const [command = 'status', ...args] = process.argv.slice(2)
const run = commands[command]
if (!run) {
  out(
    `Unknown command "${command}". Commands: ${Object.keys(commands).join(', ')}`
  )
  process.exitCode = 1
} else {
  Promise.resolve(run(args)).catch((e) => {
    out(`error: ${e instanceof Error ? e.message : String(e)}`)
    process.exitCode = 1
  })
}
