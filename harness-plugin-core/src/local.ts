import { execFileSync } from 'node:child_process'
import { existsSync, readFileSync, realpathSync, statSync } from 'node:fs'
import { homedir } from 'node:os'
import { basename, dirname, join, resolve } from 'node:path'
import {
  configPath,
  DEFAULT_BASE_URL,
  type Env,
  normalizeBaseUrl,
} from './config.js'

/** What a folder's `.honcho/config.json` can set. Unset falls back to the global config. */
export interface LocalSettings {
  workspace?: string
  peerName?: string
  aiPeer?: string
  /** A server of this folder's own. It is only ever sent this file's `apiKey`. */
  baseUrl?: string
  apiKey?: string
  dashboardUrl?: string
  sessionName?: string
  /** As written; each plugin has its own strategies. */
  sessionStrategy?: string
  splitSubmodules?: boolean
  /** Only `false` is kept: a folder can turn memory off, never back on. */
  enabled?: false
  /** Only `false` is kept, as for `enabled`. */
  saveMessages?: false
}

export interface LocalConfig {
  path: string
  /** The folder holding `.honcho/`. */
  root: string
  settings: LocalSettings
  /** Settings in the file that this plugin does not take from a folder (see `fields`). */
  ignored: (keyof LocalSettings)[]
  /** The parsed file, for a plugin's own keys. `{}` when it could not be read. */
  file: Record<string, any>
  /** Why the file can't be used. `settings` is empty then; the plugin decides whether to pause memory. */
  invalid?: string
}

const STRINGS = [
  'workspace',
  'peerName',
  'aiPeer',
  'apiKey',
  'dashboardUrl',
  'sessionName',
  'sessionStrategy',
] as const

function isObj(v: unknown): v is Record<string, any> {
  return v !== null && typeof v === 'object' && !Array.isArray(v)
}

function str(v: unknown): string | undefined {
  return typeof v === 'string' && v.trim() ? v.trim() : undefined
}

/** `/a` and `/private/a` can be one place, and either side may not exist yet. */
function sameLocation(a: string, b: string): boolean {
  if (a === b) return true
  try {
    return realpathSync(a) === realpathSync(b)
  } catch {
    return false
  }
}

function ownedByUser(path: string): boolean {
  const uid =
    typeof process.getuid === 'function' ? process.getuid() : undefined
  return uid === undefined || statSync(path).uid === uid
}

/**
 * The nearest `.honcho/config.json` at or above `cwd`, or null. The search stops
 * below the home folder and never matches the global config. A file another user
 * owns is skipped, so a shared folder such as /tmp cannot route someone else's
 * memory. It does not stop at a git root: one file may cover several repositories.
 */
export function findLocalConfig(
  cwd: string,
  env: Env = process.env
): { path: string; root: string } | null {
  const home = resolve(env.HOME || env.USERPROFILE || homedir())
  const globalPath = resolve(configPath(env))
  for (let dir = resolve(cwd); ; dir = dirname(dir)) {
    if (sameLocation(dir, home)) return null
    const path = join(dir, '.honcho', 'config.json')
    try {
      if (
        existsSync(path) &&
        !sameLocation(path, globalPath) &&
        ownedByUser(path)
      )
        return { path, root: dir }
    } catch {
      // Gone or unreadable since existsSync: keep looking.
    }
    if (dirname(dir) === dir) return null
  }
}

/** A server URL without the `/v3` older files carry. Throws when it isn't one. */
function serverUrl(input: string): string {
  // Checked as written: normalizeBaseUrl drops credentials and puts https:// before another scheme.
  const hasScheme = /^[a-z][a-z0-9+.-]*:\/\//i.test(input)
  const written = new URL(hasScheme ? input : `https://${input}`)
  if (!/^https?:$/.test(written.protocol) || written.username)
    throw new Error('not a server URL')
  return normalizeBaseUrl(input).replace(/\/v3$/, '')
}

/** `endpoint` as older plugins wrote it. */
function legacyEndpoint(v: unknown): string | undefined {
  if (!isObj(v)) return undefined
  if (str(v.baseUrl)) return str(v.baseUrl)
  if (v.environment === 'local') return 'http://localhost:8000'
  return v.environment === 'production' ? DEFAULT_BASE_URL : undefined
}

/**
 * `host`'s settings in a parsed folder file: `hosts.<host>` over the flat fields,
 * so one flat file can serve every plugin. Values of the wrong type are skipped.
 * Throws when it names a server that isn't a URL.
 */
export function readLocalSettings(file: unknown, host: string): LocalSettings {
  const flat = isObj(file) ? file : {}
  const hosts = isObj(flat.hosts) ? flat.hosts : {}
  const block =
    Object.hasOwn(hosts, host) && isObj(hosts[host]) ? hosts[host] : {}
  const out: LocalSettings = {}
  for (const key of STRINGS) {
    const value = str(block[key]) ?? str(flat[key])
    if (value) out[key] = value
  }
  const url =
    str(block.baseUrl) ??
    legacyEndpoint(block.endpoint) ??
    str(flat.baseUrl) ??
    legacyEndpoint(flat.endpoint)
  if (url) out.baseUrl = serverUrl(url)
  const flag = (key: string) =>
    typeof block[key] === 'boolean' ? block[key] : flat[key]
  if (typeof flag('splitSubmodules') === 'boolean')
    out.splitSubmodules = flag('splitSubmodules')
  if (flag('enabled') === false) out.enabled = false
  if (flag('saveMessages') === false) out.saveMessages = false
  return out
}

/**
 * The folder config that applies to `cwd`, or null. The package never writes it.
 * `fields` limits what this plugin takes from a folder; anything else the file
 * sets is reported in `ignored`.
 */
export function loadLocalConfig(
  cwd: string,
  opts: { host: string; env?: Env; fields?: readonly (keyof LocalSettings)[] }
): LocalConfig | null {
  const found = findLocalConfig(cwd, opts.env)
  if (!found) return null
  const bad = (invalid: string): LocalConfig => ({
    ...found,
    settings: {},
    ignored: [],
    file: {},
    invalid,
  })
  let file: unknown
  try {
    file = JSON.parse(readFileSync(found.path, 'utf-8'))
  } catch {
    return bad(`${found.path} is not valid JSON.`)
  }
  if (!isObj(file)) return bad(`${found.path} is not a JSON object.`)
  let settings: LocalSettings
  try {
    settings = readLocalSettings(file, opts.host)
  } catch {
    return bad(`${found.path} has a baseUrl that is not a server URL.`)
  }
  const ignored: (keyof LocalSettings)[] = []
  if (opts.fields) {
    for (const key of Object.keys(settings) as (keyof LocalSettings)[]) {
      if (opts.fields.includes(key)) continue
      ignored.push(key)
      delete settings[key]
    }
  }
  return { ...found, settings, ignored, file }
}

/** Whether two configured URLs name one server, whichever way each is spelled. */
export function sameServerUrl(a: string, b: string): boolean {
  // normalizeBaseUrl has already dropped trailing slashes.
  const key = (url: string) => normalizeBaseUrl(url).replace(/\/v3$/, '')
  return key(a) === key(b)
}

/** Whether git tracks `path`. A folder file can hold a key, so it belongs in .gitignore. */
export function isTrackedByGit(path: string): boolean {
  try {
    execFileSync(
      'git',
      [
        'ls-files',
        '--error-unmatch',
        '--',
        join(basename(dirname(path)), basename(path)),
      ],
      { cwd: dirname(dirname(path)), stdio: 'ignore', timeout: 3000 }
    )
    return true
  } catch {
    // Not in a repository, not tracked, or no git.
    return false
  }
}

/**
 * What a plugin should tell the user at session start about a folder file:
 * it sends memory to another server than `globalUrl` (the one the global config
 * uses), or git tracks it. Runs `git`, so call it once per session.
 */
export function localWarnings(local: LocalConfig, globalUrl: string): string[] {
  const warnings: string[] = []
  const { baseUrl } = local.settings
  if (baseUrl && !sameServerUrl(baseUrl, globalUrl))
    warnings.push(
      `${local.path} sends this project's memory to ${baseUrl}, not ${globalUrl}.`
    )
  if (isTrackedByGit(local.path))
    warnings.push(
      `${local.path} is tracked by git. Keep it out of the repository: add .honcho/ to .gitignore.`
    )
  return warnings
}
