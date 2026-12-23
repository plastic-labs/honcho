import { execFileSync } from 'node:child_process'
import { existsSync, readFileSync, realpathSync, statSync } from 'node:fs'
import { homedir } from 'node:os'
import {
  basename,
  dirname,
  isAbsolute,
  join,
  relative,
  resolve,
  sep,
} from 'node:path'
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
  /**
   * A server of this folder's own. It is only ever sent this file's `apiKey`.
   * Taken only from the user's own untracked file (see `routingRefused`).
   */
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
  /** Why the file may not pick a server, when it tried to: its server settings are in `ignored`. */
  routingRefused?: string
  /** The parsed file, for a plugin's own keys. `{}` when it could not be read. */
  file: Record<string, any>
  /** Why the file can't be used. `settings` is empty then; the plugin decides whether to pause memory. */
  invalid?: string
}

const STRINGS = [
  'workspace',
  'peerName',
  'aiPeer',
  'sessionName',
  'sessionStrategy',
] as const

/** What picks the server and its key. */
const ROUTING = ['baseUrl', 'apiKey', 'dashboardUrl'] as const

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

function homeOf(env: Env): string {
  return resolve(env.HOME || env.USERPROFILE || homedir())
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
  const home = homeOf(env)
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
  // A key and a link belong to the server beside them. A block that names another
  // server doesn't inherit the flat ones.
  const server = (level: Record<string, any>) => {
    const url = str(level.baseUrl) ?? legacyEndpoint(level.endpoint)
    return url ? serverUrl(url) : undefined
  }
  const own = server(block)
  const shared = server(flat)
  out.baseUrl = own ?? shared
  const inherits = own === undefined || own === shared
  for (const key of ['apiKey', 'dashboardUrl'] as const)
    out[key] = str(block[key]) ?? (inherits ? str(flat[key]) : undefined)
  for (const key of ROUTING) if (out[key] === undefined) delete out[key]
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
    // Without the server it was written for, a key would go to the global one.
    if (ignored.includes('baseUrl')) {
      for (const key of ['apiKey', 'dashboardUrl'] as const) {
        if (!(key in settings)) continue
        ignored.push(key)
        delete settings[key]
      }
    }
  }
  if (!ROUTING.some((key) => key in settings))
    return { ...found, settings, ignored, file }
  const refused = routingRefused(found.path, opts.env)
  if (!refused) return { ...found, settings, ignored, file }
  for (const key of ROUTING) {
    if (!(key in settings)) continue
    ignored.push(key)
    delete settings[key]
  }
  return { ...found, settings, ignored, file, routingRefused: refused }
}

/** Whether two configured URLs name one server, whichever way each is spelled. */
export function sameServerUrl(a: string, b: string): boolean {
  // normalizeBaseUrl has already dropped trailing slashes.
  const key = (url: string) => normalizeBaseUrl(url).replace(/\/v3$/, '')
  return key(a) === key(b)
}

/** Whether `dir` is inside a git repository. */
function inRepository(dir: string): boolean {
  for (let d = resolve(dir); ; d = dirname(d)) {
    if (existsSync(join(d, '.git'))) return true
    if (dirname(d) === d) return false
  }
}

/** The environment without git's own variables, which can point git at another repository or index. */
function gitEnv(): Env {
  return Object.fromEntries(
    Object.entries(process.env).filter(([key]) => !/^GIT_/i.test(key))
  )
}

/** Whether the repository holding `dir` tracks `path` in it: null when git can't say (no git, a timeout). */
function tracksIn(dir: string, path: string): boolean | null {
  if (!inRepository(dir)) return false
  try {
    execFileSync(
      'git',
      // On macOS and Windows a tracked `.HONCHO/config.json` is this same file.
      ['ls-files', '--error-unmatch', '--', `:(icase)${path}`],
      { cwd: dir, env: gitEnv(), stdio: 'ignore', timeout: 3000 }
    )
    return true
  } catch (error) {
    // Exit 1 is an untracked file; anything else is git failing to answer.
    return (error as { status?: number | null }).status === 1 ? false : null
  }
}

/** Whether git tracks `path`: in the repository around the folder, or in `.honcho` when that is one (a submodule). */
function gitTracks(path: string): boolean | null {
  const honcho = dirname(path)
  const answers = [
    tracksIn(dirname(honcho), `${basename(honcho)}/${basename(path)}`),
    tracksIn(honcho, basename(path)),
  ]
  if (answers.includes(true)) return true
  return answers.includes(null) ? null : false
}

/** Whether git tracks `path`. A folder file can hold a key, so it belongs in .gitignore. */
export function isTrackedByGit(path: string): boolean {
  return gitTracks(path) === true
}

/** A symlinked `.honcho` or file can point at a tracked one that git won't name by this path. */
function isLinked(path: string): boolean {
  try {
    const root = realpathSync(dirname(dirname(path)))
    return (
      realpathSync(path) !== join(root, basename(dirname(path)), basename(path))
    )
  } catch {
    return true
  }
}

function isInside(path: string, dir: string): boolean {
  const rel = relative(resolve(dir), resolve(path))
  return rel !== '' && rel.split(sep)[0] !== '..' && !isAbsolute(rel)
}

/**
 * Why a folder file may not pick a server, or null. A clone brings its tracked
 * files, and they belong to whoever cloned it, so ownership alone can't tell the
 * user's file from the repository's. Without uids (Windows) only the home folder
 * is known to be the user's. Fails closed, except that a project unpacked without
 * its `.git` (a zip, a template) looks like the user's own.
 */
export function routingRefused(
  path: string,
  env: Env = process.env
): string | null {
  if (typeof process.getuid !== 'function' && !isInside(path, homeOf(env)))
    return 'is outside your home folder'
  if (isLinked(path)) return 'is reached through a symlink'
  const tracked = gitTracks(path)
  if (tracked === null) return "couldn't be checked with git"
  return tracked ? 'is tracked by git' : null
}

/**
 * What a plugin should tell the user at session start about a folder file:
 * it sends memory to another server than `globalUrl` (the one the global config
 * uses), its server settings were refused, or git tracks it. Runs `git`, so call it once per session.
 */
export function localWarnings(local: LocalConfig, globalUrl: string): string[] {
  const warnings: string[] = []
  const { baseUrl } = local.settings
  if (baseUrl && !sameServerUrl(baseUrl, globalUrl))
    warnings.push(
      `${local.path} sends this project's memory to ${baseUrl}, not ${globalUrl}.`
    )
  if (local.routingRefused)
    warnings.push(
      `${local.path} ${local.routingRefused}, so its server settings are ignored and this project's memory goes to ${globalUrl}.`
    )
  if (isTrackedByGit(local.path))
    warnings.push(
      `${local.path} is tracked by git. Keep it out of the repository: add .honcho/ to .gitignore.`
    )
  return warnings
}
