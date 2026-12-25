import { AsyncLocalStorage } from 'node:async_hooks'
import type { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js'
import { WebStandardStreamableHTTPServerTransport } from '@modelcontextprotocol/sdk/server/webStandardStreamableHttp.js'
import { isInitializeRequest } from '@modelcontextprotocol/sdk/types.js'
import * as Sentry from '@sentry/bun'
import {
  type Env,
  HEADER_PLUGIN,
  type HonchoConfig,
  honchoClients,
  identityHeaders,
  parseConfig,
  sentryOptions,
} from './config.js'
import { createServer } from './server.js'
import { invalidTokenResponse, type ToolContext } from './types.js'

declare const process: {
  env: Record<string, string | undefined>
}

type BunServer = { timeout(request: Request, seconds: number): void }

declare const Bun: {
  serve(options: {
    hostname: string
    port: number
    fetch(request: Request, server: BunServer): Response | Promise<Response>
  }): { hostname: string; port: number }
}

const CORS_ORIGIN = '*'
const CORS_METHODS = 'GET, POST, DELETE, OPTIONS'
const CORS_ALLOWED_HEADERS =
  'Content-Type, Authorization, X-Honcho-Workspace-ID, X-Honcho-Plugin, mcp-session-id, mcp-protocol-version, last-event-id'

const CORS_HEADERS: Record<string, string> = {
  'Access-Control-Allow-Origin': CORS_ORIGIN,
  'Access-Control-Allow-Methods': CORS_METHODS,
  'Access-Control-Allow-Headers': CORS_ALLOWED_HEADERS,
  'Access-Control-Expose-Headers': 'WWW-Authenticate, mcp-session-id',
}

const PROTECTED_RESOURCE_PATH = '/.well-known/oauth-protected-resource'
const MCP_PATHS = new Set(['/', '/mcp'])

type Session = {
  transport: WebStandardStreamableHTTPServerTransport
  server: McpServer
  lastSeen: number
  apiKey: string
  /**
   * Set by a tool once the Honcho API rejects this session's access token.
   * A session is bound to one token, so it stays set.
   */
  auth: { rejected: boolean }
  /** Requests on this session that are still being handled. */
  inFlight: number
}

const sessions = new Map<string, Session>()
/** Initializes still being set up, per key and in all: they count as sessions. */
const opening = new Map<string, number>()
let openingTotal = 0
/** Set on the request whose own tool call saw the token refused. */
const requestAuth = new AsyncLocalStorage<{ rejected: boolean }>()
const DEFAULT_SESSION_IDLE_MS = 30 * 60 * 1000
const DEFAULT_SESSION_MAX = 128
const DEFAULT_SESSION_MAX_PER_KEY = 32
const TOKEN_CHECK_TIMEOUT_MS = 10_000
/** Honcho's 401 detail for a valid token whose scope the route does not serve. */
const NOT_PERMISSIONED = 'JWT not permissioned for this resource'

function envInt(name: string, fallback: number): number {
  const n = Number(process.env[name])
  return Number.isFinite(n) && n > 0 ? n : fallback
}

function closeSession(session: Session): void {
  void session.transport.close()
  void session.server.close()
}

function dropSession(id: string): void {
  const session = sessions.get(id)
  if (!session) return
  sessions.delete(id)
  closeSession(session)
}

function sweepSessions(): void {
  const idleMs = envInt('MCP_SESSION_IDLE_MS', DEFAULT_SESSION_IDLE_MS)
  const now = Date.now()
  for (const [id, session] of sessions) {
    if (now - session.lastSeen > idleMs) dropSession(id)
  }
}

function envBindings(): Env {
  return {
    HONCHO_API_URL: process.env.HONCHO_API_URL,
    HONCHO_TIMEOUT_MS: process.env.HONCHO_TIMEOUT_MS,
  }
}

function authorizationServer(): string {
  return process.env.HONCHO_API_URL?.trim() || 'https://api.honcho.dev'
}

function withCors(response: Response): Response {
  const headers = new Headers(response.headers)
  for (const [key, value] of Object.entries(CORS_HEADERS)) {
    headers.set(key, value)
  }
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  })
}

/**
 * Starts an event stream with an SSE comment, which clients ignore.
 *
 * Bun doesn't end the response headers until the body's first byte, and the
 * standalone GET stream has none until the server has something to send, so a
 * client that waits for the full headers would hang.
 */
function withOpeningComment(response: Response): Response {
  if (!response.body) return response
  const opened = new TransformStream<Uint8Array, Uint8Array>({
    start(controller) {
      controller.enqueue(new TextEncoder().encode(': connected\n\n'))
    },
  })
  return new Response(response.body.pipeThrough(opened), response)
}

function jsonResponse(
  body: unknown,
  status: number,
  extraHeaders?: Record<string, string>
): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      'Content-Type': 'application/json',
      ...CORS_HEADERS,
      ...extraHeaders,
    },
  })
}

function configForRequest(request: Request) {
  return parseConfig(request, envBindings())
}

function configOrUnauthorized(request: Request): HonchoConfig | Response {
  try {
    return configForRequest(request)
  } catch (e) {
    const message = e instanceof Error ? e.message : 'Invalid request'
    return unauthorized(request, message)
  }
}

function rejectedToken(request: Request): Response {
  const resourceMetadata = `${new URL(request.url).origin}${PROTECTED_RESOURCE_PATH}`
  return invalidTokenResponse(resourceMetadata, CORS_HEADERS)
}

function unauthorized(request: Request, message: string): Response {
  const resourceMetadata = `${new URL(request.url).origin}${PROTECTED_RESOURCE_PATH}`
  return jsonResponse({ error: message }, 401, {
    'WWW-Authenticate': `Bearer resource_metadata="${resourceMetadata}"`,
  })
}

/**
 * Whether Honcho refuses this token, checked before a session takes a slot.
 *
 * `GET /v3/experimental` answers any valid key that is not a named-scope key,
 * and reads no database. A named-scope key (`sc` claim) is refused there with
 * a 401 whose detail is `NOT_PERMISSIONED`, which Honcho raises only after the
 * token's signature checked out, so that 401 counts as a valid token. Any
 * other 401 is a refusal: the hosted gateway answers 401 for an unknown key on
 * every path before it proxies. An instance that predates the route (404) or
 * an outage (5xx, network error) lets the session in rather than locking out
 * real clients.
 */
async function tokenRejected(
  config: HonchoConfig,
  headers: Record<string, string>
): Promise<boolean> {
  try {
    const response = await globalThis.fetch(
      `${config.baseUrl.replace(/\/+$/, '')}/v3/experimental`,
      {
        headers: { ...headers, Authorization: `Bearer ${config.apiKey}` },
        signal: AbortSignal.timeout(TOKEN_CHECK_TIMEOUT_MS),
      }
    )
    if (response.status !== 401) {
      await response.body?.cancel()
      return false
    }
    const body = (await response.json().catch(() => null)) as {
      detail?: unknown
    } | null
    return body?.detail !== NOT_PERMISSIONED
  } catch {
    return false
  }
}

function tooManySessions(message: string, status: number): Response {
  return jsonResponse(
    { jsonrpc: '2.0', error: { code: -32000, message }, id: null },
    status
  )
}

async function handleMcp(request: Request): Promise<Response> {
  sweepSessions()
  const sessionId = request.headers.get('mcp-session-id')
  if (sessionId) {
    const existing = sessions.get(sessionId)
    if (existing) {
      const config = configOrUnauthorized(request)
      if (config instanceof Response) return config
      if (config.apiKey !== existing.apiKey) {
        return unauthorized(
          request,
          'Authorization does not match this session.'
        )
      }
      existing.lastSeen = Date.now()
      existing.inFlight++
      const mine = { rejected: false }
      let response: Response
      try {
        response = await requestAuth.run(mine, () =>
          existing.transport.handleRequest(request)
        )
      } finally {
        existing.inFlight--
      }
      if (existing.auth.rejected) {
        // The Honcho API refused this session's OAuth access token. Retire
        // the session id so the next request starts a new session with the
        // refreshed token. Close the session only after its last running
        // call: closing it earlier drops their pending replies.
        sessions.delete(sessionId)
        if (existing.inFlight === 0) closeSession(existing)
      }
      // Only the request whose own call was refused is answered 401, so the
      // client refreshes. A call that passed before the token died keeps
      // its result; a write it already made must not look like a failure.
      if (mine.rejected) return rejectedToken(request)
      if (request.method === 'GET' && response.ok) {
        return withCors(withOpeningComment(response))
      }
      return withCors(response)
    }
  }

  // A Mcp-Session-Id header was sent but no matching session exists, so it was
  // terminated (idle sweep, container restart). The Streamable HTTP spec
  // requires the server to answer requests carrying a terminated session ID
  // with HTTP 404 so the client starts a new session by reinitializing; a
  // request with no session header at all falls through to the 400 path below.
  if (sessionId) {
    return jsonResponse(
      {
        jsonrpc: '2.0',
        error: {
          code: -32000,
          message: 'Session not found',
        },
        id: null,
      },
      404
    )
  }

  if (request.method !== 'POST') {
    return jsonResponse(
      {
        jsonrpc: '2.0',
        error: {
          code: -32000,
          message: 'Bad Request: No valid session ID provided',
        },
        id: null,
      },
      400
    )
  }

  let body: unknown
  try {
    body = await request.json()
  } catch {
    return jsonResponse(
      {
        jsonrpc: '2.0',
        error: { code: -32700, message: 'Parse error: Invalid JSON' },
        id: null,
      },
      400
    )
  }

  const messages = Array.isArray(body) ? body : [body]
  if (!messages.some((message) => isInitializeRequest(message))) {
    return jsonResponse(
      {
        jsonrpc: '2.0',
        error: {
          code: -32000,
          message: 'Bad Request: No valid session ID provided',
        },
        id: null,
      },
      400
    )
  }

  const config = configOrUnauthorized(request)
  if (config instanceof Response) return config

  const headers = identityHeaders(
    request.headers.get('User-Agent'),
    request.headers.get(HEADER_PLUGIN)
  )
  if (await tokenRejected(config, headers)) return rejectedToken(request)

  // No await between these checks and the reservation below, so concurrent
  // initializes cannot all pass on the same count.
  const maxPerKey = envInt(
    'MCP_SESSION_MAX_PER_KEY',
    DEFAULT_SESSION_MAX_PER_KEY
  )
  let keySessions = opening.get(config.apiKey) ?? 0
  let leastRecent: [string, Session] | undefined
  for (const entry of sessions) {
    const session = entry[1]
    if (session.apiKey !== config.apiKey) continue
    keySessions++
    if (
      session.inFlight === 0 &&
      (!leastRecent || session.lastSeen < leastRecent[1].lastSeen)
    ) {
      leastRecent = entry
    }
  }
  if (keySessions >= maxPerKey) {
    // A key at its cap gives up its least recently used idle session rather
    // than refusing the new one: clients that open a session per conversation
    // and never DELETE it would otherwise lock a single-key deployment out
    // after MCP_SESSION_MAX_PER_KEY of them. The dropped session's client gets
    // 404 on its next request and reinitializes. Only when every one of the
    // key's sessions is busy or still opening is the new one refused.
    if (!leastRecent) {
      return tooManySessions('Too many active sessions for this key', 429)
    }
    dropSession(leastRecent[0])
  }
  const maxSessions = envInt('MCP_SESSION_MAX', DEFAULT_SESSION_MAX)
  if (sessions.size + openingTotal >= maxSessions) {
    return tooManySessions('Too many active sessions', 503)
  }
  reserve(config.apiKey, 1)
  try {
    return await openSession(request, body, config, headers)
  } finally {
    reserve(config.apiKey, -1)
  }
}

function reserve(apiKey: string, delta: 1 | -1): void {
  const count = (opening.get(apiKey) ?? 0) + delta
  if (count > 0) opening.set(apiKey, count)
  else opening.delete(apiKey)
  openingTotal += delta
}

async function openSession(
  request: Request,
  body: unknown,
  config: HonchoConfig,
  headers: Record<string, string>
): Promise<Response> {
  const auth = { rejected: false }
  const ctx: ToolContext = {
    config,
    ...honchoClients(config, headers),
    onUnauthorized: () => {
      auth.rejected = true
      const mine = requestAuth.getStore()
      if (mine) mine.rejected = true
    },
  }
  const server = createServer(ctx)

  const transport = new WebStandardStreamableHTTPServerTransport({
    sessionIdGenerator: () => crypto.randomUUID(),
    // Tool results come back as one JSON body, so the status line is decided
    // after the tool ran and a rejected token can be a real 401.
    enableJsonResponse: true,
    onsessioninitialized: (id) => {
      sessions.set(id, {
        transport,
        server,
        lastSeen: Date.now(),
        apiKey: config.apiKey,
        auth,
        inFlight: 0,
      })
    },
  })
  transport.onclose = () => {
    const id = transport.sessionId
    if (id) sessions.delete(id)
  }

  await server.connect(transport)
  return withCors(await transport.handleRequest(request, { parsedBody: body }))
}

export async function fetch(
  request: Request,
  server?: BunServer
): Promise<Response> {
  if (request.method === 'OPTIONS') {
    return new Response(null, { status: 204, headers: CORS_HEADERS })
  }

  const pathname = new URL(request.url).pathname

  if (pathname === '/health') {
    return jsonResponse({ status: 'ok' }, 200)
  }

  if (pathname === PROTECTED_RESOURCE_PATH) {
    return jsonResponse(
      {
        resource: new URL(request.url).origin,
        authorization_servers: [authorizationServer()],
        bearer_methods_supported: ['header'],
        scopes_supported: ['read', 'write'],
      },
      200
    )
  }

  if (!MCP_PATHS.has(pathname)) {
    return jsonResponse({ error: 'Not Found' }, 404)
  }

  // A tool call writes nothing until it finishes, so Bun's 10s idle timeout
  // would drop any call slower than that.
  server?.timeout(request, 0)

  try {
    return await handleMcp(request)
  } catch (e) {
    Sentry.captureException(e)
    const message = e instanceof Error ? e.message : 'Internal server error'
    return jsonResponse({ error: message }, 500)
  }
}

const isMain = Boolean((import.meta as { main?: boolean }).main)
if (isMain) {
  Sentry.init(sentryOptions({ SENTRY_DSN: process.env.SENTRY_DSN }))
  const hostname = process.env.HOST?.trim() || '0.0.0.0'
  const port = Number(process.env.PORT) || 3000
  Bun.serve({ hostname, port, fetch })
  console.error(`honcho-mcp listening on http://${hostname}:${port}`)
}
