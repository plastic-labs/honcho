import * as Sentry from '@sentry/cloudflare'
import { createMcpHandler } from 'agents/mcp'
import {
  type Env,
  HEADER_PLUGIN,
  honchoClients,
  identityHeaders,
  parseConfig,
  sentryOptions,
} from './config.js'
import { createServer } from './server.js'
import { invalidTokenResponse } from './types.js'

const CORS_ORIGIN = '*'
const CORS_METHODS = 'GET, POST, DELETE, OPTIONS'
const CORS_ALLOWED_HEADERS =
  'Content-Type, Authorization, X-Honcho-Workspace-ID, X-Honcho-Plugin'

const CORS_HEADERS = {
  'Access-Control-Allow-Origin': CORS_ORIGIN,
  'Access-Control-Allow-Methods': CORS_METHODS,
  'Access-Control-Allow-Headers': CORS_ALLOWED_HEADERS,
  'Access-Control-Expose-Headers': 'WWW-Authenticate',
}

const PROTECTED_RESOURCE_PATH = '/.well-known/oauth-protected-resource'
const OPENAI_APPS_CHALLENGE_PATH = '/.well-known/openai-apps-challenge'
const HEALTHCHECK_TIMEOUT_MS = 15_000

function resourceUrl(request: Request): string {
  return new URL(request.url).origin
}

function authorizationServer(env: Env): string {
  return env.HONCHO_API_URL?.trim() || 'https://api.honcho.dev'
}

export default Sentry.withSentry(sentryOptions, {
  // Probes the authorization server API to confirm it is reachable and healthy.
  async scheduled(
    _controller: ScheduledController,
    env: Env,
    _executionCtx: ExecutionContext
  ): Promise<void> {
    const upstream = `${authorizationServer(env)}/health`

    let failure: string | null = null
    try {
      const response = await fetch(upstream, {
        signal: AbortSignal.timeout(HEALTHCHECK_TIMEOUT_MS),
      })
      if (!response.ok) failure = `HTTP ${response.status}`
    } catch (e) {
      failure = e instanceof Error ? e.message : String(e)
    }
    if (!failure) return

    console.error(`healthcheck failed: ${upstream} — ${failure}`)
    if (!env.ALERT_WEBHOOK_URL) return

    const alertResponse = await fetch(env.ALERT_WEBHOOK_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        content: `🚨 honcho-mcp cannot reach upstream API (${upstream}): ${failure}`,
      }),
      signal: AbortSignal.timeout(HEALTHCHECK_TIMEOUT_MS),
    })
    if (!alertResponse.ok) {
      throw new Error(`alert webhook failed: HTTP ${alertResponse.status}`)
    }
  },

  async fetch(
    request: Request,
    env: Env,
    executionCtx: ExecutionContext
  ): Promise<Response> {
    if (request.method === 'OPTIONS') {
      return new Response(null, { status: 204, headers: CORS_HEADERS })
    }

    // OpenAI plugin directory domain verification: the exact token, as plain
    // text. Unset outside production, so it 404s there.
    if (new URL(request.url).pathname === OPENAI_APPS_CHALLENGE_PATH) {
      const token = env.OPENAI_APPS_CHALLENGE?.trim()
      return token
        ? new Response(token, { headers: { 'Content-Type': 'text/plain' } })
        : new Response('Not Found', { status: 404 })
    }

    // Protected Resource Metadata (RFC 9728) — served without auth so clients
    // can discover the authorization server.
    if (new URL(request.url).pathname === PROTECTED_RESOURCE_PATH) {
      return Response.json(
        {
          resource: resourceUrl(request),
          authorization_servers: [authorizationServer(env)],
          bearer_methods_supported: ['header'],
          scopes_supported: ['read', 'write'],
        },
        { headers: CORS_HEADERS }
      )
    }

    let config: ReturnType<typeof parseConfig>
    try {
      config = parseConfig(request, env)
    } catch (e) {
      const message = e instanceof Error ? e.message : 'Invalid request'
      // WWW-Authenticate points clients at the metadata so they start the OAuth flow.
      const resourceMetadata = `${resourceUrl(request)}${PROTECTED_RESOURCE_PATH}`
      return new Response(JSON.stringify({ error: message }), {
        status: 401,
        headers: {
          'Content-Type': 'application/json',
          'WWW-Authenticate': `Bearer resource_metadata="${resourceMetadata}"`,
          ...CORS_HEADERS,
        },
      })
    }

    try {
      let rejected = false
      const server = createServer({
        config,
        ...honchoClients(
          config,
          identityHeaders(
            request.headers.get('User-Agent'),
            request.headers.get(HEADER_PLUGIN)
          )
        ),
        onUnauthorized: () => {
          rejected = true
        },
      })
      const handler = createMcpHandler(server, {
        route: '/',
        // Tool results come back as one JSON body, so the status line is
        // decided after the tool ran and a rejected token can be a real 401.
        enableJsonResponse: true,
        corsOptions: {
          origin: CORS_ORIGIN,
          methods: CORS_METHODS,
          headers: CORS_ALLOWED_HEADERS,
        },
      })
      const response = await handler(request, env, executionCtx)
      if (rejected) {
        // The Honcho API refused this request's OAuth access token. Answer
        // 401 so the MCP client refreshes the token and retries; a tool
        // error inside a 200 would leave it believing it is signed in.
        return invalidTokenResponse(
          `${resourceUrl(request)}${PROTECTED_RESOURCE_PATH}`,
          CORS_HEADERS
        )
      }
      return response
    } catch (e) {
      Sentry.captureException(e)
      const message = e instanceof Error ? e.message : 'Internal server error'
      return new Response(JSON.stringify({ error: message }), {
        status: 500,
        headers: { 'Content-Type': 'application/json', ...CORS_HEADERS },
      })
    }
  },
} satisfies ExportedHandler<Env>)
