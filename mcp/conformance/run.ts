// Runs the official MCP conformance suite (@modelcontextprotocol/conformance)
// against one of this package's HTTP hosts:
//
//   bun conformance/run.ts http     # src/http.ts, the Docker/self-host path
//   bun conformance/run.ts worker   # src/index.ts under `wrangler dev`, the hosted path
//
// Arguments after the host go to the suite, e.g. `--scenario tools-list`.
//
// The suite cannot send an Authorization header, and both hosts refuse a
// request without one, so the suite talks to a small front that adds a bearer
// token and forwards everything else unchanged. The host checks that token
// against a stand-in Honcho API served here, which accepts it. Nothing reaches
// a real Honcho, so this needs no key and no network beyond npm.
//
// Scenarios for features this server does not implement (prompts, resources,
// logging, completions, sampling, elicitation, and the suite's own fixture
// tools) are listed in expected-failures/<host>.yml. The suite fails the run
// on any other failure, and also when a listed failure starts passing.

import { type ChildProcess, spawn } from 'node:child_process'
import { dirname, join } from 'node:path'

declare const Bun: {
  serve(options: {
    hostname: string
    port: number
    idleTimeout?: number
    fetch(request: Request): Response | Promise<Response>
  }): { port: number; stop(force?: boolean): void }
}
declare const process: {
  argv: string[]
  kill(pid: number, signal?: string): void
  env: Record<string, string | undefined>
  exit(code: number): never
}

// Pinned: the suite is pre-1.0 and adds scenarios often. Bump on purpose and
// update expected-failures/ in the same change.
const SUITE = '@modelcontextprotocol/conformance@0.2.0-alpha.12'

const HOSTS = {
  http: { port: 3311, path: '/mcp' },
  worker: { port: 3312, path: '/' },
} as const
type HostName = keyof typeof HOSTS

const FRONT_PORT = 3310
const FAKE_HONCHO_PORT = 3309
const HERE = dirname(new URL(import.meta.url).pathname)
const PACKAGE_DIR = join(HERE, '..')

const host = process.argv[2] as HostName
if (!(host in HOSTS)) {
  console.error('usage: bun conformance/run.ts <http|worker>')
  process.exit(2)
}
const target = HOSTS[host]
const honchoUrl = `http://127.0.0.1:${FAKE_HONCHO_PORT}`

// Stand-in Honcho: accepts the token check (GET /v3/experimental) and answers
// every other call with an empty list.
const fakeHoncho = Bun.serve({
  hostname: '127.0.0.1',
  port: FAKE_HONCHO_PORT,
  fetch: () =>
    new Response('[]', { headers: { 'Content-Type': 'application/json' } }),
})

// Adds the bearer token, forwards the rest as is.
const front = Bun.serve({
  hostname: '127.0.0.1',
  port: FRONT_PORT,
  idleTimeout: 0,
  async fetch(request) {
    const url = new URL(request.url)
    const headers = new Headers(request.headers)
    headers.set('Authorization', 'Bearer conformance-test')
    headers.delete('host')
    headers.delete('accept-encoding')
    const response = await fetch(
      `http://127.0.0.1:${target.port}${url.pathname}${url.search}`,
      {
        method: request.method,
        headers,
        body: request.body,
        duplex: 'half',
        decompress: false,
      } as RequestInit
    )
    return new Response(response.body, {
      status: response.status,
      headers: response.headers,
    })
  },
})

function startHost(): ChildProcess {
  const env = { ...process.env, HONCHO_API_URL: honchoUrl }
  const command =
    host === 'http'
      ? ['bun', 'src/http.ts']
      : [
          'bunx',
          'wrangler',
          'dev',
          '--ip',
          '127.0.0.1',
          '--port',
          String(target.port),
          '--var',
          `HONCHO_API_URL:${honchoUrl}`,
        ]
  return spawn(command[0], command.slice(1), {
    cwd: PACKAGE_DIR,
    env: {
      ...env,
      HOST: '127.0.0.1',
      PORT: String(target.port),
      WRANGLER_SEND_METRICS: 'false',
    },
    stdio: ['ignore', 'inherit', 'inherit'],
    // Its own process group, so stopping it also stops wrangler's workerd.
    detached: true,
  })
}

async function waitForHost(timeoutMs: number): Promise<void> {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    try {
      // Any HTTP answer means the host is listening.
      await fetch(`http://127.0.0.1:${target.port}${target.path}`, {
        method: 'OPTIONS',
      })
      return
    } catch {
      await new Promise((r) => setTimeout(r, 500))
    }
  }
  throw new Error(`${host} host did not start within ${timeoutMs}ms`)
}

// wrangler stops on Ctrl-C (SIGINT) and takes workerd with it; anything still
// running after that is killed with the whole group.
async function stopHost(child: ChildProcess): Promise<void> {
  const pid = child.pid
  if (!pid || child.exitCode !== null) return
  const exited = new Promise<void>((r) => child.once('exit', () => r()))
  const signal = (name: string) => {
    try {
      process.kill(-pid, name)
    } catch {
      // Already gone.
    }
  }
  signal('SIGINT')
  await Promise.race([exited, new Promise((r) => setTimeout(r, 5_000))])
  signal('SIGKILL')
}

function runSuite(): Promise<number> {
  const args = [
    '-y',
    SUITE,
    'server',
    '--url',
    `http://127.0.0.1:${FRONT_PORT}${target.path}`,
    '--expected-failures',
    join(HERE, 'expected-failures', `${host}.yml`),
    ...process.argv.slice(3),
  ]
  return new Promise((resolve) => {
    const child = spawn('npx', args, { stdio: 'inherit' })
    child.on('exit', (code) => resolve(code ?? 1))
  })
}

const child = startHost()
let code = 1
try {
  await waitForHost(60_000)
  code = await runSuite()
} catch (e) {
  console.error(e instanceof Error ? e.message : e)
} finally {
  await stopHost(child)
  front.stop(true)
  fakeHoncho.stop(true)
}
process.exit(code)
