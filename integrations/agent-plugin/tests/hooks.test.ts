/**
 * Black-box tests for the built hook bundle, run the way hooks.json runs it:
 * `node dist/hook.mjs <event>` with the spec's JSON on stdin and a scrubbed
 * environment, against an in-process mock of the Honcho API. Every non-empty
 * output is checked against the event's 1.1.0 output schema.
 */
import {
  afterAll,
  beforeAll,
  beforeEach,
  describe,
  expect,
  test,
} from 'bun:test'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import type { HookContext } from '../src/common.js'
import { redactSecrets } from '../src/redact.js'
import {
  captureFailedContext,
  captureInstructions,
} from '../src/session-start.js'
import { outputValidator } from './spec.js'

const HOOK = join(import.meta.dir, '..', 'dist', 'hook.mjs')
const HELPER = join(
  import.meta.dir,
  '..',
  'skills',
  'honcho-setup',
  'scripts',
  'honcho.mjs'
)
const now = new Date().toISOString()

interface Seen {
  method: string
  path: string
  // biome-ignore lint/suspicious/noExplicitAny: request bodies of any shape
  body: any
  headers: Record<string, string>
}
const seen: Seen[] = []
/** Lets a test answer a request itself; undefined falls through to the mock. */
let respond:
  | ((method: string, path: string) => Response | undefined)
  | undefined
let server: ReturnType<typeof Bun.serve>
let home: string
let project: string

beforeAll(() => {
  home = mkdtempSync(join(tmpdir(), 'agent-plugin-honcho-test-'))
  project = join(home, 'My Project')
  mkdirSync(project)
  server = Bun.serve({
    port: 0,
    async fetch(req) {
      const url = new URL(req.url)
      const text = req.method === 'GET' ? '' : await req.text()
      const body = text ? JSON.parse(text) : null
      const headers: Record<string, string> = {}
      req.headers.forEach((v, k) => {
        headers[k] = v
      })
      seen.push({ method: req.method, path: url.pathname, body, headers })
      const p = url.pathname
      const answer = respond?.(req.method, p)
      if (answer) return answer
      const ws = p.split('/')[3] ?? 'agent-plugin'
      const base = {
        workspace_id: ws,
        metadata: {},
        configuration: {},
        created_at: now,
      }
      if (p === '/v3/workspaces') return Response.json({ ...base, id: body.id })
      if (/\/(sessions|peers)$/.test(p) && !/\/sessions\/[^/]+\/peers$/.test(p))
        return Response.json({ ...base, id: body.id, is_active: true })
      if (p.endsWith('/context'))
        return Response.json({
          peer_id: 'tester',
          target_id: 'tester',
          representation: 'MOCK REPRESENTATION',
          peer_card: ['MOCK CARD ITEM'],
        })
      if (p.endsWith('/summaries'))
        return Response.json({
          id: 's',
          short_summary: null,
          long_summary: {
            content: 'MOCK SUMMARY',
            message_id: 1,
            summary_type: 'long',
            created_at: now,
            token_count: 2,
          },
        })
      if (p.endsWith('/conclusions/query'))
        return Response.json([
          {
            id: 'c1',
            content: 'MOCK CONCLUSION prefers pnpm',
            observer_id: 'tester',
            observed_id: 'tester',
            session_id: null,
            created_at: now,
          },
        ])
      if (p.endsWith('/messages')) return Response.json([])
      return Response.json({})
    },
  })
})

afterAll(() => {
  server.stop(true)
  rmSync(home, { recursive: true, force: true })
})

beforeEach(() => {
  seen.length = 0
  respond = undefined
  rmSync(join(home, '.honcho'), { recursive: true, force: true })
})

function writeFile(file: Record<string, unknown>) {
  mkdirSync(join(home, '.honcho'), { recursive: true })
  writeFileSync(join(home, '.honcho', 'config.json'), JSON.stringify(file))
}

function writeConfig(block: Record<string, unknown>) {
  writeFile({ hosts: { 'agent-plugin': { schemaVersion: 2, ...block } } })
}

const signedIn = () => ({
  apiKey: 'test-key',
  baseUrl: `http://127.0.0.1:${server.port}`,
  peerName: 'tester',
})

async function runHook(
  event: string,
  input: Record<string, unknown>
): Promise<string> {
  const proc = Bun.spawn(['node', HOOK, event], {
    cwd: join(import.meta.dir, '..'),
    stdin: Buffer.from(JSON.stringify(input)),
    stdout: 'pipe',
    stderr: 'pipe',
    // Only what the spec guarantees, plus HOME for the config file. Never
    // process.env: a developer's real HONCHO_API_KEY must not reach these runs.
    env: {
      PATH: process.env.PATH ?? '',
      HOME: home,
      PLUGIN_ROOT: join(import.meta.dir, '..'),
      PLUGIN_DATA: join(home, 'plugin-data'),
    },
  })
  const [stdout, code] = await Promise.all([
    new Response(proc.stdout).text(),
    proc.exited,
  ])
  expect(code).toBe(0)
  return stdout
}

async function runHelper(...args: string[]): Promise<string> {
  const proc = Bun.spawn(['node', HELPER, ...args], {
    stdout: 'pipe',
    stderr: 'pipe',
    env: { PATH: process.env.PATH ?? '', HOME: home },
  })
  const [stdout, code] = await Promise.all([
    new Response(proc.stdout).text(),
    proc.exited,
  ])
  expect(code).toBe(0)
  return stdout
}

function parsed(stdout: string, def: string): { additional_context: string } {
  const out = JSON.parse(stdout)
  const validate = outputValidator(def)
  expect(validate(out) ? [] : validate.errors).toEqual([])
  return out
}

const start = {
  hook_event_name: 'SessionStart',
  session_id: 'client-1',
  cwd: '',
}
const prompt = (text: string) => ({
  hook_event_name: 'UserPromptSubmit',
  session_id: 'client-1',
  cwd: project,
  prompt: text,
})

describe('hooks', () => {
  test('without a credential every hook says nothing and never calls the API', async () => {
    expect(await runHook('session-start', { ...start, cwd: project })).toBe('')
    expect(await runHook('user-prompt-submit', prompt('hello'))).toBe('')
    expect(await runHook('not-an-event', start)).toBe('')
    expect(seen).toHaveLength(0)
  })

  test('session start injects memory, and on a self-hosted server keeps replies off the cloud MCP', async () => {
    writeConfig(signedIn())
    const out = parsed(
      await runHook('session-start', { ...start, cwd: project }),
      'sessionStartOutput'
    )
    expect(Object.keys(out)).toEqual(['additional_context'])
    const text = out.additional_context
    expect(text).toContain('MOCK CARD ITEM')
    expect(text).toContain('MOCK REPRESENTATION')
    expect(text).toContain('MOCK SUMMARY')
    expect(text).toContain('session agent-my-project, your peer agent')
    // The mock is a self-hosted server, which the bundled MCP server can't reach.
    expect(text).toContain('self-hosted Honcho')
    expect(text).not.toContain('add_messages_to_session')

    const peers = seen.find(
      (r) =>
        r.path === '/v3/workspaces/agent-plugin/sessions/agent-my-project/peers'
    )
    expect(peers?.body).toEqual({
      tester: { observe_me: true, observe_others: false },
      agent: { observe_me: false, observe_others: false },
    })
    expect(seen.at(-1)?.headers['x-honcho-plugin']).toMatch(
      /^agent-plugin-honcho\//
    )
    expect(seen.at(-1)?.headers.authorization).toBe('Bearer test-key')
  })

  test('a project with a git remote is named from the remote', async () => {
    writeConfig(signedIn())
    const repo = join(home, 'checkout')
    mkdirSync(repo, { recursive: true })
    Bun.spawnSync(['git', 'init', '-q'], { cwd: repo })
    Bun.spawnSync(
      ['git', 'remote', 'add', 'origin', 'git@github.com:Acme/Widgets.git'],
      {
        cwd: repo,
      }
    )
    const out = parsed(
      await runHook('session-start', { ...start, cwd: repo }),
      'sessionStartOutput'
    )
    expect(out.additional_context).toContain('session agent-acme-widgets,')
  })

  test('a prompt is recorded redacted, and adds no context by default', async () => {
    writeConfig(signedIn())
    const out = await runHook(
      'user-prompt-submit',
      prompt('deploy with HONCHO_API_KEY=hch_abcdefghijklmnopqrstuvwxyz please')
    )
    expect(out).toBe('')
    const posts = seen.filter((r) => r.path.endsWith('/messages'))
    expect(posts).toHaveLength(1)
    expect(posts[0].path).toBe(
      '/v3/workspaces/agent-plugin/sessions/agent-my-project/messages'
    )
    expect(posts[0].body.messages[0]).toMatchObject({
      peer_id: 'tester',
      content: 'deploy with HONCHO_API_KEY=[redacted] please',
      metadata: {
        source: 'agent-plugin-honcho',
        hook: 'UserPromptSubmit',
        client_session_id: 'client-1',
      },
    })
    expect(seen.some((r) => r.path.endsWith('/conclusions/query'))).toBe(false)
  })

  test('with promptContext on, matching conclusions come back as context', async () => {
    writeConfig({ ...signedIn(), promptContext: true })
    const out = parsed(
      await runHook('user-prompt-submit', prompt('which package manager?')),
      'userPromptSubmitOutput'
    )
    expect(out.additional_context).toContain('- MOCK CONCLUSION prefers pnpm')
    expect(seen.some((r) => r.path.endsWith('/messages'))).toBe(true)
  })

  test('a user name Honcho ids do not allow is made into a valid peer id', async () => {
    writeConfig({ ...signedIn(), peerName: 'first.last' })
    await runHook('user-prompt-submit', prompt('hello'))
    const post = seen.find((r) => r.path.endsWith('/messages'))
    expect(post?.body.messages[0].peer_id).toBe('first-last')
  })

  test('an unresponsive Honcho cannot hold up session start', async () => {
    const hung = Bun.serve({
      port: 0,
      fetch: () => new Promise<Response>(() => {}),
    })
    try {
      writeConfig({ ...signedIn(), baseUrl: `http://127.0.0.1:${hung.port}` })
      const began = Date.now()
      const out = parsed(
        await runHook('session-start', { ...start, cwd: project }),
        'sessionStartOutput'
      )
      expect(Date.now() - began).toBeLessThan(8_000)
      expect(out.additional_context).toContain('did not answer in time')
    } finally {
      hung.stop(true)
    }
  }, 15_000)

  test('a refused credential is not mistaken for working capture', async () => {
    const refusing = Bun.serve({
      port: 0,
      fetch: () => Response.json({ detail: 'bad key' }, { status: 401 }),
    })
    try {
      writeConfig({
        ...signedIn(),
        baseUrl: `http://127.0.0.1:${refusing.port}`,
      })
      const out = parsed(
        await runHook('session-start', { ...start, cwd: project }),
        'sessionStartOutput'
      )
      expect(out.additional_context).toContain('refused')
      expect(out.additional_context).toContain('not being recorded')
      expect(out.additional_context).not.toContain('records the user')
    } finally {
      refusing.stop(true)
    }
  })

  test.each([
    ['peers', /\/sessions\/[^/]+\/peers$/],
    ['context', /\/context$/],
    ['summaries', /\/summaries$/],
  ])('a credential refused on %s is not mistaken for working capture', async (_, route) => {
    writeConfig(signedIn())
    respond = (_method, path) =>
      route.test(path)
        ? Response.json({ detail: 'forbidden' }, { status: 403 })
        : undefined
    const out = parsed(
      await runHook('session-start', { ...start, cwd: project }),
      'sessionStartOutput'
    )
    expect(out.additional_context).toContain('refused')
    expect(out.additional_context).not.toContain('records the user')
  })

  test('a write that may have landed is not sent again', async () => {
    writeConfig(signedIn())
    respond = (method, path) =>
      method === 'POST' && path.endsWith('/messages')
        ? Response.json({ detail: 'boom' }, { status: 500 })
        : undefined
    await runHook('user-prompt-submit', prompt('hello'))
    expect(seen.filter((r) => r.path.endsWith('/messages'))).toHaveLength(1)
  })

  test('a write to a missing session adds the peers and retries once', async () => {
    writeConfig(signedIn())
    let writes = 0
    respond = (method, path) =>
      method === 'POST' && path.endsWith('/messages') && writes++ === 0
        ? Response.json({ detail: 'not found' }, { status: 404 })
        : undefined
    await runHook('user-prompt-submit', prompt('hello'))
    const paths = seen.map((r) => r.path)
    expect(paths.filter((p) => p.endsWith('/messages'))).toHaveLength(2)
    expect(paths.some((p) => /\/sessions\/[^/]+\/peers$/.test(p))).toBe(true)
  })

  test('running out of credits is told once per conversation, and so is the return', async () => {
    writeConfig(signedIn())
    const send = async (session_id = 'client-1') => {
      const out = await runHook('user-prompt-submit', {
        ...prompt('hello'),
        session_id,
      })
      return out && parsed(out, 'userPromptSubmitOutput').additional_context
    }
    expect(await send()).toBe('')

    respond = (method, path) =>
      method === 'POST' && path.endsWith('/messages')
        ? Response.json(
            { detail: 'Payment required: Insufficient credits. LINK' },
            { status: 402 }
          )
        : undefined
    expect(await send()).toContain('Insufficient credits. LINK')
    expect(await send()).toBe('')
    expect(await send('client-2')).toContain('Insufficient credits. LINK')

    respond = undefined
    expect(await send()).toContain('saving this conversation again')
    expect(await send()).toBe('')
  })

  test('an empty prompt is ignored', async () => {
    writeConfig(signedIn())
    expect(await runHook('user-prompt-submit', prompt('   '))).toBe('')
    expect(seen).toHaveLength(0)
  })

  test("the honcho CLI's top-level key never turns capture on", async () => {
    const url = `http://127.0.0.1:${server.port}`
    // What the honcho CLI's paste-key login leaves, with no hosts block yet.
    writeFile({ apiKey: 'cli-key', environmentUrl: url, workspace: 'cli-ws' })
    expect(await runHook('session-start', { ...start, cwd: project })).toBe('')
    expect(await runHook('user-prompt-submit', prompt('hello'))).toBe('')
    // A block the helper has written to doesn't inherit it either.
    writeFile({
      apiKey: 'cli-key',
      environmentUrl: url,
      hosts: { 'agent-plugin': { peerName: 'tester' } },
    })
    expect(await runHook('user-prompt-submit', prompt('hello'))).toBe('')
    expect(seen).toHaveLength(0)
    expect(await runHelper('status')).toContain('capture: off (not signed in)')
  })

  test('a long prompt is cut without splitting a character', async () => {
    writeConfig(signedIn())
    await runHook('user-prompt-submit', prompt(`${'a'.repeat(7_999)}😀 more`))
    const post = seen.find((r) => r.path.endsWith('/messages'))
    expect(post?.body.messages[0].content).toBe('a'.repeat(7_999))
  })

  test('an expired sign-in that cannot refresh shows as signed out', async () => {
    writeConfig({
      peerName: 'tester',
      oauth: {
        accessToken: 'old',
        refreshToken: '',
        accessExpiresAt: Math.floor(Date.now() / 1000) - 3_600,
        clientId: 'honcho-cli',
        scope: '',
      },
    })
    const out = parsed(
      await runHook('session-start', { ...start, cwd: project }),
      'sessionStartOutput'
    )
    expect(out.additional_context).toContain('sign-in expired')
    expect(seen).toHaveLength(0)
    expect(await runHelper('status')).toContain('capture: off (signed out')
  })
})

describe('redaction', () => {
  test.each([
    [
      '-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXk=\n-----END OPENSSH PRIVATE KEY-----\nok',
      '[redacted private key]\nok',
    ],
    [
      'key: -----BEGIN RSA PRIVATE KEY-----\nMIIEow',
      'key: [redacted private key]',
    ],
    [
      '{"password": "hunter2", "user": "bob"}',
      '{"password": [redacted], "user": "bob"}',
    ],
    [
      'config:\n  api_key: abc123\n  name: demo',
      'config:\n  api_key: [redacted]\n  name: demo',
    ],
    ['curl -H "X-Api-Key: abc123def" x', 'curl -H "X-Api-Key: [redacted]" x'],
    ['use Bearer eyJhbGciOiJIUzI1NiJ9abc', 'use Bearer [redacted]'],
    [
      'Authorization: Bearer abcdefghijklmnop',
      'Authorization: Bearer [redacted]',
    ],
    ['stripe sk_live_51Habcdefghijklmnop done', 'stripe [redacted] done'],
    [`google AIza${'B'.repeat(35)} x`, 'google [redacted] x'],
    ['jwt eyJhbGciOiJI.eyJzdWIiOiIx.c2lnbmF0dXJl here', 'jwt [redacted] here'],
    [
      'HONCHO_API_KEY=hch_abcdefghijklmnopqrstuvwxyz go',
      'HONCHO_API_KEY=[redacted] go',
    ],
    ['postgres://app:s3cret@db:5432/x', 'postgres://app:[redacted]@db:5432/x'],
    // Whole values: spaces, commas and escaped quotes don't end them early
    [
      'db:\n  password: correct horse battery\n  db_password: abc,def\nok',
      'db:\n  password: [redacted]\n  db_password: [redacted]\nok',
    ],
    ['{"api_key": "ab\\"cdef", "n": 1}', '{"api_key": [redacted], "n": 1}'],
    ['curl -H "X-Api-Key: abc def" x', 'curl -H "X-Api-Key: [redacted]" x'],
    ['PASSWORD="ab\\"cd" make', 'PASSWORD=[redacted] make'],
    ['SECRET_TOKEN="abc\ndef"\nNEXT=1', 'SECRET_TOKEN=[redacted]\nNEXT=1'],
    ['SECRET="C:\\keys\\"\nok', 'SECRET=[redacted]\nok'],
  ])('%p is redacted', (text, want) => {
    expect(redactSecrets(text)).toBe(want)
  })

  test.each([
    'Fix the auth token: it expires too fast',
    'const token: string = getToken()',
    'a bearer token is a credential',
    'max tokens: 4000 for this run',
  ])('prose and code like %p are left alone', (text) => {
    expect(redactSecrets(text)).toBe(text)
  })
})

describe('capture instructions', () => {
  const ctx = (baseUrl: string) =>
    ({
      config: { workspace: 'agent-plugin', baseUrl },
      userPeerId: 'tester',
      aiPeerId: 'agent',
      sessionId: 'agent-my-project',
    }) as unknown as HookContext

  test('on Honcho cloud the agent records only its reply, through MCP', () => {
    const text = captureInstructions(ctx('https://api.honcho.dev'))
    expect(text).toContain('never record them yourself')
    expect(text).toContain(
      'workspace_id "agent-plugin", session_id "agent-my-project" and one message from peer_id "agent"'
    )
  })

  test('on Honcho cloud a refused credential sends the agent back to recording both sides', () => {
    const text = captureFailedContext(ctx('https://api.honcho.dev'))
    expect(text).toContain('record both sides')
    expect(text).not.toContain('never record them yourself')
  })
})
