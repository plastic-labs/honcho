import { expect, test } from 'bun:test'
import { mkdtemp, readFile, stat, writeFile } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'

import { createHonchoRuntimePlugin } from '../dist/index.js'

const withEnv = async (entries, action) => {
  const previous = new Map()
  for (const [key, value] of Object.entries(entries)) {
    previous.set(key, process.env[key])
    if (value === undefined) {
      delete process.env[key]
      continue
    }
    process.env[key] = value
  }

  try {
    return await action()
  } finally {
    for (const [key, value] of previous.entries()) {
      if (value === undefined) {
        delete process.env[key]
        continue
      }
      process.env[key] = value
    }
  }
}

const withMockFetch = async (implementation, action) => {
  const originalFetch = globalThis.fetch
  globalThis.fetch = implementation
  try {
    return await action()
  } finally {
    globalThis.fetch = originalFetch
  }
}

const jsonResponse = (value, init = {}) =>
  new Response(JSON.stringify(value), {
    status: init.status ?? 200,
    headers: { 'content-type': 'application/json' },
  })

const summary = (content) => ({
  content,
  message_id: 'msg-summary',
  summary_type: 'short',
  created_at: new Date(0).toISOString(),
  token_count: 12,
})

const createHonchoFetch = ({
  failStableHydration = false,
  failSessionContext = false,
  delayMs = 0,
  credits = { out: false },
} = {}) => {
  const calls = []
  const fetch = async (url, init = {}) => {
    if (delayMs) await new Promise((resolve) => setTimeout(resolve, delayMs))
    const target = new URL(typeof url === 'string' ? url : url.toString())
    const method = init.method || 'GET'
    const body = typeof init.body === 'string' ? JSON.parse(init.body) : null
    calls.push({
      method,
      pathname: target.pathname,
      search: target.searchParams,
      body,
    })

    if (method === 'POST' && target.pathname === '/v3/workspaces') {
      return jsonResponse({ id: body.id, metadata: {}, configuration: {} })
    }

    if (method === 'POST' && target.pathname === '/v3/workspaces/kilo/peers') {
      return jsonResponse({
        id: body.id,
        metadata: {},
        configuration: {},
        created_at: new Date(0).toISOString(),
      })
    }

    if (
      method === 'POST' &&
      target.pathname === '/v3/workspaces/kilo/sessions'
    ) {
      return jsonResponse({
        id: body.id,
        metadata: {},
        configuration: {},
        created_at: new Date(0).toISOString(),
        is_active: true,
      })
    }

    if (
      method === 'POST' &&
      /\/v3\/workspaces\/kilo\/sessions\/[^/]+\/peers$/.test(target.pathname)
    ) {
      return new Response(null, { status: 204 })
    }
    if (
      method === 'PUT' &&
      /\/v3\/workspaces\/kilo\/sessions\/[^/]+\/peers\/[^/]+\/config$/.test(
        target.pathname
      )
    ) {
      return new Response(null, { status: 204 })
    }
    if (
      method === 'POST' &&
      target.pathname === '/v3/workspaces/kilo/conclusions'
    ) {
      return jsonResponse(
        body.conclusions.map((item, index) => ({
          id: `obs-${index}`,
          ...item,
          created_at: new Date(0).toISOString(),
        }))
      )
    }
    if (
      method === 'POST' &&
      /\/v3\/workspaces\/kilo\/sessions\/[^/]+\/messages$/.test(target.pathname)
    ) {
      if (credits.out) {
        return jsonResponse(
          { detail: 'Payment required: Insufficient credits. LINK' },
          { status: 402 }
        )
      }
      return jsonResponse([
        {
          id: 'msg-created',
          content: body.content,
          created_at: new Date().toISOString(),
        },
      ])
    }

    if (
      method === 'GET' &&
      /\/v3\/workspaces\/kilo\/peers\/[^/]+\/context$/.test(target.pathname)
    ) {
      if (failStableHydration) {
        return jsonResponse({ message: 'context unavailable' }, { status: 400 })
      }
      const peerId = decodeURIComponent(target.pathname.split('/').at(-2))
      return jsonResponse({
        peer_id: peerId,
        target_id: null,
        representation:
          peerId === 'kilo'
            ? 'The assistant is working on kilo-honcho.'
            : 'The user prefers concise engineering analysis.',
        peer_card: ['Keep changes narrowly scoped.'],
      })
    }

    if (
      method === 'GET' &&
      /\/v3\/workspaces\/kilo\/sessions\/[^/]+\/summaries$/.test(
        target.pathname
      )
    ) {
      if (failStableHydration) {
        return jsonResponse(
          { message: 'summaries unavailable' },
          { status: 400 }
        )
      }
      return jsonResponse({
        id: decodeURIComponent(target.pathname.split('/').at(-2)),
        short_summary: summary(
          'Recent work focused on Honcho memory injection.'
        ),
        long_summary: null,
      })
    }

    if (
      method === 'POST' &&
      /\/v3\/workspaces\/kilo\/peers\/[^/]+\/chat$/.test(target.pathname)
    ) {
      if (failStableHydration) {
        return jsonResponse({ message: 'chat unavailable' }, { status: 400 })
      }
      return jsonResponse({ content: 'Durable project memory is available.' })
    }

    if (
      method === 'GET' &&
      /\/v3\/workspaces\/kilo\/sessions\/[^/]+\/context$/.test(target.pathname)
    ) {
      if (failSessionContext) {
        return jsonResponse({ message: 'context unavailable' }, { status: 400 })
      }
      return jsonResponse({
        messages: [],
        summary: summary('Prompt-specific session summary.'),
        peer_representation: `Prompt memory for ${target.searchParams.get('search_query')}`,
        peer_card: null,
      })
    }

    throw new Error(
      `Unexpected Honcho request in test: ${method} ${target.pathname}`
    )
  }
  fetch.calls = calls
  return fetch
}

const createPluginHarness = async (rootDir, configPath, toasts = []) => {
  const plugin = createHonchoRuntimePlugin(
    configPath ? { configPath } : undefined
  )
  return plugin({
    client: {
      app: {
        log: async () => undefined,
      },
      tui: {
        showToast: async ({ body }) => toasts.push(body.message),
      },
    },
    project: {
      id: 'kilo',
      worktree: rootDir,
    },
    directory: rootDir,
    worktree: rootDir,
    serverUrl: new URL('http://127.0.0.1:4096'),
    $: {},
  })
}

const runWithHarness = async (action, fetchOptions, settings) => {
  const rootDir = await mkdtemp(path.join(os.tmpdir(), 'honcho-context-root-'))
  const homeDir = await mkdtemp(path.join(os.tmpdir(), 'honcho-context-home-'))
  const configPath = settings ? path.join(homeDir, 'honcho.json') : undefined
  const activityDir = path.join(
    path.dirname(configPath ?? path.join(homeDir, '.honcho', 'config.json')),
    'kilo',
    'sessions'
  )
  if (configPath) {
    await writeFile(
      configPath,
      `${JSON.stringify(settings, null, 2)}\n`,
      'utf-8'
    )
  }
  const fetch = createHonchoFetch(fetchOptions)
  return withMockFetch(fetch, () =>
    withEnv(
      {
        HOME: homeDir,
        USER: 'test-user',
        XDG_CONFIG_HOME: undefined,
        HONCHO_API_KEY: 'test-key',
        HONCHO_URL: undefined,
        HONCHO_BASE_URL: undefined,
        KILO_CONFIG_DIR: undefined,
      },
      async () => {
        const toasts = []
        const hooks = await createPluginHarness(rootDir, configPath, toasts)
        const readActivityFile = async (sessionID) =>
          JSON.parse(
            await readFile(path.join(activityDir, `${sessionID}.json`), 'utf-8')
          )
        return action({ hooks, fetch, activityDir, readActivityFile, toasts })
      }
    )
  )
}

const systemInput = (extra = {}) => ({
  sessionID: 'ses-test',
  model: { providerID: 'test-provider', modelID: 'test-model' },
  ...extra,
})

test('system transform injects Honcho memory when Kilo provides no prompt text', async () => {
  await runWithHarness(async ({ hooks }) => {
    const output = { system: [] }

    await hooks['experimental.chat.system.transform'](systemInput(), output)

    expect(output.system).toHaveLength(2)
    expect(output.system[0]).toContain('## Honcho Memory')
    expect(output.system[1]).toContain(
      'The user prefers concise engineering analysis.'
    )
    expect(output.system[1]).not.toContain('Prompt memory for')
  })
})

test('tools recall mode injects instructions without hydrating stable context', async () => {
  await runWithHarness(
    async ({ hooks, fetch }) => {
      const output = { system: [] }

      await hooks['experimental.chat.system.transform'](systemInput(), output)

      expect(output.system).toHaveLength(1)
      expect(output.system[0]).toContain('## Honcho Memory')
      expect(output.system.join('\n')).not.toContain(
        'The user prefers concise engineering analysis.'
      )
      expect(fetch.calls).toHaveLength(0)
    },
    undefined,
    { hosts: { kilo: { recallMode: 'tools' } } }
  )
})

test('system transform seals the stable context on the first turn', async () => {
  const originalNow = Date.now
  try {
    let now = 1_000_000
    Date.now = () => now

    await runWithHarness(async ({ hooks, fetch }) => {
      const firstOutput = { system: [] }
      await hooks['experimental.chat.system.transform'](
        systemInput(),
        firstOutput
      )
      const callsAfterFirstTurn = fetch.calls.length

      now += 301_000
      const secondOutput = { system: [] }
      await hooks['experimental.chat.system.transform'](
        systemInput(),
        secondOutput
      )

      expect(firstOutput.system).toHaveLength(2)
      expect(secondOutput.system).toEqual(firstOutput.system)
      expect(fetch.calls).toHaveLength(callsAfterFirstTurn)
    })
  } finally {
    Date.now = originalNow
  }
})

test('chat.message skips recall for trivial prompt text', async () => {
  await runWithHarness(async ({ hooks, fetch }) => {
    const chatOutput = {
      message: {
        id: 'msg-trivial',
        role: 'user',
        time: { created: Date.now() },
      },
      parts: [{ type: 'text', text: 'ok' }],
    }

    await hooks['chat.message']({ sessionID: 'ses-test' }, chatOutput)

    expect(chatOutput.parts).toHaveLength(1)
    const sessionContextCalls = fetch.calls.filter(
      (call) =>
        call.method === 'GET' &&
        /\/sessions\/[^/]+\/context$/.test(call.pathname)
    )
    expect(sessionContextCalls).toHaveLength(0)
  })
})

test('prompt-specific memory is attached in messages.transform, not saved through chat.message', async () => {
  await runWithHarness(async ({ hooks, fetch }) => {
    const chatOutput = {
      message: {
        id: 'msg-prompt',
        role: 'user',
        time: { created: Date.now() },
      },
      parts: [{ type: 'text', text: 'fix memory injection' }],
    }

    await hooks['chat.message']({ sessionID: 'ses-test' }, chatOutput)

    // Kilo persists chat.message parts, so recall must not be added here.
    expect(chatOutput.parts).toHaveLength(1)

    const step = () => ({
      messages: [
        {
          info: { id: 'msg-prompt', role: 'user' },
          parts: [
            { id: 'prt_user', type: 'text', text: 'fix memory injection' },
          ],
        },
      ],
    })
    const first = step()
    await hooks['experimental.chat.messages.transform']({}, first)
    const second = step()
    await hooks['experimental.chat.messages.transform']({}, second)

    const synthetic = first.messages[0].parts.find(
      (part) => part.type === 'text' && part.synthetic
    )
    expect(synthetic).toBeDefined()
    expect(synthetic?.messageID).toBe('msg-prompt')
    expect(synthetic?.id).toMatch(/^prt_[0-9a-f]{12}[A-Za-z0-9_-]{14}$/)
    expect(synthetic?.text).toContain('Prompt memory for memory-injection')
    // Every step gets the same bytes, so the provider prompt cache keeps hitting.
    expect(second.messages[0].parts).toEqual(first.messages[0].parts)

    const targeted = fetch.calls.find(
      (call) =>
        call.method === 'GET' &&
        /\/sessions\/[^/]+\/context$/.test(call.pathname) &&
        call.search.get('search_query') === 'memory-injection'
    )
    expect(targeted).toBeDefined()
    expect(targeted.search.get('peer_perspective')).toBe('test-user')
    expect(targeted.search.get('peer_target')).toBe('test-user')

    const systemOutput = { system: [] }
    await hooks['experimental.chat.system.transform'](
      systemInput(),
      systemOutput
    )
    expect(systemOutput.system.join('\n')).not.toContain('Prompt memory for')
  })
})

test('tool.execute.after records significant tool use to Honcho', async () => {
  await runWithHarness(async ({ hooks, fetch }) => {
    await hooks['tool.execute.after'](
      {
        tool: 'bash',
        sessionID: 'ses-tool',
        callID: 'call-1',
        args: { command: 'npm test' },
      },
      { title: 'Bash output', output: 'Tests passed', metadata: {} }
    )

    const saved = fetch.calls.find(
      (call) =>
        call.method === 'POST' &&
        /\/sessions\/[^/]+\/messages$/.test(call.pathname) &&
        call.body?.messages?.some((msg) =>
          msg.content?.includes('[Tool] Ran: npm test')
        )
    )
    expect(saved).toBeDefined()
  })
})

test('system transform skips Kilo title generation and calls without a session', async () => {
  await runWithHarness(async ({ hooks, fetch }) => {
    const before = fetch.calls.length
    for (const sessionID of ['title-ses-test', undefined]) {
      const output = { system: ['base'] }
      await hooks['experimental.chat.system.transform'](
        systemInput({ sessionID }),
        output
      )
      expect(output.system).toEqual(['base'])
    }
    expect(fetch.calls.length).toBe(before)
  })
})

test('dispose waits for event work still in flight', async () => {
  await runWithHarness(
    async ({ hooks }) => {
      let finished = false
      // Kilo does not await the event hook, so this work is still running when dispose starts.
      void hooks
        .event({
          event: {
            type: 'session.created',
            properties: { info: { id: 'ses-dispose', version: '7.8.3' } },
          },
        })
        .then(() => {
          finished = true
        })
      await hooks.dispose()
      expect(finished).toBe(true)
    },
    { delayMs: 40 }
  )
})

test('the agent session config is sent once per session and process', async () => {
  await runWithHarness(
    async ({ hooks, fetch }) => {
      for (const id of ['msg-a', 'msg-b']) {
        await hooks['chat.message'](
          { sessionID: 'ses-config' },
          {
            message: { id, role: 'user', time: { created: Date.now() } },
            parts: [{ type: 'text', text: 'fix memory injection' }],
          }
        )
      }
      const puts = fetch.calls.filter(
        (call) =>
          call.method === 'PUT' && call.pathname.endsWith('/peers/kilo/config')
      )
      expect(puts).toHaveLength(1)
      expect(puts[0].body).toEqual({ observe_me: false, observe_others: false })
    },
    undefined,
    {
      peerName: 'eri',
      hosts: { kilo: { observationMode: 'unified', removeUserPrefix: true } },
    }
  )
})

test('keyword auto-conclusions are off unless autoConclusions is true', async () => {
  const prompt = {
    message: { id: 'msg-pref', role: 'user', time: { created: Date.now() } },
    parts: [{ type: 'text', text: 'I prefer squash merges' }],
  }
  const conclusionPosts = (fetch) =>
    fetch.calls.filter(
      (call) =>
        call.method === 'POST' &&
        call.pathname === '/v3/workspaces/kilo/conclusions'
    )
  await runWithHarness(async ({ hooks, fetch }) => {
    await hooks['chat.message'](
      { sessionID: 'ses-auto-off' },
      structuredClone(prompt)
    )
    expect(conclusionPosts(fetch)).toHaveLength(0)
  })
  await runWithHarness(
    async ({ hooks, fetch }) => {
      await hooks['chat.message'](
        { sessionID: 'ses-auto-on' },
        structuredClone(prompt)
      )
      expect(conclusionPosts(fetch)).toHaveLength(1)
    },
    undefined,
    { hosts: { kilo: { autoConclusions: true } } }
  )
})

test('the activity file records the session link, the recall block, and the system snapshot', async () => {
  await runWithHarness(async ({ hooks, activityDir, readActivityFile }) => {
    await hooks['chat.message'](
      { sessionID: 'ses_activity' },
      {
        message: {
          id: 'msg-recall',
          role: 'user',
          time: { created: Date.now() },
        },
        parts: [{ type: 'text', text: 'fix memory injection' }],
      }
    )
    await hooks['experimental.chat.system.transform'](
      systemInput({ sessionID: 'ses_activity' }),
      { system: [] }
    )

    const activity = await readActivityFile('ses_activity')
    expect(activity.state).toBe('active')
    expect(activity.workspace).toBe('kilo')
    expect(activity.userPeer).toBe('test-user')
    expect(activity.sessionUrl).toBe(
      `https://app.honcho.dev/explore?workspace=kilo&view=sessions&session=${encodeURIComponent(activity.session)}`
    )
    expect(activity.recall.messageId).toBe('msg-recall')
    expect(activity.recall.text).toContain('Prompt memory for memory-injection')
    expect(activity.profile.text).toContain(
      'The user prefers concise engineering analysis.'
    )
    // The file holds memory text, so only the owner can read it.
    expect(
      (await stat(path.join(activityDir, 'ses_activity.json'))).mode & 0o777
    ).toBe(0o600)
  })
})

test('the activity file reports a failed Honcho call, then clears it after a success', async () => {
  await runWithHarness(
    async ({ hooks, readActivityFile }) => {
      await hooks['chat.message'](
        { sessionID: 'ses_failing' },
        {
          message: {
            id: 'msg-fail',
            role: 'user',
            time: { created: Date.now() },
          },
          parts: [{ type: 'text', text: 'fix memory injection' }],
        }
      )
      const failed = await readActivityFile('ses_failing')
      expect(failed.state).toBe('error')
      expect(failed.error).toContain('context unavailable')

      await hooks['tool.execute.after'](
        {
          tool: 'bash',
          sessionID: 'ses_failing',
          callID: 'call-1',
          args: { command: 'npm test' },
        },
        { title: 'Bash output', output: 'Tests passed', metadata: {} }
      )
      const recovered = await readActivityFile('ses_failing')
      expect(recovered.state).toBe('active')
      expect(recovered.error).toBeUndefined()
    },
    { failSessionContext: true }
  )
})

test('out of credits is told once and stays on the activity file until a message is saved', async () => {
  const credits = { out: true }
  await runWithHarness(
    async ({ hooks, readActivityFile, toasts }) => {
      const say = (id) =>
        hooks['chat.message'](
          { sessionID: 'ses_credits' },
          {
            message: { id, role: 'user', time: { created: Date.now() } },
            parts: [{ type: 'text', text: 'fix memory injection' }],
          }
        )
      const paused = { state: 'paused', error: 'Insufficient credits. LINK' }

      await say('msg-1')
      expect(await readActivityFile('ses_credits')).toMatchObject(paused)
      // A call that needs no credits still works, and does not end the pause.
      await hooks['experimental.chat.system.transform'](
        systemInput({ sessionID: 'ses_credits' }),
        { system: [] }
      )
      expect(await readActivityFile('ses_credits')).toMatchObject(paused)
      await say('msg-2')
      expect(toasts).toEqual([
        expect.stringContaining('Insufficient credits. LINK'),
      ])

      credits.out = false
      await say('msg-3')
      const resumed = await readActivityFile('ses_credits')
      expect(resumed.state).toBe('active')
      expect(resumed.error).toBeUndefined()
      expect(toasts.slice(1)).toEqual([expect.stringContaining('saving again')])
    },
    { credits }
  )
})

test("session.deleted removes the session's activity file", async () => {
  await runWithHarness(async ({ hooks, activityDir }) => {
    await hooks['chat.message'](
      { sessionID: 'ses_gone' },
      {
        message: {
          id: 'msg-gone',
          role: 'user',
          time: { created: Date.now() },
        },
        parts: [{ type: 'text', text: 'fix memory injection' }],
      }
    )
    await hooks.event({
      event: {
        type: 'session.deleted',
        properties: { info: { id: 'ses_gone' }, sessionID: 'ses_gone' },
      },
    })
    await expect(
      stat(path.join(activityDir, 'ses_gone.json'))
    ).rejects.toThrow()
  })
})

test('without an API key the system prompt has the agent offer setup', async () => {
  const rootDir = await mkdtemp(path.join(os.tmpdir(), 'honcho-nudge-root-'))
  const homeDir = await mkdtemp(path.join(os.tmpdir(), 'honcho-nudge-home-'))
  await withEnv(
    {
      HOME: homeDir,
      USER: 'test-user',
      XDG_CONFIG_HOME: undefined,
      HONCHO_API_KEY: undefined,
      HONCHO_URL: undefined,
      HONCHO_BASE_URL: undefined,
      CI: undefined,
    },
    async () => {
      const hooks = await createPluginHarness(rootDir)
      const output = { system: [] }
      await hooks['experimental.chat.system.transform'](systemInput(), output)
      expect(output.system).toHaveLength(1)
      expect(output.system[0]).toContain('offer once')
      expect(output.system[0]).toContain('call honcho_setup')
      expect(output.system[0]).toContain('Never ask for the key in chat')
      expect(output.system[0]).toContain('/honcho')
      expect(output.system[0]).not.toContain('npx')
    }
  )
})

test('CI runs without an API key get no setup offer', async () => {
  for (const [ci, offered] of [
    ['true', false],
    ['1', false],
    ['false', true],
    ['0', true],
  ]) {
    const rootDir = await mkdtemp(path.join(os.tmpdir(), 'honcho-ci-root-'))
    const homeDir = await mkdtemp(path.join(os.tmpdir(), 'honcho-ci-home-'))
    await withEnv(
      {
        HOME: homeDir,
        USER: 'test-user',
        XDG_CONFIG_HOME: undefined,
        HONCHO_API_KEY: undefined,
        HONCHO_URL: undefined,
        HONCHO_BASE_URL: undefined,
        CI: ci,
      },
      async () => {
        const hooks = await createPluginHarness(rootDir)
        const output = { system: [] }
        await hooks['experimental.chat.system.transform'](systemInput(), output)
        expect(output.system.length > 0).toBe(offered)
      }
    )
  }
})

test("text Kilo adds itself, like @-mentioned file contents, is not saved as the user's words", async () => {
  await runWithHarness(async ({ hooks, fetch }) => {
    await hooks['chat.message'](
      { sessionID: 'ses_synthetic' },
      {
        message: {
          id: 'msg-file',
          role: 'user',
          time: { created: Date.now() },
        },
        parts: [
          { type: 'text', text: 'review the parser' },
          {
            type: 'text',
            text: 'Called the Read tool with the following input: SECRET FILE CONTENTS',
            synthetic: true,
          },
        ],
      }
    )
    const saved = fetch.calls.filter(
      (call) =>
        call.method === 'POST' &&
        /\/sessions\/[^/]+\/messages$/.test(call.pathname)
    )
    expect(saved).toHaveLength(1)
    expect(saved[0].body.messages[0].content).toBe('review the parser')
  })
})

test('an unreadable shared config pauses Honcho instead of breaking every hook', async () => {
  const rootDir = await mkdtemp(path.join(os.tmpdir(), 'honcho-broken-root-'))
  const homeDir = await mkdtemp(path.join(os.tmpdir(), 'honcho-broken-home-'))
  const configPath = path.join(homeDir, 'honcho.json')
  await writeFile(configPath, '{ "apiKey": "key", ')
  const fetch = createHonchoFetch()
  await withMockFetch(fetch, () =>
    withEnv(
      {
        HOME: homeDir,
        USER: 'test-user',
        XDG_CONFIG_HOME: undefined,
        HONCHO_API_KEY: 'env-key',
      },
      async () => {
        const hooks = await createPluginHarness(rootDir, configPath)
        await hooks['chat.message'](
          { sessionID: 'ses_broken' },
          {
            message: {
              id: 'msg-broken',
              role: 'user',
              time: { created: Date.now() },
            },
            parts: [{ type: 'text', text: 'fix memory injection' }],
          }
        )
        const output = { system: [] }
        await hooks['experimental.chat.system.transform'](
          systemInput({ sessionID: 'ses_broken' }),
          output
        )
        expect(output.system).toEqual([])
        expect(fetch.calls).toHaveLength(0)
        const activity = JSON.parse(
          await readFile(
            path.join(homeDir, 'kilo', 'sessions', 'ses_broken.json'),
            'utf-8'
          )
        )
        expect(activity.state).toBe('error')
        expect(activity.error).toContain('could not be read')
      }
    )
  )
})

test('two Kilo chats in one folder each get recall for the same topic', async () => {
  await runWithHarness(async ({ hooks }) => {
    const attached = async (sessionID, id) => {
      await hooks['chat.message'](
        { sessionID },
        {
          message: { id, role: 'user', time: { created: Date.now() } },
          parts: [{ type: 'text', text: 'fix memory injection' }],
        }
      )
      const step = {
        messages: [
          {
            info: { id, role: 'user', sessionID },
            parts: [
              { id: `prt_${id}`, type: 'text', text: 'fix memory injection' },
            ],
          },
        ],
      }
      await hooks['experimental.chat.messages.transform']({}, step)
      return step.messages[0].parts.some((part) => part.synthetic)
    }
    expect(await attached('ses_chat_a', 'msg-a')).toBe(true)
    expect(await attached('ses_chat_b', 'msg-b')).toBe(true)
  })
})

test("compaction gets no recalled memory, so Kilo's saved summary cannot contain it", async () => {
  await runWithHarness(async ({ hooks }) => {
    await hooks['chat.message'](
      { sessionID: 'ses_compact' },
      {
        message: { id: 'msg-c', role: 'user', time: { created: Date.now() } },
        parts: [{ type: 'text', text: 'fix memory injection' }],
      }
    )
    const request = () => ({
      messages: [
        {
          info: { id: 'msg-c', role: 'user', sessionID: 'ses_compact' },
          parts: [{ id: 'prt_c', type: 'text', text: 'fix memory injection' }],
        },
      ],
    })
    const compactionContext = { context: [] }
    await hooks['experimental.session.compacting'](
      { sessionID: 'ses_compact' },
      compactionContext
    )
    expect(compactionContext.context.join('\n')).not.toContain(
      'Prompt memory for'
    )
    const compactionRequest = request()
    await hooks['experimental.chat.messages.transform']({}, compactionRequest)
    expect(
      compactionRequest.messages[0].parts.some((part) => part.synthetic)
    ).toBe(false)
    // The next normal step gets recall again.
    const nextStep = request()
    await hooks['experimental.chat.messages.transform']({}, nextStep)
    expect(nextStep.messages[0].parts.some((part) => part.synthetic)).toBe(true)
  })
})
