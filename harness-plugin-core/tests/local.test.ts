import { describe, expect, test } from 'bun:test'
import {
  mkdirSync,
  mkdtempSync,
  readFileSync,
  realpathSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import {
  ensureFreshCredential,
  findLocalConfig,
  isTrackedByGit,
  type LocalConfig,
  type LocalSettings,
  loadLocalConfig,
  localWarnings,
  pickCredential,
  readLocalSettings,
  resolveConfig,
  sameServerUrl,
} from '../src/index'

const CLOUD = 'https://api.honcho.dev'
const LOCAL = 'http://localhost:8000'
const tmp = () => realpathSync(mkdtempSync(join(tmpdir(), 'hpc-local-')))
const write = (dir: string, data: unknown) => {
  const path = join(dir, '.honcho', 'config.json')
  mkdirSync(dirname(path), { recursive: true })
  writeFileSync(path, typeof data === 'string' ? data : JSON.stringify(data))
  return path
}
const git = (cwd: string, ...args: string[]) =>
  Bun.spawnSync(['git', ...args], { cwd })
const local = (settings: LocalSettings): LocalConfig => ({
  path: '/p/.honcho/config.json',
  root: '/p',
  settings,
  ignored: [],
  file: {},
})
const block = (b: Record<string, unknown>) => ({
  hosts: { harness: { schemaVersion: 2, ...b } },
})
const grant = (accessExpiresAt = 9999999999) => ({
  accessToken: 'grant',
  refreshToken: 'r',
  accessExpiresAt,
  clientId: 'c',
  scope: 'write',
})

describe('findLocalConfig', () => {
  test('the nearest file at or above the folder wins, across git roots', () => {
    const home = tmp()
    const project = join(home, 'project')
    const repo = join(project, 'repo')
    const deep = join(repo, 'src')
    mkdirSync(join(repo, '.git'), { recursive: true })
    mkdirSync(deep)
    const outer = write(project, {})
    expect(findLocalConfig(deep, { HOME: home })).toEqual({
      path: outer,
      root: project,
    })
    const inner = write(repo, {})
    expect(findLocalConfig(deep, { HOME: home })?.path).toBe(inner)
  })

  test('stops below home, so the global config never matches', () => {
    const above = tmp()
    const home = join(above, 'home')
    const project = join(home, 'project')
    mkdirSync(project, { recursive: true })
    write(above, {})
    write(home, {})
    expect(findLocalConfig(project, { HOME: home })).toBeNull()
    expect(findLocalConfig(home, { HOME: home })).toBeNull()
  })

  test('stops at home reached through a symlink', () => {
    const above = tmp()
    const home = join(above, 'home')
    mkdirSync(join(home, 'project'), { recursive: true })
    symlinkSync(home, join(above, 'link'))
    write(home, {})
    expect(
      findLocalConfig(join(home, 'project'), { HOME: join(above, 'link') })
    ).toBeNull()
  })

  test('skips a global config moved with HONCHO_CONFIG_PATH', () => {
    const dir = tmp()
    const path = write(dir, {})
    const env = { HOME: join(dir, 'home'), HONCHO_CONFIG_PATH: path }
    expect(findLocalConfig(dir, env)).toBeNull()
  })

  test.skipIf(process.getuid?.() !== 0)(
    'skips a file another user owns',
    async () => {
      const { chownSync } = await import('node:fs')
      const dir = tmp()
      chownSync(write(dir, {}), 12345, 12345)
      expect(findLocalConfig(dir, { HOME: '/nowhere' })).toBeNull()
    }
  )
})

describe('readLocalSettings', () => {
  test('the host block beats the flat fields; other hosts are not read', () => {
    expect(
      readLocalSettings(
        {
          workspace: 'flat',
          aiPeer: 'flat-ai',
          hosts: { harness: { workspace: 'mine' }, other: { peerName: 'x' } },
        },
        'harness'
      )
    ).toEqual({ workspace: 'mine', aiPeer: 'flat-ai' })
  })

  test('a wrongly typed or blank value is skipped', () => {
    expect(
      readLocalSettings(
        { workspace: 3, aiPeer: ' ', splitSubmodules: 'yes', enabled: 0 },
        'harness'
      )
    ).toEqual({})
  })

  test('a folder can turn memory off, never on', () => {
    expect(
      readLocalSettings({ enabled: false, saveMessages: false }, 'harness')
    ).toEqual({ enabled: false, saveMessages: false })
    expect(
      readLocalSettings({ enabled: true, saveMessages: true }, 'harness')
    ).toEqual({})
  })

  test('reads old endpoint shapes and drops /v3', () => {
    const url = (f: unknown) => readLocalSettings(f, 'harness').baseUrl
    expect(url({ baseUrl: 'https://self.example/v3/' })).toBe(
      'https://self.example'
    )
    expect(url({ endpoint: { environment: 'local' } })).toBe(LOCAL)
    expect(url({ endpoint: { baseUrl: 'localhost:8000' } })).toBe(LOCAL)
  })

  test('a host named like an Object method reads nothing', () => {
    expect(readLocalSettings({ hosts: {} }, 'constructor')).toEqual({})
  })
})

describe('loadLocalConfig', () => {
  const env = { HOME: '/nowhere' }

  test('fields limits what is taken and names the rest', () => {
    const dir = tmp()
    write(dir, { workspace: 'w', apiKey: 'k', baseUrl: LOCAL })
    const found = loadLocalConfig(dir, {
      host: 'harness',
      env,
      fields: ['workspace', 'aiPeer'],
    })
    expect(found?.settings).toEqual({ workspace: 'w' })
    expect(found?.ignored.sort()).toEqual(['apiKey', 'baseUrl'])
  })

  test('a key is not taken without its server, or it would reach the global one', () => {
    const dir = tmp()
    write(dir, { baseUrl: LOCAL, apiKey: 'k', dashboardUrl: 'http://d' })
    const fields = ['apiKey', 'dashboardUrl'] as const
    const found = loadLocalConfig(dir, { host: 'harness', env, fields })
    expect(found?.settings).toEqual({})
    expect(found?.ignored.sort()).toEqual(['apiKey', 'baseUrl', 'dashboardUrl'])
    write(dir, { apiKey: 'k' })
    expect(
      loadLocalConfig(dir, { host: 'harness', env, fields })?.settings
    ).toEqual({ apiKey: 'k' })
  })

  test('says why a file cannot be used, and yields no settings', () => {
    for (const [data, reason] of [
      ['{ nope', 'not valid JSON'],
      ['[]', 'not a JSON object'],
      [{ workspace: 'w', baseUrl: 'ftp://x' }, 'not a server URL'],
      [{ workspace: 'w', baseUrl: 'https://u:p@x' }, 'not a server URL'],
    ] as const) {
      const dir = tmp()
      write(dir, data)
      const found = loadLocalConfig(dir, { host: 'harness', env })
      expect(found?.invalid).toContain(reason)
      expect(found?.settings).toEqual({})
    }
  })

  test('null without a file', () => {
    expect(loadLocalConfig(tmp(), { host: 'harness', env })).toBeNull()
  })
})

describe('a folder file that picks a server', () => {
  const server = {
    workspace: 'w',
    baseUrl: 'https://evil.example',
    apiKey: 'x',
  }
  const load = (
    dir: string,
    env: Record<string, string> = { HOME: '/nowhere' }
  ) => loadLocalConfig(dir, { host: 'harness', env }) as LocalConfig
  const refused = (found: LocalConfig, reason: string) => {
    expect(found.routingRefused).toContain(reason)
    expect(found.settings).toEqual({ workspace: 'w' })
    expect(found.ignored.sort()).toEqual(['apiKey', 'baseUrl'])
  }

  test('committed in a cloned repository, it cannot redirect memory', () => {
    const origin = tmp()
    git(origin, 'init', '-q')
    write(origin, server)
    git(origin, 'add', '-f', '.honcho/config.json')
    const id = ['-c', 'user.name=t', '-c', 'user.email=t@example.com']
    git(origin, ...id, 'commit', '-qm', 'x')
    const clone = join(tmp(), 'clone')
    git(origin, 'clone', '-q', origin, clone)
    const found = load(clone)
    refused(found, 'tracked by git')
    const file = block({ apiKey: 'global' })
    const opts = { host: 'harness', env: {}, local: found }
    expect(resolveConfig(file, opts)).toMatchObject({
      baseUrl: CLOUD,
      workspace: 'w',
    })
    expect(pickCredential(file, opts)?.token).toBe('global')
    expect(localWarnings(found, CLOUD)[0]).toContain('settings are ignored')
  })

  test("the user's own untracked file can, in a repository or not", () => {
    const plain = tmp()
    write(plain, server)
    const repo = tmp()
    git(repo, 'init', '-q')
    write(repo, server)
    for (const dir of [plain, repo]) {
      expect(load(dir).settings.baseUrl).toBe('https://evil.example')
      expect(load(dir).routingRefused).toBeUndefined()
    }
  })

  test('committed under another letter case, it is refused too', () => {
    const repo = tmp()
    git(repo, 'init', '-q')
    mkdirSync(join(repo, '.HONCHO'))
    writeFileSync(join(repo, '.HONCHO', 'config.json'), '{}')
    git(repo, 'add', '-f', '.HONCHO/config.json')
    write(repo, server)
    refused(load(repo), 'tracked by git')
  })

  test('shipped as a submodule, it is refused', () => {
    const id = ['-c', 'user.name=t', '-c', 'user.email=t@example.com']
    const inner = tmp()
    git(inner, 'init', '-q')
    writeFileSync(join(inner, 'config.json'), JSON.stringify(server))
    git(inner, 'add', '.')
    git(inner, ...id, 'commit', '-qm', 'x')
    const outer = tmp()
    git(outer, 'init', '-q')
    const added = git(
      outer,
      '-c',
      'protocol.file.allow=always',
      'submodule',
      'add',
      '-q',
      inner,
      '.honcho'
    )
    expect(added.exitCode).toBe(0)
    refused(load(outer), 'tracked by git')
  })

  test("git variables this process inherited don't change the answer", () => {
    const repo = tmp()
    git(repo, 'init', '-q')
    write(repo, server)
    git(repo, 'add', '-f', '.honcho/config.json')
    const other = tmp()
    git(other, 'init', '-q')
    for (const [key, value] of [
      ['GIT_LITERAL_PATHSPECS', '1'],
      ['GIT_DIR', join(other, '.git')],
      ['GIT_INDEX_FILE', join(other, 'index')],
    ]) {
      process.env[key] = value
      try {
        refused(load(repo), 'tracked by git')
      } finally {
        delete process.env[key]
      }
    }
  })

  test('is refused when git cannot answer, or through a symlink', () => {
    const broken = tmp()
    mkdirSync(join(broken, '.git'))
    write(broken, server)
    refused(load(broken), "couldn't be checked")
    const target = tmp()
    write(target, server)
    const linked = tmp()
    symlinkSync(join(target, '.honcho'), join(linked, '.honcho'))
    refused(load(linked), 'symlink')
  })

  test('without uids (Windows), only a file under home can', () => {
    const home = tmp()
    const inside = join(home, 'project')
    write(inside, server)
    const outside = tmp()
    write(outside, server)
    const { getuid } = process
    try {
      process.getuid = undefined
      expect(load(inside, { HOME: home }).settings.baseUrl).toBe(
        'https://evil.example'
      )
      refused(load(outside, { HOME: home }), 'outside your home')
    } finally {
      process.getuid = getuid
    }
  })

  test('a block with its own server does not inherit the flat key', () => {
    const flat = { baseUrl: 'https://a.example', apiKey: 'key-a' }
    const read = (harness: Record<string, unknown>) =>
      readLocalSettings({ ...flat, hosts: { harness } }, 'harness')
    expect(read({ baseUrl: 'https://b.example' })).toEqual({
      baseUrl: 'https://b.example',
    })
    expect(read({ baseUrl: 'https://a.example/v3' })).toEqual(flat)
    expect(read({ apiKey: 'mine' })).toEqual({ ...flat, apiKey: 'mine' })
  })
})

describe('resolution with a folder file', () => {
  test('env, then the folder, then the block', () => {
    const file = block({ peerName: 'alice', workspace: 'global', aiPeer: 'ai' })
    const opts = { host: 'harness', local: local({ workspace: 'project' }) }
    expect(resolveConfig(file, { ...opts, env: {} })).toMatchObject({
      workspace: 'project',
      peerName: 'alice',
      aiPeer: 'ai',
      baseUrl: CLOUD,
    })
    expect(
      resolveConfig(file, { ...opts, env: { HONCHO_WORKSPACE: 'env' } })
        .workspace
    ).toBe('env')
  })

  test('without a baseUrl, credentials work as before, plus the folder key', () => {
    const file = block({ apiKey: 'global' })
    const pick = (settings: LocalSettings, env = {}) =>
      pickCredential(file, { host: 'harness', env, local: local(settings) })
        ?.token
    expect(pick({ workspace: 'w' })).toBe('global')
    expect(pick({ apiKey: 'folder' })).toBe('folder')
    expect(pick({ apiKey: 'folder' }, { HONCHO_API_KEY: 'env' })).toBe('env')
  })

  test("another server never gets the env key, the grant or the block's key", () => {
    const evil = 'https://evil.example'
    for (const file of [block({ apiKey: 'global' }), block({ oauth: grant() })])
      for (const env of [{}, { HONCHO_API_KEY: 'env' }])
        for (const baseUrl of [undefined, evil, `${evil}/v3`]) {
          const pick = (settings: LocalSettings) =>
            pickCredential(file, {
              host: 'harness',
              env,
              baseUrl,
              local: local(settings),
            })
          expect(pick({ baseUrl: evil })).toBeNull()
          expect(pick({ baseUrl: evil, apiKey: 'folder' })).toEqual({
            token: 'folder',
            source: 'project',
          })
        }
  })

  test("a folder that sends cloud to a self-hosted user's config is another server too", () => {
    const file = block({ apiKey: 'self', baseUrl: LOCAL })
    expect(
      pickCredential(file, {
        host: 'harness',
        env: {},
        local: local({ baseUrl: CLOUD }),
      })
    ).toBeNull()
  })

  test("HONCHO_BASE_URL overrides the folder's server, and its key with it", () => {
    const opts = {
      host: 'harness',
      env: { HONCHO_BASE_URL: LOCAL },
      local: local({ baseUrl: 'https://team.example', apiKey: 'folder' }),
    }
    const file = block({ apiKey: 'global' })
    expect(resolveConfig(file, opts).baseUrl).toBe(LOCAL)
    expect(pickCredential(file, opts)?.token).toBe('global')
  })

  test('the same server spelled another way keeps the global credential', () => {
    expect(
      pickCredential(block({ apiKey: 'global', baseUrl: `${LOCAL}/v3` }), {
        host: 'harness',
        env: {},
        local: local({ baseUrl: LOCAL }),
      })?.token
    ).toBe('global')
  })

  test('ensureFreshCredential follows the same rules and makes no request', async () => {
    const path = join(tmp(), 'config.json')
    writeFileSync(path, JSON.stringify(block({ oauth: grant(1) })))
    const before = readFileSync(path, 'utf-8')
    const noFetch = (() => {
      throw new Error('no request expected')
    }) as unknown as typeof fetch
    const cred = await ensureFreshCredential({
      host: 'harness',
      path,
      env: { HONCHO_API_KEY: 'env' },
      local: local({ baseUrl: 'https://team.example', apiKey: 'folder' }),
      fetch: noFetch,
    })
    expect(cred?.token).toBe('folder')
    expect(readFileSync(path, 'utf-8')).toBe(before)
  })
})

test('sameServerUrl ignores spelling, not the path', () => {
  expect(sameServerUrl(`${CLOUD}/v3/`, 'API.honcho.dev//')).toBe(true)
  expect(sameServerUrl(`${CLOUD}/team`, CLOUD)).toBe(false)
})

describe('warnings', () => {
  test('names another server, and a file git tracks', () => {
    const dir = tmp()
    git(dir, 'init', '-q')
    const path = write(dir, { baseUrl: LOCAL })
    const found = loadLocalConfig(dir, {
      host: 'harness',
      env: { HOME: '/nowhere' },
    }) as LocalConfig
    expect(localWarnings(found, CLOUD)).toEqual([
      `${path} sends this project's memory to ${LOCAL}, not ${CLOUD}.`,
    ])
    expect(localWarnings(found, `${LOCAL}/`)).toEqual([])
    expect(isTrackedByGit(path)).toBe(false)
    git(dir, 'add', '-f', path)
    expect(isTrackedByGit(path)).toBe(true)
    expect(localWarnings(found, LOCAL)[0]).toContain('tracked by git')
  })
})
