/**
 * The plugin as a client loads it: manifests valid against the Agent Plugins
 * 1.1.0 schemas, skills discoverable, icon present, versions in step.
 */
import { describe, expect, test } from 'bun:test'
import { existsSync, readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { schemaValidator } from './spec.js'

const ROOT = join(import.meta.dir, '..')
const json = (file: string) =>
  JSON.parse(readFileSync(join(ROOT, file), 'utf8'))
const manifest = json('plugin.json')

describe('manifests', () => {
  for (const file of ['plugin.json', 'mcp.json', 'hooks.json'] as const) {
    test(`${file} is valid 1.1.0`, () => {
      const validate = schemaValidator(file)
      const doc = json(file)
      expect(validate(doc) ? [] : validate.errors).toEqual([])
      // A component whose $schema version differs from plugin.json's is ignored.
      expect(doc.$schema).toBe(
        manifest.$schema.replace(
          'plugin.schema',
          file.replace('.json', '.schema')
        )
      )
    })
  }

  test('every hook runs the committed bundle with node', () => {
    const { hooks } = json('hooks.json')
    for (const handlers of Object.values(hooks) as Array<
      Array<{ command: string; args: string[] }>
    >) {
      for (const h of handlers) {
        expect(h.command).toBe('node')
        // biome-ignore lint/suspicious/noTemplateCurlyInString: the spec's placeholder
        expect(h.args[0]).toBe('${PLUGIN_ROOT}/dist/hook.mjs')
        expect(existsSync(join(ROOT, 'dist', 'hook.mjs'))).toBe(true)
      }
    }
  })

  test('the MCP header carries the plugin version', () => {
    expect(json('mcp.json').mcpServers.honcho.headers['X-Honcho-Plugin']).toBe(
      `agent-plugin-honcho/${manifest.version}`
    )
  })

  test("the repo's Copilot marketplace lists this directory", () => {
    const market = json('../../.github/plugin/marketplace.json')
    expect(market.plugins).toContainEqual(
      expect.objectContaining({
        name: manifest.name,
        source: './integrations/agent-plugin',
      })
    )
  })

  test('the icon is a 512x512 PNG', () => {
    const png = readFileSync(join(ROOT, 'assets', 'icon.png'))
    expect(png.subarray(1, 4).toString()).toBe('PNG')
    expect([png.readUInt32BE(16), png.readUInt32BE(20)]).toEqual([512, 512])
  })
})

describe('skills', () => {
  const dirs = readdirSync(join(ROOT, 'skills'))
  test('ships honcho-memory and honcho-setup', () => {
    expect(dirs.sort()).toEqual(['honcho-memory', 'honcho-setup'])
  })
  for (const dir of dirs) {
    test(`${dir}: frontmatter name matches the folder and has a description`, () => {
      const text = readFileSync(join(ROOT, 'skills', dir, 'SKILL.md'), 'utf8')
      const front = text.match(/^---\n([\s\S]*?)\n---\n/)?.[1] ?? ''
      expect(front.match(/^name: (.+)$/m)?.[1]).toBe(dir)
      expect(front.match(/^description: (.+)$/m)?.[1]?.length).toBeGreaterThan(
        20
      )
    })
  }
  test('honcho-setup ships its helper', () => {
    expect(
      existsSync(join(ROOT, 'skills', 'honcho-setup', 'scripts', 'honcho.mjs'))
    ).toBe(true)
  })
})
