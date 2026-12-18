/** Validators built from the vendored Agent Plugins 1.1.0 schemas. */
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import Ajv2020 from 'ajv/dist/2020.js'

const DIR = join(import.meta.dir, 'schemas', '1.1.0')
const ajv = new Ajv2020({ allErrors: true, strict: false })
for (const name of ['plugin', 'mcp', 'hooks'])
  ajv.addSchema(
    JSON.parse(readFileSync(join(DIR, `${name}.schema.json`), 'utf8'))
  )

const BASE = 'https://agent-plugins.org/schemas/1.1.0'

export function schemaValidator(
  file: 'plugin.json' | 'mcp.json' | 'hooks.json'
) {
  const validate = ajv.getSchema(
    `${BASE}/${file.replace('.json', '.schema.json')}`
  )
  if (!validate) throw new Error(`no schema for ${file}`)
  return validate
}

/** Validator for one event's hook output, e.g. `sessionStartOutput`. */
export function outputValidator(def: string) {
  const validate = ajv.getSchema(`${BASE}/hooks.schema.json#/$defs/${def}`)
  if (!validate) throw new Error(`no $def ${def}`)
  return validate
}
