import manifest from '../plugin.json'

export const HOST = 'agent-plugin'
export const AI_PEER = 'agent'
export const PLUGIN_NAME = 'agent-plugin-honcho'
export const PLUGIN_VERSION: string = manifest.version

/** Honcho ids allow only letters, digits, `_` and `-`, so `first.last` becomes `first-last`. */
export function toPeerId(name: string): string {
  return name.replace(/[^A-Za-z0-9_-]+/g, '-').replace(/^-+|-+$/g, '') || 'user'
}
