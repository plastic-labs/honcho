import { type LegacyReader, v01Reader } from '@honcho-ai/harness-plugin-core'
import manifest from '../plugin.json'

export const HOST = 'agent-plugin'
export const AI_PEER = 'agent'
export const PLUGIN_NAME = 'agent-plugin-honcho'
export const PLUGIN_VERSION: string = manifest.version

/** Honcho ids allow only letters, digits, `_` and `-`, so `first.last` becomes `first-last`. */
export function toPeerId(name: string): string {
  return name.replace(/[^A-Za-z0-9_-]+/g, '-').replace(/^-+|-+$/g, '') || 'user'
}

/**
 * This plugin had no release before config schema 2, so an unmarked block keeps
 * only its own keys. It never inherits the top level, where the honcho CLI keeps
 * its own key and workspace.
 */
export const legacy: LegacyReader = (file, host) =>
  v01Reader({ hosts: file.hosts }, host)
