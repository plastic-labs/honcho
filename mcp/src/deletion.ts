import { type Honcho, NotFoundError } from '@honcho-ai/sdk'
import type { CallToolResult } from '@modelcontextprotocol/sdk/types.js'
import { z } from 'zod'
import { errorResult, textResult } from './types.js'

export const confirmSchema = z
  .boolean()
  .default(false)
  .describe(
    'Leave out first: nothing is deleted, and the result says how much would be. Set to true to delete, once the user has agreed to those counts.'
  )

/**
 * Whether the server knows `dry_run`. One that doesn't ignores it and deletes.
 * Hosted Honcho isn't asked: its gateway refuses a dry run it can't honor.
 */
async function supportsDryRun(honcho: Honcho): Promise<boolean> {
  const { hostname } = new URL(honcho.http.baseURL)
  if (hostname === 'honcho.dev' || hostname.endsWith('.honcho.dev')) return true
  try {
    const spec = await honcho.http.get<{
      paths?: Record<
        string,
        { delete?: { parameters?: { name: string }[] } } | undefined
      >
    }>('/openapi.json')
    return !!spec?.paths?.[
      '/v3/workspaces/{workspace_id}'
    ]?.delete?.parameters?.some((parameter) => parameter.name === 'dry_run')
  } catch (e) {
    if (e instanceof NotFoundError) return false
    throw e
  }
}

/** The answer to a delete sent without `confirm`: what it would remove. */
export async function previewResult(
  honcho: Honcho,
  path: string
): Promise<CallToolResult> {
  if (!(await supportsDryRun(honcho))) {
    return textResult(
      "Nothing was deleted. This Honcho server is too old to say what would be. Tell the user that deleting can't be undone, and call again with confirm: true only if they agree."
    )
  }
  const preview = await honcho.http.delete<
    { dry_run?: boolean; would_delete: object } | undefined
  >(path, { query: { dry_run: true } })
  if (preview?.dry_run !== true) {
    return errorResult(
      "The server ignored the dry run and performed the delete. Tell the user it was deleted, and that it can't be undone."
    )
  }
  return textResult({
    deleted: false,
    would_delete: preview.would_delete,
    next_step:
      "Nothing was deleted yet. Show the user these counts, and that deleting can't be undone. Call again with confirm: true only if they agree.",
  })
}
