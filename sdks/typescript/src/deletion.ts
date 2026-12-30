import type { HonchoHTTPClient } from './http/client'
import { NotFoundError } from './http/errors'
import type { DeletionPreview, DeletionPreviewResponse } from './types/api'

/**
 * Throw unless the server's OpenAPI spec lists `dry_run` on its deletes: an older
 * server ignores the parameter and deletes. Hosted Honcho isn't asked, since it
 * refuses a dry run it can't honor.
 */
async function requireDryRun(http: HonchoHTTPClient): Promise<void> {
  const { hostname } = new URL(http.baseURL)
  if (hostname === 'honcho.dev' || hostname.endsWith('.honcho.dev')) return

  const spec = await http
    .get<{
      paths?: Record<
        string,
        { delete?: { parameters?: { name: string }[] } } | undefined
      >
    }>('/openapi.json')
    .catch((error: unknown) => {
      // Not the target of the delete, so not the caller's 404.
      if (error instanceof NotFoundError) return undefined
      throw error
    })
  const parameters =
    spec?.paths?.['/v3/workspaces/{workspace_id}']?.delete?.parameters
  if (!parameters?.some((parameter) => parameter.name === 'dry_run')) {
    throw new Error(
      "This server doesn't support `dry_run`, and would have performed the delete, so it wasn't sent. Nothing was deleted. Upgrade the server to preview deletes."
    )
  }
}

/** Send a delete with `dry_run`, which counts what it would remove. */
export async function previewDeletion(
  http: HonchoHTTPClient,
  path: string
): Promise<DeletionPreview> {
  await requireDryRun(http)
  const response = await http.delete<DeletionPreviewResponse | undefined>(
    path,
    { query: { dry_run: true } }
  )
  if (response?.dry_run !== true) {
    throw new Error(
      'The server ignored the dry run and performed the delete. It is older than `dry_run`.'
    )
  }
  const { conclusions, peer_cards, ...counts } = response.would_delete
  const { by_level, ...totals } = conclusions
  return {
    target: response.target,
    wouldDelete: {
      ...counts,
      conclusions: { ...totals, byLevel: by_level },
      ...(peer_cards !== undefined && { peerCards: peer_cards }),
    },
  }
}
