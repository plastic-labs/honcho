import type { HonchoHTTPClient } from './http/client'
import type { DeletionPreview, DeletionPreviewResponse } from './types/api'

/** Send a delete with `dry_run`, which counts what it would remove. */
export async function previewDeletion(
  http: HonchoHTTPClient,
  path: string
): Promise<DeletionPreview> {
  const response = await http.delete<DeletionPreviewResponse | undefined>(
    path,
    { query: { dry_run: true } }
  )
  if (response?.dry_run !== true) {
    throw new Error(
      'The server ignored the dry run and performed the delete. It is older than `dry_run`.'
    )
  }
  const { conclusions, ...counts } = response.would_delete
  const { by_level, ...totals } = conclusions
  return {
    target: response.target,
    wouldDelete: { ...counts, conclusions: { ...totals, byLevel: by_level } },
  }
}
