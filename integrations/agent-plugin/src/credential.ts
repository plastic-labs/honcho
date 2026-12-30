import type { Credential } from '@honcho-ai/harness-plugin-core'

/**
 * A sign-in that can't work again until the user signs in anew: the server
 * rejected its refresh, or its access token expired with nothing to refresh it.
 * Pass what `ensureFreshCredential` returned, after its refresh attempt.
 */
export function signInExpired(cred: Credential): boolean {
  return (
    cred.source === 'oauth' &&
    (cred.reauthRequired === true ||
      (cred.expired === true && !!cred.expiresAt && !cred.error))
  )
}
