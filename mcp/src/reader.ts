import {
  AuthenticationError,
  Honcho,
  NotFoundError,
  Peer,
  Session,
} from '@honcho-ai/sdk'

function checkId(kind: string, id: string): string {
  if (!/^[a-zA-Z0-9_-]{1,512}$/.test(id)) {
    throw new Error(
      `${kind} ID must be 1 to 512 letters, numbers, underscores, or hyphens`
    )
  }
  return id
}

/**
 * The client for read-only tools. The SDK's own client get-or-creates the
 * workspace before its first call, and each peer, session or workspace it is
 * asked for. A read-only OAuth token may not do that, and with any other key a
 * mistyped ID would be created. This one looks them up instead.
 */
export class HonchoReader extends Honcho {
  constructor(options: ConstructorParameters<typeof Honcho>[0]) {
    super(options)
    // The SDK has no option for this, so these replace two of its private
    // members. read-only.test.ts fails if an SDK upgrade stops using them.
    const getOrCreate = this['_getOrCreateWorkspace'].bind(this)
    this['_workspaceReady'] = Promise.resolve()
    this['_getOrCreateWorkspace'] = (id: string) =>
      this.find('Workspace', '/v3/workspaces/list', id, () => getOrCreate(id))
  }

  /** A handle on the peer, made without a request. */
  override async peer(id: string): Promise<Peer> {
    return new Peer(checkId('Peer', id), this.workspaceId, this.http)
  }

  /** A handle on the session, made without a request. */
  override async session(id: string): Promise<Session> {
    return new Session(checkId('Session', id), this.workspaceId, this.http)
  }

  async peerMetadata(id: string): Promise<Record<string, unknown>> {
    const path = `/v3/workspaces/${this.workspaceId}/peers/list`
    const peer = await this.find('Peer', path, id, () => super.peer(id))
    return peer.metadata ?? {}
  }

  async sessionMetadata(id: string): Promise<Record<string, unknown>> {
    const path = `/v3/workspaces/${this.workspaceId}/sessions`
    const getOrCreate = async () => {
      // Peer and scope keys may create sessions, so first check that this one
      // is there to read: they get a 401 here when it isn't.
      await this.http.get(`${path}/${id}/summaries`)
      return super.session(id)
    }
    const session = await this.find('Session', `${path}/list`, id, getOrCreate)
    return session.metadata ?? {}
  }

  /**
   * The API has no GET for one peer, session or workspace, so this finds it in
   * its list. Listing workspaces takes an admin key, and listing peers and
   * sessions a workspace key. A narrower key is refused with a 401 and falls
   * back to `getOrCreate`, which can only reach what the key is already for.
   */
  private async find<T extends { metadata?: Record<string, unknown> }>(
    kind: string,
    listPath: string,
    id: string,
    getOrCreate: () => Promise<T>
  ): Promise<T> {
    const filters = { id: checkId(kind, id) }
    let items: T[]
    try {
      const page = await this.http.post<{ items: T[] }>(listPath, {
        body: { filters },
      })
      items = page.items
    } catch (e) {
      if (e instanceof AuthenticationError) return getOrCreate()
      throw e
    }
    if (!items[0]) throw new NotFoundError(`${kind} ${id} not found`)
    return items[0]
  }
}
