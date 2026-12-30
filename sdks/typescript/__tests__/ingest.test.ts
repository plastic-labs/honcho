/**
 * Ingest Tests
 *
 * Auto workspaces, batched ingest with indexes counted across batches, and
 * releasing records ingested with `derive: 'later'`.
 */

import { beforeAll, describe, expect, test } from 'bun:test'
import { ConflictError, Honcho, type IngestRecord, NotFoundError } from '../src'
import { generateWorkspaceId, requireServer, TEST_CONFIG } from './setup'

function sdk(workspaceId: string, auto?: boolean): Honcho {
  return new Honcho({
    baseURL: TEST_CONFIG.baseURL,
    apiKey: TEST_CONFIG.apiKey,
    workspaceId,
    timeout: TEST_CONFIG.timeout,
    ...(auto === undefined ? {} : { auto }),
  })
}

function* records(count: number): Generator<IngestRecord> {
  for (let n = 0; n < count; n++) {
    yield {
      source: 'discord',
      sourceInstance: 'guild1',
      sourceId: `msg-${n}`,
      createdAt: new Date(Date.UTC(2026, 10, 4, 10, 0, n)),
      container: { id: `chan-${n % 3}`, name: `channel ${n % 3}` },
      author: { id: `user-${n % 4}`, name: `Person ${n % 4}` },
      content: `message ${n}`,
    }
  }
}

async function workspaceAuto(workspaceId: string): Promise<boolean | null> {
  const page = await sdk('default').http.post<{
    items: { id: string; auto?: boolean }[]
  }>('/v3/workspaces/list', { body: { filters: { id: workspaceId } } })
  const found = page.items.find((w) => w.id === workspaceId)
  return found ? (found.auto ?? false) : null
}

describe('ingest', () => {
  beforeAll(async () => {
    await requireServer()
  })

  test('an auto client creates an auto workspace', async () => {
    const id = generateWorkspaceId('ingest-auto')
    await sdk(id, true).getMetadata()
    expect(await workspaceAuto(id)).toBe(true)
  })

  test('an auto client refuses an existing regular workspace', async () => {
    const id = generateWorkspaceId('ingest-regular')
    await sdk(id).getMetadata()
    await expect(sdk(id, true).getMetadata()).rejects.toBeInstanceOf(
      ConflictError
    )
  })

  test('ingest sends every record in batches and numbers them in order', async () => {
    const client = sdk(generateWorkspaceId('ingest-batches'), true)

    const result = await client.ingest(records(250), { derive: 'later' })

    expect(result.records.map((r) => r.index)).toEqual(
      Array.from({ length: 250 }, (_, i) => i)
    )
    expect(new Set(result.records.map((r) => r.outcome))).toEqual(
      new Set(['created'])
    )
    expect(new Set(result.records.map((r) => r.derivation))).toEqual(
      new Set(['deferred'])
    )
    expect(new Set(result.records.map((r) => r.messageId)).size).toBe(250)

    const again = await client.ingest(records(250), { derive: 'later' })
    expect(new Set(again.records.map((r) => r.outcome))).toEqual(
      new Set(['duplicate'])
    )
    expect(again.records.map((r) => r.messageId)).toEqual(
      result.records.map((r) => r.messageId)
    )
  })

  test('ingestDerive releases every deferred record', async () => {
    const client = sdk(generateWorkspaceId('ingest-derive'), true)
    await client.ingest(records(120), { derive: 'later' })

    expect(await client.ingestDerive()).toEqual({ pending: 120, remaining: 0 })
    expect(await client.ingestDerive()).toEqual({ pending: 0, remaining: 0 })
  })

  test('ingest without auto does not create the workspace', async () => {
    const id = generateWorkspaceId('ingest-missing')
    await expect(sdk(id).ingest(records(1))).rejects.toBeInstanceOf(
      NotFoundError
    )
    expect(await workspaceAuto(id)).toBeNull()
  })

  test('ingest into a regular workspace is refused', async () => {
    const client = sdk(generateWorkspaceId('ingest-refused'))
    await client.getMetadata()
    await expect(client.ingest(records(1))).rejects.toBeInstanceOf(
      ConflictError
    )
  })

  test('null fields and long unicode names are sent as the server takes them', async () => {
    const client = sdk(generateWorkspaceId('ingest-nullable'), true)
    const result = await client.ingest([
      {
        source: 'discord',
        sourceInstance: 'guild1',
        sourceId: null,
        revisedAt: null,
        createdAt: '2026-11-04T10:00:00Z',
        container: { id: 'chan-1', name: null, parentId: null },
        author: { id: null, name: '\u{1F600}'.repeat(300), bot: null },
        participants: null,
        metadata: null,
        content: 'hello',
      },
    ])
    expect(result.records.map((r) => r.outcome)).toEqual(['created'])
  })

  test('a bad record throws before its batch is sent', async () => {
    const client = sdk(generateWorkspaceId('ingest-invalid'), true)
    const bad = [...records(3)]
    bad[2] = { ...bad[2], sourceInstance: '' }

    await expect(client.ingest(bad)).rejects.toThrow()
    const sessions = await client.sessions()
    expect(sessions.total).toBe(0)
  })

  test('peers in a window', async () => {
    const client = sdk(generateWorkspaceId('ingest-window'), true)
    await client.ingest(records(12), { derive: 'later' })

    // Records 0-4 are from before 10:00:05: Person 0 wrote 0 and 4.
    const until = new Date(Date.UTC(2026, 10, 4, 10, 0, 5))
    const peers = await (await client.ingestPeers({ until, size: 2 })).toArray()
    expect([peers[0].displayName, peers[0].messages]).toEqual(['Person 0', 2])
    expect(peers.map((p) => p.messages).sort()).toEqual([1, 1, 1, 2])

    const recent = await (
      await client.ingestPeers({ since: '2026-11-04T10:00:10Z' })
    ).toArray()
    expect(
      Object.fromEntries(recent.map((p) => [p.displayName, p.messages]))
    ).toEqual({ 'Person 0': 0, 'Person 1': 0, 'Person 2': 1, 'Person 3': 1 })
  })

  test('review an import before deriving it', async () => {
    const client = sdk(generateWorkspaceId('ingest-review'), true)
    await client.ingest(records(12), { derive: 'later' })

    const status = await client.ingestStatus()
    expect(status.records.deferred).toBe(12)
    expect([status.peers, status.sessions]).toEqual([4, 3])
    expect(status.deferredTokens).toBeGreaterThan(0)

    const peers = await (await client.ingestPeers({ size: 2 })).toArray()
    expect(peers.map((p) => p.messages)).toEqual([3, 3, 3, 3])
    expect(new Set(peers.map((p) => p.displayName))).toEqual(
      new Set(['Person 0', 'Person 1', 'Person 2', 'Person 3'])
    )
    expect(peers[0].accounts[0].sourceInstance).toBe('guild1')

    const sessions = await (await client.ingestSessions()).toArray()
    expect(new Set(sessions.map((s) => s.displayName))).toEqual(
      new Set(['channel 0', 'channel 1', 'channel 2'])
    )

    const excluded = peers[0].peerId
    await (await client.peer(excluded)).setConfiguration({ observeMe: false })
    expect((await client.ingestStatus()).peersNotModeled).toBe(1)
    const after = await (await client.ingestPeers()).toArray()
    expect(after.filter((p) => !p.modeled).map((p) => p.peerId)).toEqual([
      excluded,
    ])
  })

  test('after the dry run, a new account is held until it is released or discarded', async () => {
    const client = sdk(generateWorkspaceId('ingest-hold'), true)
    const [first, ...rest] = records(3)
    await client.ingest([first], { derive: 'now' })
    const held = await client.ingest(rest, { derive: 'auto' })
    expect(held.records.map((r) => r.derivation)).toEqual(['held', 'held'])

    const status = await client.ingestStatus()
    expect(status.records.held).toBe(2)
    expect(status.peersHeld).toBe(2)
    const [keep, drop] = held.records.map((r) => r.peerId ?? '')
    const listed = await (await client.ingestPeers({ held: true })).toArray()
    expect(listed.map((p) => p.peerId).sort()).toEqual([keep, drop].sort())
    expect(
      listed.every((p) => p.held === 1 && p.heldSince instanceof Date)
    ).toBe(true)

    const released = await client.ingestRelease([keep])
    const discarded = await client.ingestDiscard([drop])
    expect(released).toEqual({ peers: [keep], records: 1 })
    expect(discarded).toEqual({ peers: [drop], records: 1 })
    const after = await client.ingestStatus()
    expect([after.records.held, after.records.discarded]).toEqual([0, 1])
  })

  test('the hold settings round-trip through the workspace configuration', async () => {
    const client = sdk(generateWorkspaceId('ingest-hold-config'), true)
    await client.ingest(records(1), { derive: 'later' })
    await client.setConfiguration({
      organizer: { holdNewAccounts: false, holdMinutes: 15 },
    })

    const organizer = (await client.getConfiguration()).organizer
    expect(organizer?.holdNewAccounts).toBe(false)
    expect(organizer?.holdMinutes).toBe(15)
  })

  test('in the dry run, link and unlink move stored records and are logged', async () => {
    const client = sdk(generateWorkspaceId('ingest-link'), true)
    const stored = await client.ingest(records(8), { derive: 'later' })
    const peers = await (await client.ingestPeers()).toArray()
    const [keep, merge] = peers.map((p) => p.peerId)
    const account = peers[1].accounts[0]

    const linked = await client.ingestLink([keep, merge])
    expect(linked.merged).toEqual([merge])
    expect(linked.movedRecords).toBe(2)
    expect(linked.sessions.length).toBeGreaterThan(0)
    expect((await (await client.ingestPeers()).toArray()).length).toBe(3)

    const unlinked = await client.ingestUnlink({
      peer: keep,
      account: {
        source: account.source,
        sourceInstance: account.sourceInstance,
        id: account.id ?? '',
      },
    })
    expect(unlinked.peerId).toBe(merge)
    expect(unlinked.movedRecords).toBe(2)

    const decisions = await (await client.ingestDecisions()).toArray()
    expect(decisions.map((d) => [d.action, d.actor])).toEqual([
      ['unlinked', 'person'],
      ['linked', 'person'],
    ])
    expect(decisions[1].accounts.map((a) => a.peerId)).toEqual([merge])
    const aboutMerge = await (
      await client.ingestDecisions({ peer: merge })
    ).toArray()
    expect(aboutMerge.length).toBe(2)
    // Why the moved account's record is where it is: the link, then the unlink.
    const moved = stored.records.find((r) => r.peerId === merge)
    expect(moved?.recordId).toBeDefined()
    const aboutRecord = await (
      await client.ingestDecisions({ recordId: moved?.recordId })
    ).toArray()
    expect(aboutRecord.map((d) => d.action)).toEqual(['unlinked', 'linked'])
    await expect(client.ingestUndoSuggestion('missing')).rejects.toBeInstanceOf(
      NotFoundError
    )
  })

  test('a linked-away peer shows mergedInto and can be left out of the list', async () => {
    const client = sdk(generateWorkspaceId('ingest-merged'), true)
    await client.ingest(records(8), { derive: 'later' })
    const peers = await (await client.ingestPeers()).toArray()
    const [keep, merge] = peers.map((p) => p.peerId)
    const account = peers[1].accounts[0]
    const mergedInto = async (options?: { excludeMerged?: boolean }) =>
      new Map(
        (await (await client.peers({ size: 1, ...options })).toArray()).map(
          (p) => [p.id, p.mergedInto]
        )
      )
    expect([...(await mergedInto()).values()]).not.toContain(keep)

    await client.ingestLink([keep, merge])

    const listed = await mergedInto()
    expect(listed.get(merge)).toBe(keep)
    expect(listed.get(keep)).toBeUndefined()
    // Every page of the list keeps the option.
    const unmerged = await mergedInto({ excludeMerged: true })
    expect(unmerged.has(merge)).toBe(false)
    expect(unmerged.has(keep)).toBe(true)
    const peer = await client.peer(merge)
    expect(peer.mergedInto).toBe(keep)

    await client.ingestUnlink({
      peer: keep,
      account: {
        source: account.source,
        sourceInstance: account.sourceInstance,
        id: account.id ?? '',
      },
    })
    await peer.refresh()
    expect(peer.mergedInto).toBeUndefined()
    expect((await mergedInto({ excludeMerged: true })).has(merge)).toBe(true)
  })

  test('reset shows in status at once', async () => {
    const client = sdk(generateWorkspaceId('ingest-reset'), true)
    await client.ingest(records(8), { derive: 'later' })

    const reset = await client.ingestReset()
    expect(reset.sessions.length).toBe(3)
    const status = await client.ingestStatus()
    expect(status.records).toEqual({
      deferred: 0,
      pending: 0,
      queued: 0,
      derived: 0,
      failed: 0,
      deleted: 0,
      held: 0,
      discarded: 0,
    })
    expect(status.sessions).toBe(0)
  })

  test('a suggestions refresh is queued once and shows in status', async () => {
    const client = sdk(generateWorkspaceId('ingest-suggest'), true)
    await client.ingest(records(4), { derive: 'later' })

    // The deriver runs the refresh; this test server has none, so it waits.
    expect(await client.ingestRefreshSuggestions()).toBe(true)
    expect(await client.ingestRefreshSuggestions()).toBe(false)
    const status = await client.ingestStatus()
    expect(status.suggestions).toEqual({
      rules: { high: 0, low: 0 },
      model: { high: 0, low: 0 },
      bots: { high: 0, low: 0 },
      noisySessions: { high: 0, low: 0 },
      refreshing: true,
    })
    expect((await client.ingestSuggestions()).items).toEqual([])
    await expect(
      client.ingestAcceptSuggestion('missing')
    ).rejects.toBeInstanceOf(NotFoundError)
    await expect(
      client.ingestDismissSuggestion('missing')
    ).rejects.toBeInstanceOf(NotFoundError)
  })

  test('a delete in the dry run removes the record for good', async () => {
    const client = sdk(generateWorkspaceId('ingest-delete'), true)
    await client.ingest(records(2), { derive: 'later' })

    const deleted = await client.ingest([
      {
        op: 'delete',
        source: 'discord',
        sourceInstance: 'guild1',
        sourceId: 'msg-0',
      },
    ])
    expect(deleted.records[0].outcome).toBe('deleted')
    const again = await client.ingest(
      (function* () {
        yield* records(1)
      })(),
      { derive: 'auto' }
    )
    expect(again.records[0].reason).toBe('deleted')
  })

  test('a sync state is saved, guarded by its revision, and forgotten', async () => {
    const client = sdk(generateWorkspaceId('ingest-sync'), true)
    await client.ingest(records(1), { derive: 'later' })
    expect(await client.ingestSyncState('discord', 'guild1')).toBeNull()

    const first = await client.ingestSaveSyncState('discord', 'guild1', {
      'chan-0': 'msg-0',
    })
    const second = await client.ingestSaveSyncState(
      'discord',
      'guild1',
      { 'chan-0': 'msg-1' },
      {
        revision: first.revision,
        lastRecordAt: new Date(Date.UTC(2026, 10, 4)),
      }
    )
    await expect(
      client.ingestSaveSyncState(
        'discord',
        'guild1',
        {},
        { revision: first.revision }
      )
    ).rejects.toBeInstanceOf(ConflictError)

    const state = await client.ingestSyncState('discord', 'guild1')
    expect(state?.position).toEqual({ 'chan-0': 'msg-1' })
    expect(state?.revision).toBe(second.revision)
    const status = await client.ingestStatus()
    expect(status.sources.map((s) => s.sourceInstance)).toEqual(['guild1'])
    expect(await client.ingestForgetSyncState('discord', 'guild1')).toBe(true)
    expect(await client.ingestForgetSyncState('discord', 'guild1')).toBe(false)
  })

  test('the organizer can be told to only suggest and skip the model', async () => {
    const client = sdk(generateWorkspaceId('organizer-apply'), true)
    await client.ingest(records(1), { derive: 'later' }) // creates it as an auto workspace
    await client.setConfiguration({
      organizer: { apply: false, modelEnabled: false },
    })
    const config = await client.getConfiguration()
    expect(config.organizer?.apply).toBe(false)
    expect(config.organizer?.modelEnabled).toBe(false)
  })
})

describe('ingest estimate', () => {
  beforeAll(async () => {
    await requireServer()
  })

  test('ingestEstimate returns sources and total', async () => {
    const client = sdk(generateWorkspaceId('ingest-estimate'), true)
    await client.ingest(records(12), { derive: 'later' })

    const estimate = await client.ingestEstimate({ days: [7] })

    expect(estimate.sources).toHaveLength(1)
    const [source] = estimate.sources
    expect([source.source, source.sourceInstance]).toEqual([
      'discord',
      'guild1',
    ])
    expect(source.firstImport.records).toBe(12)
    expect(source.firstImport.tokens).toBeGreaterThan(0)
    expect(estimate.total.firstImport.tokens).toBe(source.firstImport.tokens)
    expect(source.pace.map((p) => p.days)).toEqual([7])
    expect(source.pace[0].windowEnd).toBeInstanceOf(Date)
    expect(estimate.total.pace[0].tokensPerMonth).toBe(
      source.pace[0].tokensPerMonth
    )
    expect(estimate.asOf).toBeInstanceOf(Date)
    expect(estimate.dryRun).toBe(true)
    // Nothing linked by the organizer yet.
    expect(source.organizerLinked).toBe(0)
  })

  test('ingestDerive passes filters', async () => {
    const client = sdk(generateWorkspaceId('ingest-estimate'), true)
    await client.ingest(records(5), { derive: 'later' })
    const estimate = await client.ingestEstimate({ source: 'discord' })

    const released = await client.ingestDerive({
      source: 'discord',
      sourceInstance: 'guild1',
      createdBefore: estimate.asOf,
    })

    expect(released).toEqual({ pending: 5, remaining: 0 })
    expect(await client.ingestDerive({ source: 'github' })).toEqual({
      pending: 0,
      remaining: 0,
    })
    // Deriving Discord ended its dry run alone: a derive of everything would
    // still end the rest.
    const after = await client.ingestEstimate()
    expect(after.sources.map((s) => [s.source, s.dryRun])).toEqual([
      ['discord', false],
    ])
    expect(after.dryRun).toBe(true)
    expect((await client.ingestEstimate({ source: 'discord' })).dryRun).toBe(
      false
    )
    const status = await client.ingestStatus()
    expect(status.dryRuns).toEqual([
      { source: 'discord', sourceInstance: 'guild1', dryRun: false },
    ])
  })
})
