// Main entry point for the Honcho TypeScript SDK
// Exports all main classes and types

// Domain classes
export { Honcho } from './client'
export {
  Conclusion,
  type ConclusionCreateParams,
  /**
   * @deprecated Renamed to `ConclusionsView`. "Scope" now means a named set of
   * sessions (see `Scope`), which this class is not — it is a view over one
   * observer/observed pair. Kept as an alias for one more minor version.
   */
  ConclusionsView as ConclusionScope,
  ConclusionsView,
  WorkspaceConclusions,
} from './conclusions'
// HTTP infrastructure
export {
  AuthenticationError,
  BadRequestError,
  ConflictError,
  ConnectionError,
  HonchoError,
  NotFoundError,
  PermissionDeniedError,
  RateLimitError,
  ServerError,
  TimeoutError,
  UnprocessableEntityError,
} from './http/errors'
// Streaming types
export {
  type DialecticStreamChunk,
  DialecticStreamResponse,
} from './http/streaming'
export { Message, type MessageInput } from './message'
export { Page } from './pagination'
export { Peer, PeerContext } from './peer'
export {
  Scope,
  type ScopeBackfillState,
  type ScopeStatus,
} from './scope'
export { Session } from './session'
export {
  SessionContext,
  SessionSummaries,
  Summary,
  type SummaryData,
} from './session_context'

// API types (snake_case, for advanced usage)
export type {
  ChatResponse,
  ConclusionLevel,
  ConclusionQueryParams,
  ConclusionResponse,
  CursorPageResponse,
  DeletionPreview,
  DeletionPreviewResponse,
  DreamConclusionRef,
  DreamCreatedConclusion,
  DreamPeerCardChange,
  DreamRemovedConclusion,
  DreamRun,
  DreamRunDetail,
  Evidence,
  EvidenceMessageRef,
  EvidenceObservation,
  EvidenceToolCall,
  ExperimentalFeature,
  IngestAccount,
  IngestDecision,
  IngestDecisionAction,
  IngestDeriveResult,
  IngestEstimate,
  IngestEstimatePace,
  IngestEstimateSource,
  IngestEstimateTotals,
  IngestHoldResult,
  IngestLinkResult,
  IngestPeer,
  IngestRecordResult,
  IngestResult,
  IngestSession,
  IngestSourceDryRun,
  IngestStatus,
  IngestSuggestion,
  IngestSuggestionAccepted,
  IngestSuggestionAccount,
  IngestSuggestionCounts,
  IngestSuggestionKind,
  IngestSuggestionSession,
  IngestSuggestionStatus,
  IngestSuggestionUndone,
  IngestSyncSource,
  IngestSyncState,
  IngestUnlinkResult,
  MessageResponse,
  OutlinePeer,
  OutlineScope,
  OutlineSession,
  PageResponse,
  PeerContextResponse,
  PeerResponse,
  QueueStatus,
  QueueStatusResponse,
  RepresentationOptions,
  ScopeBackfillJob,
  ScopeResponse,
  ScopeStatusResponse,
  SessionContextResponse,
  SessionQueueStatus,
  SessionResponse,
  SessionSummariesResponse,
  SummaryResponse,
  TotalKind,
  WorkspaceChatResponse,
  WorkspaceOutline,
  WorkspaceOutlineResponse,
  WorkspaceResponse,
  WriteReceipt,
  WriteReceiptEntry,
  WriteReceiptEntryResponse,
  WriteReceiptResponse,
} from './types/api'

// Export validation types for advanced usage
export type {
  ChatQuery,
  ContextParams,
  FileUpload,
  Filters,
  GetRepresentationParams,
  HonchoConfig,
  IngestContainer,
  IngestParticipant,
  IngestRecord,
  IngestRecordDelete,
  MessageAddition,
  PeerAddition,
  PeerConfig,
  PeerGetRepresentationParams,
  PeerMetadata,
  PeerRemoval,
  QueueStatusOptions,
  SessionConfig,
  SessionMetadata,
  SessionPeerConfig,
  WorkspaceConfig,
  WorkspaceMetadata,
} from './validation'
