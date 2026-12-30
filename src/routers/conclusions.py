import logging

from fastapi import APIRouter, Body, Depends, Path, Query
from fastapi.responses import JSONResponse
from fastapi_pagination.bases import AbstractParams
from sqlalchemy.ext.asyncio import AsyncSession

from src import crud, schemas
from src.dependencies import DeletionDryRun, db, read_db
from src.exceptions import ResourceNotFoundException, ValidationException
from src.security import require_auth
from src.telemetry.events import EmbeddingCallPurpose
from src.utils.pagination import (
    CursorPage,
    Page,
    paginate_offset_or_cursor,
    pagination_params,
)
from src.utils.types import embedding_call_purpose

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/workspaces/{workspace_id}/conclusions",
    tags=["conclusions"],
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
)


@router.post(
    "",
    response_model=list[schemas.Conclusion],
    status_code=201,
)
async def create_conclusions(
    workspace_id: str = Path(...),
    body: schemas.ConclusionBatchCreate = Body(
        ...,
        description="Batch of Conclusions to create",
    ),
    db: AsyncSession = db,
) -> list[schemas.Conclusion]:
    """
    Create one or more Conclusions.

    Conclusions are logical certainties derived from interactions between Peers. They form the basis of a Peer's Representation.
    """
    documents = await crud.create_observations(
        db,
        observations=body.conclusions,
        workspace_name=workspace_id,
    )

    logger.debug(
        "Created %d conclusions in workspace %s",
        len(documents),
        workspace_id,
    )
    return [schemas.Conclusion.model_validate(doc) for doc in documents]


@router.post(
    "/list",
    response_model=Page[schemas.Conclusion] | CursorPage[schemas.Conclusion],
)
async def list_conclusions(
    workspace_id: str = Path(...),
    options: schemas.ConclusionGet | None = Body(
        None,
        description="Filtering options for the Conclusions list",
    ),
    reverse: bool | None = Query(
        False,
        description="Whether to reverse the order of results",
    ),
    params: AbstractParams = Depends(pagination_params),
    db: AsyncSession = read_db,
):
    """
    List Conclusions using optional filters, ordered by recency unless `reverse` is true. Results are paginated.

    Conclusions whose observer is a scope are left out, as scope peers are
    from the peer list, including when `filters` names a scope as the observer.

    Pass `cursor` (empty for the first page) to use cursor pagination, which
    skips the total count and stays fast at any depth.
    """
    filters = None
    if options and hasattr(options, "filters"):
        filters = options.filters
        if filters == {}:
            filters = None

    stmt = crud.get_documents_with_filters(
        workspace_name=workspace_id,
        filters=filters,
        reverse=reverse or False,
    )

    return await paginate_offset_or_cursor(db, stmt, params)


@router.post(
    "/query",
    response_model=list[schemas.Conclusion],
)
async def query_conclusions(
    workspace_id: str = Path(...),
    body: schemas.ConclusionQuery = Body(
        ...,
        description="Semantic search parameters for Conclusions",
    ),
    db: AsyncSession = read_db,
) -> list[schemas.Conclusion]:
    """
    Query Conclusions using semantic search. Use `top_k` to control the number of results returned.
    """
    observer = None
    observed = None
    if body.filters:
        observer = body.filters.get("observer") or body.filters.get("observer_id")
        observed = body.filters.get("observed") or body.filters.get("observed_id")

    if not observer or not observed:
        raise ValidationException(
            "observer and observed must be specified for semantic search. "
            + "Pass them inside the 'filters' object, e.g. "
            + '{"query": "...", "filters": {"observer": "alice", "observed": "bob"}}. '
            + "Both 'observer'/'observer_id' and 'observed'/'observed_id' are accepted."
        )

    with embedding_call_purpose(
        EmbeddingCallPurpose.GENERIC_DOCUMENT_SEARCH.value,
        workspace_name=workspace_id,
        parent_category="api",
    ):
        documents = await crud.query_documents(
            db,
            workspace_name=workspace_id,
            query=body.query,
            observer=observer,
            observed=observed,
            filters=body.filters,
            max_distance=body.distance,
            top_k=body.top_k,
        )
    return [schemas.Conclusion.model_validate(doc) for doc in documents]


@router.get(
    "/{conclusion_id}",
    response_model=schemas.Conclusion,
)
async def get_conclusion(
    workspace_id: str = Path(...),
    conclusion_id: str = Path(...),
    db: AsyncSession = read_db,
) -> schemas.Conclusion:
    """Get a single Conclusion by ID."""
    documents = await crud.get_documents_by_ids(
        db,
        workspace_name=workspace_id,
        document_ids=[conclusion_id],
    )
    if not documents:
        raise ResourceNotFoundException("Conclusion not found")
    return schemas.Conclusion.model_validate(documents[0])


@router.delete(
    "/{conclusion_id}",
    status_code=204,
    response_model=None,
    responses={200: {"model": schemas.DeletionPreview, "description": "Dry run"}},
)
async def delete_conclusion(
    workspace_id: str = Path(...),
    conclusion_id: str = Path(...),
    dry_run: DeletionDryRun = False,
    db: AsyncSession = db,
) -> JSONResponse | None:
    """
    Delete a Conclusion by ID, and every Conclusion derived from it.

    Also deletes any copy Representation History kept of them, so they read as
    `unavailable` in every dream that references them. A conclusion a dream has
    already removed can be deleted this way too. This action cannot be undone.

    Peer cards that may state the deleted Conclusions are cleared, except for the
    entries set through the API, and rebuilt in the background from what remains.

    With `dry_run=true`, nothing is deleted and the response counts what would be.
    """
    if dry_run:
        preview = await crud.preview_conclusion_deletion(
            db, workspace_id, conclusion_id
        )
        return JSONResponse(preview.model_dump(mode="json", exclude_none=True))

    try:
        await crud.delete_document_by_id(
            db,
            workspace_name=workspace_id,
            document_id=conclusion_id,
        )

        logger.debug("Conclusion %s deleted successfully", conclusion_id)
    except ResourceNotFoundException:
        raise
    except ValueError as e:
        logger.warning(f"Failed to delete conclusion {conclusion_id}: {str(e)}")
        raise ResourceNotFoundException("Conclusion not found") from e
