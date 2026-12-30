"""The experimental features this server knows about, and which are on."""

from fastapi import APIRouter, Depends

from src import schemas
from src.config import settings
from src.security import require_auth

# The MCP HTTP host (`mcp/src/http.ts`, `tokenRejected`) calls this route to
# check a bearer token before it opens a session, so it must keep answering any
# valid key with no database read. A named-scope key gets 401 "JWT not
# permissioned for this resource" here, which the host accepts as a valid token;
# keep that detail, or let the route serve those keys. Scoping or removing it
# lets forged tokens fill the MCP session table again.
router = APIRouter(
    prefix="/experimental",
    tags=["experimental"],
    dependencies=[Depends(require_auth())],
)


@router.get("", response_model=list[schemas.ExperimentalFeature])
async def list_experimental_features() -> list[schemas.ExperimentalFeature]:
    """List every experimental feature and whether this server has it on.

    A feature that is off answers its routes with 405. Its switch is
    `EXPERIMENTAL_<NAME>_ENABLED`, or `<NAME>_ENABLED` under `[experimental]`
    in `config.toml`.
    """
    return [
        schemas.ExperimentalFeature(
            name=f.name, description=f.description, enabled=f.enabled
        )
        for f in settings.EXPERIMENTAL.features()
    ]
