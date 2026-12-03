"""The experimental features this server knows about, and which are on."""

from fastapi import APIRouter, Depends

from src import schemas
from src.config import settings
from src.security import require_auth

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
