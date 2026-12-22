"""FastAPI helpers for the zero-configuration licensing integration.

Usage inside an existing app::

    from app.licensing.fastapi import router as licensing_router, require_licensing

    app.include_router(licensing_router)

    @app.get("/api/paid-feature", dependencies=[Depends(require_licensing)])
    async def paid_feature(): ...
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi import status as http_status
from pydantic import BaseModel

from . import activate, config
from . import status as license_status

router = APIRouter(prefix="/api/licensing", tags=["licensing"])


class ActivateRequest(BaseModel):
    license_key: str
    device_name: str | None = None


@router.get("/status")
def licensing_status() -> dict[str, Any]:
    """Current licence state for the calling device/subject."""
    return license_status()


@router.post("/activate")
def licensing_activate(body: ActivateRequest) -> dict[str, Any]:
    """Activate a serial key and return the refreshed state."""
    if not activate(body.license_key, body.device_name):
        raise HTTPException(
            status_code=http_status.HTTP_400_BAD_REQUEST,
            detail="Activation failed. Check the license key and try again.",
        )
    return license_status()


@router.post("/refresh")
def licensing_refresh() -> dict[str, Any]:
    """Force a call-home refresh and return the new state."""
    return license_status(refresh=True)


@router.get("/config")
def licensing_config() -> dict[str, Any]:
    """Public (non-secret) integration configuration baked into the build."""
    return config()


def require_licensing() -> dict[str, Any]:
    """FastAPI dependency that rejects requests unless a licence is active."""
    current = license_status()
    if not current.get("licensed"):
        reason = current.get("reason") or "License required"
        raise HTTPException(
            status_code=http_status.HTTP_403_FORBIDDEN,
            detail={"error": "LICENSE_REQUIRED", "message": reason},
        )
    return current
