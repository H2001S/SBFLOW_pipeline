import logging
import time
from uuid import UUID

import httpx
import jwt
from fastapi import Header, HTTPException

from models.auth import CurrentUser
from utils.config import get_settings
from utils.supabase import get_supabase_client

logger = logging.getLogger(__name__)

# ── JWKS cache ──────────────────────────────────────────────
_jwks_cache: dict | None = None
_jwks_cache_ts: float = 0.0
_JWKS_TTL_SECONDS = 600  # 10 minutes


async def _get_jwks() -> dict:
    """Fetch JWKS from Supabase, cached for 10 minutes."""
    global _jwks_cache, _jwks_cache_ts

    now = time.monotonic()
    if _jwks_cache is not None and (now - _jwks_cache_ts) < _JWKS_TTL_SECONDS:
        return _jwks_cache

    settings = get_settings()
    url = f"{settings.supabase_url}/auth/v1/.well-known/jwks.json"

    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        _jwks_cache = resp.json()
        _jwks_cache_ts = now
        return _jwks_cache


async def verify_token(token: str) -> dict:
    """Decode and verify a Supabase JWT (ES256) using JWKS.

    Returns the decoded payload on success, raises HTTPException(401) on failure.
    """
    try:
        jwks_data = await _get_jwks()
        jwk_client = jwt.PyJWKSet.from_dict(jwks_data)

        # Decode header to find the correct key
        unverified_header = jwt.get_unverified_header(token)
        kid = unverified_header.get("kid")
        signing_key = None
        for key in jwk_client.keys:
            if key.key_id == kid:
                signing_key = key.key
                break
        if signing_key is None:
            raise HTTPException(status_code=401, detail="JWT key not found in JWKS")

        settings = get_settings()
        payload = jwt.decode(
            token,
            key=signing_key,
            algorithms=["ES256"],
            audience=settings.supabase_jwt_audience,
        )
        return payload

    except HTTPException:
        raise
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token has expired")
    except jwt.InvalidTokenError as exc:
        raise HTTPException(status_code=401, detail=f"Invalid token: {exc}")
    except Exception as exc:
        logger.exception("JWT verification failed")
        raise HTTPException(status_code=401, detail="Authentication failed") from exc


async def get_current_user(authorization: str = Header()) -> CurrentUser:
    """FastAPI dependency: extract and verify Bearer token, resolve user profile.

    Usage:
        @router.post("/example")
        async def example(user: CurrentUser = Depends(get_current_user)):
            ...
    """
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Authorization header must be 'Bearer <token>'")

    token = authorization.removeprefix("Bearer ").strip()
    payload = await verify_token(token)

    user_id_str = payload.get("sub")
    if not user_id_str:
        raise HTTPException(status_code=401, detail="Token missing 'sub' claim")

    # Look up the user's profile to get client_id and role
    sb = get_supabase_client()
    try:
        result = (
            sb.table("profiles")
            .select("client_id, role")
            .eq("id", user_id_str)
            .maybe_single()
            .execute()
        )
    except Exception as exc:
        logger.error("Profile lookup failed for user %s: %s", user_id_str, exc)
        raise HTTPException(status_code=403, detail="User profile not found") from exc

    if result is None or not result.data:
        raise HTTPException(status_code=403, detail="User profile not found")

    profile = result.data
    if not profile.get("client_id"):
        raise HTTPException(status_code=403, detail="User has no associated client")

    return CurrentUser(
        user_id=UUID(user_id_str),
        client_id=UUID(profile["client_id"]),
        role=profile.get("role", "user"),
    )


async def verify_copilot_access(copilot_id: str, client_id: UUID) -> None:
    """Verify that copilot_id belongs to the given client_id. Raises 403 if not."""
    sb = get_supabase_client()
    result = (
        sb.table("copilots")
        .select("copilot_id")
        .eq("copilot_id", copilot_id)
        .eq("client_id", str(client_id))
        .maybe_single()
        .execute()
    )

    if not result.data:
        raise HTTPException(
            status_code=403,
            detail="Copilot does not belong to your organization",
        )
