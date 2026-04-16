"""
auth.py — FastAPI dependency for API-key authentication + rate limiting
"""
from fastapi import Header, HTTPException, status
from api.database import get_user_by_key, get_usage_today, increment_usage
from api.config import settings


def require_auth(x_api_key: str = Header(..., alias="X-API-Key")) -> dict:
    """
    Dependency that:
    1. Validates the API key
    2. Enforces per-day rate limits
    3. Increments usage counter
    Returns the user dict on success.
    """
    user = get_user_by_key(x_api_key)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key. Register at starsignal.app to get one.",
        )

    tier = user["tier"]
    limit = settings.LIMITS.get(tier, settings.LIMITS["free"])
    used = get_usage_today(user["id"])

    if used >= limit["req_per_day"]:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Daily limit of {limit['req_per_day']} requests reached for '{tier}' tier. "
                   f"Upgrade at starsignal.app/dashboard",
        )

    increment_usage(user["id"])
    user["_limit"] = limit
    return user


def require_analysis(user: dict) -> dict:
    """Raise 403 if user's tier doesn't include analysis."""
    if not user["_limit"]["analysis"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="BLS analysis requires Explorer tier or above. Upgrade at starsignal.app/dashboard",
        )
    return user
