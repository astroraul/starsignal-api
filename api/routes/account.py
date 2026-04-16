"""
account.py — register, API key info, usage stats
"""
import re
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, EmailStr
from api.database import create_user, get_user_by_email, get_usage_today
from api.auth import require_auth
from api.config import settings
from fastapi import Depends

router = APIRouter(prefix="/account", tags=["account"])


class RegisterRequest(BaseModel):
    email: str


@router.post("/register", summary="Register and receive your API key")
def register(body: RegisterRequest):
    email = body.email.strip().lower()
    if not re.match(r"[^@]+@[^@]+\.[^@]+", email):
        raise HTTPException(400, "Invalid email address")

    if get_user_by_email(email):
        raise HTTPException(409, "Email already registered. Check your inbox for your API key.")

    user = create_user(email)
    return {
        "message": "Welcome to StarSignal! Save your API key — it is shown only once.",
        "api_key": user["api_key"],
        "tier": user["tier"],
        "docs": f"{settings.APP_URL}/docs",
        "dashboard": f"{settings.APP_URL}/dashboard",
    }


@router.get("/me", summary="API key info and usage")
def me(user: dict = Depends(require_auth)):
    used = get_usage_today(user["id"])
    limit = settings.LIMITS[user["tier"]]
    return {
        "email": user["email"],
        "tier": user["tier"],
        "usage_today": used,
        "limit_per_day": limit["req_per_day"],
        "features": {
            "bls_analysis": limit["analysis"],
            "mcmc_fitting": limit["mcmc"],
        },
        "upgrade": f"{settings.APP_URL}/dashboard#pricing",
    }
