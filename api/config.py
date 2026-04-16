"""
config.py — environment-driven settings for StarSignal API
"""
import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # App
    APP_NAME: str = "StarSignal API"
    APP_URL: str = os.getenv("APP_URL", "http://localhost:8000")
    SECRET_KEY: str = os.getenv("SECRET_KEY", "change-me-in-production")

    # Database
    DATABASE_PATH: str = os.getenv("DATABASE_PATH", "./starsignal.db")

    # Stripe
    STRIPE_SECRET_KEY: str = os.getenv("STRIPE_SECRET_KEY", "")
    STRIPE_WEBHOOK_SECRET: str = os.getenv("STRIPE_WEBHOOK_SECRET", "")
    STRIPE_PRICE_EXPLORER: str = os.getenv("STRIPE_PRICE_EXPLORER", "")     # $9/mo
    STRIPE_PRICE_RESEARCHER: str = os.getenv("STRIPE_PRICE_RESEARCHER", "") # $49/mo
    STRIPE_PRICE_OBSERVATORY: str = os.getenv("STRIPE_PRICE_OBSERVATORY", "") # $199/mo

    # Tier limits  (requests per day)
    LIMITS: dict = {
        "free":        {"req_per_day": 10,   "analysis": False, "mcmc": False},
        "explorer":    {"req_per_day": 100,  "analysis": True,  "mcmc": False},
        "researcher":  {"req_per_day": 500,  "analysis": True,  "mcmc": True},
        "observatory": {"req_per_day": 99999,"analysis": True,  "mcmc": True},
    }


settings = Settings()
