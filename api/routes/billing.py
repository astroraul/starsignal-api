"""
billing.py — Stripe checkout, portal, and webhook handling
"""
import json
from fastapi import APIRouter, Depends, HTTPException, Request, Header
from pydantic import BaseModel
from api.auth import require_auth
from api.config import settings
from api.database import get_user_by_stripe_customer, update_user_tier

router = APIRouter(tags=["billing"])

TIER_PRICES = {
    settings.STRIPE_PRICE_EXPLORER: "explorer",
    settings.STRIPE_PRICE_RESEARCHER: "researcher",
    settings.STRIPE_PRICE_OBSERVATORY: "observatory",
}


class CheckoutRequest(BaseModel):
    price_id: str   # One of the Stripe price IDs


@router.post("/billing/checkout", summary="Create a Stripe Checkout session")
def create_checkout(body: CheckoutRequest, user: dict = Depends(require_auth)):
    try:
        import stripe
        stripe.api_key = settings.STRIPE_SECRET_KEY
    except ImportError:
        raise HTTPException(500, "stripe package not installed")

    if body.price_id not in TIER_PRICES:
        raise HTTPException(400, "Invalid price_id")

    # Create or reuse Stripe customer
    customer_id = user.get("stripe_customer_id")
    if not customer_id:
        customer = stripe.Customer.create(email=user["email"])
        customer_id = customer.id

    session = stripe.checkout.Session.create(
        customer=customer_id,
        payment_method_types=["card"],
        mode="subscription",
        line_items=[{"price": body.price_id, "quantity": 1}],
        success_url=f"{settings.APP_URL}/dashboard?upgrade=success",
        cancel_url=f"{settings.APP_URL}/dashboard?upgrade=cancelled",
        metadata={"user_id": user["id"]},
    )

    return {"checkout_url": session.url}


@router.post("/billing/portal", summary="Open Stripe customer portal to manage subscription")
def customer_portal(user: dict = Depends(require_auth)):
    try:
        import stripe
        stripe.api_key = settings.STRIPE_SECRET_KEY
    except ImportError:
        raise HTTPException(500, "stripe package not installed")

    customer_id = user.get("stripe_customer_id")
    if not customer_id:
        raise HTTPException(400, "No active subscription found.")

    session = stripe.billing_portal.Session.create(
        customer=customer_id,
        return_url=f"{settings.APP_URL}/dashboard",
    )
    return {"portal_url": session.url}


@router.post("/webhook/stripe", summary="Stripe webhook receiver", include_in_schema=False)
async def stripe_webhook(request: Request, stripe_signature: str = Header(None)):
    try:
        import stripe
        stripe.api_key = settings.STRIPE_SECRET_KEY
    except ImportError:
        raise HTTPException(500, "stripe not installed")

    payload = await request.body()

    try:
        event = stripe.Webhook.construct_event(
            payload, stripe_signature, settings.STRIPE_WEBHOOK_SECRET
        )
    except stripe.error.SignatureVerificationError:
        raise HTTPException(400, "Invalid Stripe signature")

    evt_type = event["type"]
    data = event["data"]["object"]

    if evt_type == "customer.subscription.created":
        _handle_subscription_change(data, active=True)

    elif evt_type == "customer.subscription.updated":
        _handle_subscription_change(data, active=True)

    elif evt_type in ("customer.subscription.deleted", "customer.subscription.paused"):
        customer_id = data.get("customer")
        user = get_user_by_stripe_customer(customer_id)
        if user:
            update_user_tier(user["id"], "free", sub_id=data["id"])

    return {"status": "ok"}


def _handle_subscription_change(sub: dict, active: bool):
    customer_id = sub.get("customer")
    sub_id = sub.get("id")
    price_id = sub["items"]["data"][0]["price"]["id"] if sub.get("items") else None
    tier = TIER_PRICES.get(price_id, "free") if active else "free"

    user = get_user_by_stripe_customer(customer_id)
    if user:
        update_user_tier(user["id"], tier, customer_id=customer_id, sub_id=sub_id)
