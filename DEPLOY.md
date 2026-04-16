# StarSignal API — Deploy in 30 Minutes

## Revenue Model
| Tier        | Price    | Daily Limit | Monthly Revenue (per user) |
|-------------|----------|-------------|----------------------------|
| Free        | $0       | 10 req      | $0                         |
| Explorer    | $9/mo    | 100 req     | $9                         |
| Researcher  | $49/mo   | 500 req     | $49                        |
| Observatory | $199/mo  | Unlimited   | $199                       |

**10 Explorer users = $90/mo. 10 Researcher users = $490/mo. Fully automated.**

---

## Step 1 — Set Up Stripe (10 min)

1. Create account at [stripe.com](https://stripe.com)
2. Go to **Products → Add Product**
3. Create 3 products:
   - "StarSignal Explorer" — $9/month recurring
   - "StarSignal Researcher" — $49/month recurring
   - "StarSignal Observatory" — $199/month recurring
4. Copy the **Price ID** of each (starts with `price_...`)
5. Go to **API Keys**, copy your Secret Key (`sk_live_...`)
6. Go to **Webhooks → Add Endpoint**
   - URL: `https://your-domain.com/webhook/stripe`
   - Events: `customer.subscription.created`, `.updated`, `.deleted`, `.paused`
   - Copy the **Webhook Secret** (`whsec_...`)

---

## Step 2 — Configure Environment

```bash
cp .env.example .env
# Edit .env and fill in:
# APP_URL, SECRET_KEY, STRIPE_SECRET_KEY, STRIPE_WEBHOOK_SECRET
# STRIPE_PRICE_EXPLORER, STRIPE_PRICE_RESEARCHER, STRIPE_PRICE_OBSERVATORY
```

Also add Stripe price IDs to `web/assets/app.js` at the top:
```js
const PRICE_IDS = {
  explorer:    'price_xxxxx',
  researcher:  'price_xxxxx',
  observatory: 'price_xxxxx',
};
```

---

## Step 3A — Deploy on Railway (Recommended, Free Tier Available)

```bash
# Install Railway CLI
npm install -g @railway/cli

# Login and deploy
railway login
railway init
railway up

# Set env vars
railway variables set APP_URL=https://your-app.railway.app
railway variables set STRIPE_SECRET_KEY=sk_live_...
railway variables set STRIPE_WEBHOOK_SECRET=whsec_...
railway variables set STRIPE_PRICE_EXPLORER=price_...
railway variables set STRIPE_PRICE_RESEARCHER=price_...
railway variables set STRIPE_PRICE_OBSERVATORY=price_...
```

Then add a custom domain in the Railway dashboard.

---

## Step 3B — Deploy with Docker (Any VPS)

```bash
# On your server (DigitalOcean $6/mo droplet works fine)
git clone your-repo
cd exoplanet_detector
cp .env.example .env
# Edit .env

docker compose up -d

# Add nginx reverse proxy + SSL (Let's Encrypt)
# See: https://nginx.org/en/docs/
```

---

## Step 3C — Run Locally (Test First)

```bash
pip install -r api_requirements.txt
cp .env.example .env  # edit .env

uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

Open: http://localhost:8000
API docs: http://localhost:8000/docs

---

## Step 4 — Drive Traffic (Autonomous after setup)

1. **Post on r/astronomy, r/astrophysics, r/space** — link to your API docs
2. **GitHub README** — make the pipeline repo public, link to the API
3. **Submit to API marketplaces**: RapidAPI, APIs.guru
4. **Tweet your papers** (you have 2 published papers!) — scientists will find the API
5. **Product Hunt launch** — "TESS Exoplanet Transit Detection as a Service"

Your published research (TOI-4470, KM-dwarf paper) is your **moat**. No competitor has peer-reviewed, published science behind their API.

---

## What's Fully Automated

- User registration → API key issued automatically
- Payment via Stripe → tier upgraded automatically via webhook
- Rate limiting enforced automatically per API key
- BLS analysis jobs run in background threads
- Usage resets automatically at midnight daily

## You Only Need to

- Keep the server running (~$6-20/mo on any VPS)
- Monitor Stripe dashboard for revenue
- Optionally: respond to support emails
