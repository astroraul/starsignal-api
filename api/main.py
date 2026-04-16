"""
StarSignal API — main FastAPI application
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pathlib import Path

from api.database import init_db
from api.routes import account, catalog, analysis, billing
from api.config import settings

app = FastAPI(
    title="StarSignal API",
    description=(
        "Programmatic access to TESS exoplanet transit detection — "
        "powered by the open-source pipeline from TOI-4470 & KM-dwarf research."
    ),
    version="1.0.0",
    contact={"name": "StarSignal", "url": settings.APP_URL},
    license_info={"name": "MIT"},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Init DB on startup
@app.on_event("startup")
def startup():
    init_db()


# ── Routes ───────────────────────────────────────────────────────────────────
app.include_router(account.router)
app.include_router(catalog.router)
app.include_router(analysis.router)
app.include_router(billing.router)


# ── Static web frontend ───────────────────────────────────────────────────────
WEB_DIR = Path(__file__).parent.parent / "web"

if WEB_DIR.exists():
    app.mount("/assets", StaticFiles(directory=WEB_DIR / "assets"), name="assets")

    @app.get("/", include_in_schema=False)
    def root():
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/dashboard", include_in_schema=False)
    def dashboard():
        return FileResponse(WEB_DIR / "dashboard.html")


# ── Health ───────────────────────────────────────────────────────────────────
@app.get("/health", tags=["meta"])
def health():
    return {"status": "ok", "service": "StarSignal API", "version": "1.0.0"}
