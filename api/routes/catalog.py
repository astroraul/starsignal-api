"""
catalog.py — TOI catalog endpoints (no TESS download required)
Uses the existing src/catalog.py pipeline code.
"""
from __future__ import annotations
import sys
import math
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException, Query
from api.auth import require_auth

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
from catalog import (
    fetch_toi_catalog,
    get_target,
    compute_a_over_rs,
    compute_equilibrium_temperature,
    compute_insolation,
)

router = APIRouter(prefix="/v1", tags=["catalog"])

# Cache catalog in memory (refreshed per process restart)
_CATALOG_CACHE = None


def _get_catalog(min_depth: float = 500.0):
    global _CATALOG_CACHE
    if _CATALOG_CACHE is None:
        df = fetch_toi_catalog(min_depth_ppm=min_depth)
        _CATALOG_CACHE = df.to_dict(orient="records")
    return _CATALOG_CACHE


def _safe_float(val):
    try:
        v = float(val)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def _format_target(row: dict):
    period = _safe_float(row.get("pl_orbper"))
    star_r = _safe_float(row.get("st_rad")) or 1.0
    star_t = _safe_float(row.get("st_teff")) or 5778.0
    a_over_rs = compute_a_over_rs(period, star_r) if period else None
    teq = compute_equilibrium_temperature(star_t, a_over_rs) if a_over_rs else None
    insol = compute_insolation(star_t, star_r, a_over_rs) if a_over_rs else None

    return {
        "toi_id": str(row.get("toi", "")),
        "tic_id": int(row["tid"]) if row.get("tid") else None,
        "period_days": period,
        "duration_hours": (_safe_float(row.get("duration_days")) or 0) * 24 or None,
        "depth_ppm": _safe_float(row.get("pl_trandep")),
        "star_radius_solar": _safe_float(row.get("st_rad")),  # type: ignore
        "star_teff_k": _safe_float(row.get("st_teff")),
        "star_logg": _safe_float(row.get("st_logg")),
        "tfop_disposition": str(row.get("tfopwg_disp", "N/A")),
        "a_over_rs": round(a_over_rs, 2) if a_over_rs else None,
        "equilibrium_temp_k": round(teq, 0) if teq else None,
        "insolation_earth": round(insol, 2) if insol else None,
    }


@router.get("/targets", summary="List top TOI candidates from NASA catalog")
def list_targets(
    limit: int = Query(20, ge=1, le=100),
    min_depth_ppm: float = Query(500.0, ge=0),
    user: dict = Depends(require_auth),
):
    catalog = _get_catalog(min_depth=min_depth_ppm)
    results = [_format_target(r) for r in catalog[:limit]]
    return {
        "count": len(results),
        "targets": results,
        "source": "NASA Exoplanet Archive TOI catalog",
    }


@router.get("/targets/{toi_id}", summary="Get detailed info for a single TOI")
def get_target_detail(
    toi_id: str,
    user: dict = Depends(require_auth),
):
    try:
        catalog_df = fetch_toi_catalog(min_depth_ppm=0)
        row_series = get_target(catalog_df, toi_id)
        row = row_series.to_dict()
    except (KeyError, ValueError, Exception) as e:
        raise HTTPException(404, f"TOI-{toi_id} not found in catalog: {e}")

    return _format_target(row)


@router.get("/targets/{toi_id}/transit-windows", summary="Predict upcoming transit times")
def transit_windows(
    toi_id: str,
    days_ahead: int = Query(30, ge=1, le=365),
    user: dict = Depends(require_auth),
):
    """
    Returns predicted transit mid-times for the next N days using the
    catalog period and TESS epoch — no light curve download needed.
    """
    try:
        from astropy.time import Time
        catalog_df = fetch_toi_catalog(min_depth_ppm=0)
        row_series = get_target(catalog_df, toi_id)
        row = row_series.to_dict()
    except Exception as e:
        raise HTTPException(404, f"TOI-{toi_id} not found: {e}")

    period = _safe_float(row.get("pl_orbper"))
    epoch = _safe_float(row.get("pl_tranmid"))   # BJD_TDB

    if not period:
        raise HTTPException(422, "No orbital period available for this TOI.")

    # Use epoch if available, otherwise rough estimate
    if not epoch:
        epoch = 2457000.0  # TESS launch reference

    now_jd = Time.now().jd
    n_start = math.ceil((now_jd - epoch) / period)

    windows = []
    for n in range(n_start, n_start + int(days_ahead / period) + 3):
        t_jd = epoch + n * period
        if t_jd < now_jd:
            continue
        t_utc = Time(t_jd, format="jd", scale="tdb").to_datetime()
        windows.append({
            "transit_number": n,
            "mid_time_utc": t_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "mid_time_bjd_tdb": round(t_jd, 6),
        })
        if len(windows) >= 20:
            break

    duration_h = (_safe_float(row.get("duration_days")) or 0) * 24

    return {
        "toi_id": toi_id,
        "period_days": period,
        "duration_hours": round(duration_h, 2) if duration_h else None,
        "windows_computed": len(windows),
        "days_ahead": days_ahead,
        "transit_windows": windows,
    }
