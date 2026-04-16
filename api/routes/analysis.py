"""
analysis.py — Submit BLS analysis jobs, poll for results.
Runs the full pipeline (download TESS + BLS) in a background thread.
"""
import sys
import json
import math
import threading
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from pydantic import BaseModel
from api.auth import require_auth, require_analysis
from api.database import create_job, update_job, get_job

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

router = APIRouter(prefix="/v1", tags=["analysis"])


class AnalyzeRequest(BaseModel):
    blind: bool = False       # blind BLS (no period prior)
    fit: bool = False         # batman transit model fit
    mcmc: bool = False        # MCMC uncertainties (researcher+ only)
    multi: int = 1            # multi-planet search


def _run_pipeline(job_id: str, toi_id: str, options: dict):
    """Executed in a background thread. Calls the real pipeline."""
    try:
        from catalog import fetch_toi_catalog, get_target, compute_a_over_rs, compute_equilibrium_temperature, compute_insolation
        from lightcurve import download_lightcurve, clean_lightcurve
        from detection import run_bls, run_blind_bls, estimate_planet_radius

        update_job(job_id, "running")

        catalog = fetch_toi_catalog(min_depth_ppm=0)
        row = get_target(catalog, toi_id)

        def sf(v):
            try:
                f = float(v); return None if math.isnan(f) else f
            except Exception: return None

        period = sf(row.get("pl_orbper"))
        duration = sf(row.get("duration_days")) or 0.1
        star_r = sf(row.get("st_rad")) or 1.0
        star_t = sf(row.get("st_teff")) or 5778.0
        tic_id = int(row["tid"])
        a_over_rs = compute_a_over_rs(period, star_r) if period else None
        teq = compute_equilibrium_temperature(star_t, a_over_rs) if a_over_rs else None
        insol = compute_insolation(star_t, star_r, a_over_rs) if a_over_rs else None

        lc_raw = download_lightcurve(tic_id)
        lc_flat, _ = clean_lightcurve(lc_raw, transit_duration_days=duration)

        if options.get("blind"):
            result = run_blind_bls(lc_flat, compute_fap=True)
        else:
            result = run_bls(lc_flat, true_period_days=period, compute_fap=True)

        result = estimate_planet_radius(result, star_radius_solar=star_r)

        # Batman fit (optional)
        fit_data = None
        if options.get("fit"):
            try:
                from fitting import fit_transit_model
                fit = fit_transit_model(
                    lc_flat, result,
                    star_radius_solar=star_r,
                    star_teff=star_t,
                    run_mcmc=options.get("mcmc", False),
                )
                fit_data = {
                    "rp_over_rs": round(fit.rp_over_rs, 5) if fit.rp_over_rs else None,
                    "a_over_rs": round(fit.a_over_rs, 3) if fit.a_over_rs else None,
                    "impact_param": round(fit.impact_param, 3) if fit.impact_param else None,
                    "t0_days": round(fit.t0_days, 6) if fit.t0_days else None,
                    "duration_hours": round(fit.duration_hours, 3) if fit.duration_hours else None,
                }
            except Exception as e:
                fit_data = {"error": str(e)}

        payload = {
            "toi_id": toi_id,
            "tic_id": tic_id,
            "catalog": {
                "period_days": period,
                "duration_hours": round(duration * 24, 3),
                "star_radius_solar": star_r,
                "star_teff_k": star_t,
                "equilibrium_temp_k": round(teq, 0) if teq else None,
                "insolation_earth": round(insol, 2) if insol else None,
                "tfop_disposition": str(row.get("tfopwg_disp", "N/A")),
            },
            "bls": {
                "detected_period_days": round(result.period_days, 6),
                "detected_duration_hours": round(result.duration_days * 24, 3),
                "depth_ppm": round(result.depth, 1),
                "snr": round(result.snr, 2) if hasattr(result, "snr") else None,
                "fap": result.fap if hasattr(result, "fap") else None,
                "planet_radius_earth": round(result.planet_radius_earth, 3) if hasattr(result, "planet_radius_earth") else None,
                "period_match": abs(result.period_days - period) / period < 0.01 if period else None,
            },
            "fit": fit_data,
        }

        update_job(job_id, "done", result=json.dumps(payload))

    except Exception as e:
        update_job(job_id, "error", error=str(e))


@router.post("/analyze/{toi_id}", summary="Submit a BLS analysis job for a TOI")
def submit_analysis(
    toi_id: str,
    body: AnalyzeRequest,
    background_tasks: BackgroundTasks,
    user: dict = Depends(require_auth),
):
    require_analysis(user)

    if body.mcmc and not user["_limit"]["mcmc"]:
        raise HTTPException(403, "MCMC requires Researcher tier or above.")

    options = body.dict()
    job_id = create_job(user["id"], toi_id, json.dumps(options))

    thread = threading.Thread(
        target=_run_pipeline,
        args=(job_id, toi_id, options),
        daemon=True,
    )
    thread.start()

    return {
        "job_id": job_id,
        "toi_id": toi_id,
        "status": "queued",
        "message": "Job submitted. Poll /v1/jobs/{job_id} for status.",
        "poll_url": f"/v1/jobs/{job_id}",
        "estimated_seconds": 60,
    }


@router.get("/jobs/{job_id}", summary="Check job status and retrieve results")
def get_job_status(
    job_id: str,
    user: dict = Depends(require_auth),
):
    job = get_job(job_id, user["id"])
    if not job:
        raise HTTPException(404, "Job not found or does not belong to your account.")

    response = {
        "job_id": job_id,
        "toi_id": job["toi_id"],
        "status": job["status"],
        "created_at": job["created_at"],
        "finished_at": job["finished_at"],
    }

    if job["status"] == "done" and job["result"]:
        response["results"] = json.loads(job["result"])
    elif job["status"] == "error":
        response["error"] = job["error"]

    return response
