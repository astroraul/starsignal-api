"""
lightcurve.py
-------------
Downloads TESS light curves from MAST via lightkurve, then applies
quality masking, sigma-clipping, and spline / Wotan detrending to
produce a flattened light curve ready for BLS transit detection.

Detrending options
------------------
  'biweight'  – Wotan robust biweight time-windowed filter (default when
                wotan is installed).  Best for stars with complex
                variability; more robust to outliers than a polynomial
                spline.
  'spline'    – lightkurve's built-in SavGol + polynomial flatten.
                Faster; good for quiet stars.

References
----------
Hippke et al. 2019, AJ 158 143  (Wotan detrending package)
"""

from __future__ import annotations

import warnings
import numpy as np
from lightkurve import LightCurve

warnings.filterwarnings("ignore")

try:
    import wotan
    _WOTAN_AVAILABLE = True
except ImportError:
    _WOTAN_AVAILABLE = False


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def download_lightcurve(
    tic_id: int,
    prefer_spoc: bool = True,
    exptime: str | None = None,
) -> LightCurve:
    """
    Download and stitch all available TESS sectors for a given TIC target.

    Parameters
    ----------
    tic_id : int
        TIC (TESS Input Catalog) identifier.
    prefer_spoc : bool
        Try SPOC (NASA Ames pipeline, highest quality) first, then QLP,
        then TESS-SPOC.
    exptime : str, optional
        Exposure time preference: ``'short'`` (120 s), ``'long'`` (600 s),
        or ``None`` (any).

    Returns
    -------
    lightkurve.LightCurve
        Stitched, normalised light curve.
    """
    import lightkurve as lk

    target  = f"TIC {tic_id}"
    authors = (["SPOC", "TESS-SPOC", "QLP"] if prefer_spoc
               else ["QLP", "SPOC", "TESS-SPOC"])

    lc_collection = None
    used_author   = None

    for author in authors:
        print(f"  Searching MAST: {target}  author={author} ...")
        kwargs = dict(mission="TESS", author=author)
        if exptime is not None:
            kwargs["exptime"] = exptime

        try:
            search = lk.search_lightcurve(target, **kwargs)
        except Exception as exc:
            print(f"    Search failed: {exc}")
            continue

        if len(search) == 0:
            continue

        print(f"    Found {len(search)} sector(s).")
        try:
            lc_collection = search.download_all(quality_bitmask="default")
            used_author   = author
            break
        except Exception as exc:
            print(f"    Download failed: {exc}")

    if lc_collection is None:
        raise RuntimeError(
            f"No TESS light curve found for TIC {tic_id}.\n"
            "Try different author options or check the MAST archive."
        )

    print(f"  Pipeline used : {used_author}")

    # ── stitch sectors ───────────────────────────────────────────────────────
    try:
        lc = lc_collection.stitch()
    except Exception:
        lc = lc_collection[0]
        for piece in lc_collection[1:]:
            try:
                lc = lc.append(piece)
            except Exception:
                pass

    # ── select best flux column ──────────────────────────────────────────────
    for col in ("pdcsap_flux", "sap_flux"):
        if col in lc.colnames:
            lc = lc.select_flux(col)
            break

    lc = lc.normalize()

    t_span = float(lc.time.value.max() - lc.time.value.min())
    print(
        f"  Data points   : {len(lc):,}\n"
        f"  Time baseline : {t_span:.1f} days\n"
        f"  Flux column   : {lc.meta.get('FLUX_ORIGIN', 'normalized')}"
    )
    return lc


# ---------------------------------------------------------------------------
# Cleaning & detrending
# ---------------------------------------------------------------------------

def clean_lightcurve(
    lc: LightCurve,
    transit_duration_days: float,
    sigma_upper: float = 5.0,
    sigma_lower: float = 5.0,
    method: str = "auto",
) -> tuple[LightCurve, LightCurve]:
    """
    Remove NaNs, quality-flag outliers, and flatten stellar variability.

    Parameters
    ----------
    lc : LightCurve
        Normalised raw light curve from ``download_lightcurve``.
    transit_duration_days : float
        Expected transit duration in days (sets the detrending window).
    sigma_upper, sigma_lower : float
        Sigma thresholds for outlier rejection.  Upper clips flares and
        momentum-dump spikes; lower clips deep systematics.
    method : {'auto', 'wotan', 'spline'}
        Detrending method.  ``'auto'`` selects Wotan if available,
        otherwise falls back to ``'spline'``.

    Returns
    -------
    lc_flat : LightCurve
        Cleaned, flattened light curve.
    trend : LightCurve
        The subtracted stellar variability trend (for diagnostic plots).
    """
    # ── NaN removal ──────────────────────────────────────────────────────────
    lc_clean = lc.remove_nans()

    # ── quality-flag masking (finite flux only — heavy masks already applied
    #    via quality_bitmask="default" at download time) ──────────────────────
    lc_clean = lc_clean.remove_outliers(
        sigma_upper=sigma_upper,
        sigma_lower=sigma_lower,
    )

    # ── choose window size ───────────────────────────────────────────────────
    cadence     = float(np.nanmedian(np.diff(lc_clean.time.value)))
    window_days = max(transit_duration_days * 5.0, 0.5)   # at least 0.5 days

    if method == "auto":
        method = "wotan" if _WOTAN_AVAILABLE else "spline"

    print(f"  Detrend method: {method}  (window = {window_days*24:.1f} h)")

    # ── detrending ───────────────────────────────────────────────────────────
    if method == "wotan" and _WOTAN_AVAILABLE:
        lc_flat, trend = _wotan_detrend(lc_clean, window_days)
    else:
        lc_flat, trend = _spline_detrend(lc_clean, window_days, cadence)

    flux_arr = lc_flat.flux.value if hasattr(lc_flat.flux, "value") else np.asarray(lc_flat.flux)
    noise = float(np.nanstd(flux_arr))
    print(f"  RMS noise     : {noise * 1e6:.0f} ppm")

    return lc_flat, trend


# ---------------------------------------------------------------------------
# Detrending backends
# ---------------------------------------------------------------------------

def _wotan_detrend(
    lc: LightCurve,
    window_days: float,
) -> tuple[LightCurve, LightCurve]:
    """
    Detrend using Wotan's biweight time-windowed filter.

    The biweight kernel is highly robust to in-transit data points,
    making it less likely to over-fit shallow transits.
    """
    import astropy.units as _u
    from lightkurve import LightCurve as _LC

    time_val = lc.time.value
    flux_val = lc.flux.value

    # wotan.flatten returns (flat_flux, trend_flux) when return_trend=True
    flat_flux, trend_flux = wotan.flatten(
        time_val,
        flux_val,
        method="biweight",
        window_length=window_days,
        return_trend=True,
        robust=True,
    )

    safe_trend = np.where(np.isfinite(trend_flux), trend_flux, 1.0).astype(float)
    safe_flat  = np.where(np.isfinite(flat_flux),  flat_flux,  1.0).astype(float)

    # Rebuild lightkurve LightCurves from scratch (avoids Quantity issues)
    kwargs = dict(time=lc.time)
    if lc.flux_err is not None:
        safe_err = lc.flux_err.value.astype(float)
        trend_lc = _LC(flux=safe_trend * _u.dimensionless_unscaled,
                       flux_err=safe_err * _u.dimensionless_unscaled, **kwargs)
        flat_lc  = _LC(flux=safe_flat  * _u.dimensionless_unscaled,
                       flux_err=safe_err * _u.dimensionless_unscaled, **kwargs)
    else:
        trend_lc = _LC(flux=safe_trend * _u.dimensionless_unscaled, **kwargs)
        flat_lc  = _LC(flux=safe_flat  * _u.dimensionless_unscaled, **kwargs)

    return flat_lc, trend_lc


def _spline_detrend(
    lc: LightCurve,
    window_days: float,
    cadence: float,
) -> tuple[LightCurve, LightCurve]:
    """Detrend using lightkurve's Savitzky-Golay spline flatten."""
    window_points = max(31, int(window_days / cadence))
    if window_points % 2 == 0:
        window_points += 1

    lc_flat, trend = lc.flatten(
        window_length=window_points,
        return_trend=True,
        polyorder=2,
    )
    return lc_flat, trend
