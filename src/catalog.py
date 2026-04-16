"""
catalog.py
----------
Fetches and filters the NASA TESS Objects of Interest (TOI) catalog
directly via the NASA Exoplanet Archive TAP/sync endpoint.

Column names were updated in the Archive's schema migration (2023):
  tic_id          -> tid
  toi_period      -> pl_orbper   (was already pl_orbper)
  toi_depth       -> pl_trandep  (ppm)
  toi_duration    -> pl_trandurh (hours)
  toi_tfop_wg_disp-> tfopwg_disp
"""

from __future__ import annotations

import warnings
from io import StringIO

import numpy as np
import pandas as pd
import requests

# ---------------------------------------------------------------------------
# TAP endpoint & column selection
# ---------------------------------------------------------------------------
TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

#: All columns pulled from the TOI table.
#: Stellar params (st_*) are used for radius estimation and Teq calculation.
COLUMNS = (
    "tid, toi, pl_orbper, pl_rade, pl_trandep, pl_trandurh, "
    "pl_tranmid, ra, dec, tfopwg_disp, "
    "st_rad, st_teff, st_logg, st_tmag, st_pmra, st_pmdec"
)

# Solar / Earth reference values
R_SUN_M   = 6.957e8        # m
R_SUN_EARTH = 109.076      # 1 R_sun in Earth radii
M_SUN_KG  = 1.989e30       # kg
G_SI      = 6.674e-11      # m^3 kg^-1 s^-2
AU_M      = 1.496e11       # m
L_SUN     = 3.846e26       # W


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fetch_toi_catalog(min_depth_ppm: float = 500.0) -> pd.DataFrame:
    """
    Download the complete TOI catalog from NASA Exoplanet Archive and
    return a cleaned, filtered DataFrame.

    Parameters
    ----------
    min_depth_ppm : float
        Minimum transit depth in parts-per-million to include.

    Returns
    -------
    pd.DataFrame
        Filtered, sorted TOI catalog with a ``duration_days`` column added.
    """
    print("Fetching TOI catalog from NASA Exoplanet Archive ...")
    resp = requests.get(
        TAP_URL,
        params={"query": f"select {COLUMNS} from toi", "format": "csv"},
        timeout=120,
    )
    resp.raise_for_status()

    df = pd.read_csv(StringIO(resp.text), comment="#")

    # Ensure tid is integer where available
    df["tid"] = pd.to_numeric(df["tid"], errors="coerce")

    # Drop rows that are unworkable for detection
    required = ["pl_orbper", "pl_trandep", "pl_trandurh", "tid"]
    n_before = len(df)
    df = df.dropna(subset=required).reset_index(drop=True)
    print(f"  {n_before} total TOIs, {n_before - len(df)} dropped for missing data.")

    # Derived quantities
    df["duration_days"] = df["pl_trandurh"] / 24.0

    # Depth filter
    df = df[df["pl_trandep"] >= min_depth_ppm].reset_index(drop=True)

    # Best targets first
    df = df.sort_values("pl_trandep", ascending=False).reset_index(drop=True)

    print(f"  {len(df)} TOIs remain with transit depth >= {min_depth_ppm:.0f} ppm.")
    return df


def get_target(df: pd.DataFrame, toi_id: str) -> pd.Series:
    """
    Return the catalog row for a specific TOI identifier.

    Parameters
    ----------
    toi_id : str
        TOI identifier string, e.g. ``'144.01'`` or ``'144'``.

    Returns
    -------
    pd.Series
    """
    try:
        toi_float = float(toi_id)
    except ValueError:
        raise ValueError(f"Cannot parse TOI id '{toi_id}' as a number.")

    mask = np.isclose(df["toi"].astype(float), toi_float, atol=0.001)
    matches = df[mask]
    if matches.empty:
        sample = df["toi"].head(10).tolist()
        raise ValueError(
            f"TOI '{toi_id}' not found in the catalog.\n"
            f"Sample of available TOIs: {sample}"
        )
    return matches.iloc[0]


def print_top_targets(df: pd.DataFrame, n: int = 20) -> None:
    """Print the *n* most easily detectable TOIs (deepest transits)."""
    show = ["toi", "tid", "pl_orbper", "pl_trandep", "pl_trandurh",
            "st_tmag", "tfopwg_disp"]
    show = [c for c in show if c in df.columns]
    print(f"\nTop {n} targets by transit depth (ppm):")
    print(df[show].head(n).to_string(index=False))
    print()


# ---------------------------------------------------------------------------
# Physical helpers
# ---------------------------------------------------------------------------

def compute_a_over_rs(
    period_days: float,
    star_radius_solar: float = 1.0,
    star_mass_solar: float | None = None,
) -> float:
    """
    Compute the scaled semi-major axis a/R★ from Kepler's third law.

    If ``star_mass_solar`` is not provided, it is estimated from the
    empirical main-sequence mass–radius relation M ∝ R^0.8.

    Parameters
    ----------
    period_days : float
    star_radius_solar : float
    star_mass_solar : float, optional

    Returns
    -------
    float
        a / R★  (dimensionless)
    """
    if star_mass_solar is None:
        star_mass_solar = star_radius_solar ** 0.8   # crude MS approximation

    P_s = period_days * 86400.0
    Ms  = star_mass_solar * M_SUN_KG
    Rs  = star_radius_solar * R_SUN_M

    a_m = (G_SI * Ms * P_s**2 / (4.0 * np.pi**2)) ** (1.0 / 3.0)
    return float(a_m / Rs)


def compute_equilibrium_temperature(
    teff_star: float,
    a_over_rs: float,
    albedo: float = 0.3,
) -> float:
    """
    Estimate the planetary equilibrium temperature assuming full
    heat redistribution and a Bond albedo *A*.

    T_eq = T★ × (R★ / 2a)^(1/2) × (1 − A)^(1/4)
         = T★ × (1 / sqrt(2 × a/R★)) × (1 − A)^(1/4)

    Parameters
    ----------
    teff_star : float   Stellar effective temperature [K]
    a_over_rs : float   Scaled semi-major axis a/R★
    albedo : float      Bond albedo (0.3 for Earth-like)

    Returns
    -------
    float   T_eq in Kelvin
    """
    return float(teff_star * np.sqrt(1.0 / (2.0 * a_over_rs)) * (1.0 - albedo) ** 0.25)


def compute_insolation(
    teff_star: float,
    star_radius_solar: float,
    a_over_rs: float,
) -> float:
    """
    Incident stellar flux relative to Earth's insolation (S⊕).

    S/S⊕ = (L★/L⊙) / (d/1 AU)²
    where d = a/R★ × R★.

    Parameters
    ----------
    teff_star : float
    star_radius_solar : float
    a_over_rs : float

    Returns
    -------
    float  Flux in units of Earth's insolation S⊕.
    """
    # Stellar luminosity relative to Sun
    L_rel = star_radius_solar**2 * (teff_star / 5778.0) ** 4

    # Semi-major axis in AU
    a_m  = a_over_rs * star_radius_solar * R_SUN_M
    a_AU = a_m / AU_M

    return float(L_rel / a_AU**2)
