"""
target_selection.py
-------------------
Target selection for high-probability new exoplanet discoveries.

Prioritises K- and M-dwarf host stars because:
  • Larger planet/star radius ratio → deeper, more detectable transits
  • Smaller stellar radii → better-constrained planet sizes
  • Longer mission fractions → more transits observed per baseline
  • Higher occurrence rates for small planets (Howard et al. 2012)

Query workflow
--------------
1.  Query the TESS Input Catalog (TIC v8.2) via astroquery.mast for stars
    matching Teff, Tmag, and luminosity-class criteria.
2.  Compute a per-star observability score combining brightness, stellar
    type, and expected transit depth amplification.
3.  Return a ranked list of StellarTarget objects for downstream processing.

References
----------
Sullivan et al. 2015, ApJ 809 77
Howard et al. 2012, ApJS 201 15
"""

from __future__ import annotations

import warnings
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

warnings.filterwarnings("ignore")

# Stellar type classification boundaries (Teff in K)
_MCLASS  = (2700, 3900)
_KCLASS  = (3900, 5200)
_GCLASS  = (5200, 6000)
_FCLASS  = (6000, 7500)

# Density lookup: spectral type → approximate mean stellar density (g/cm³)
_DENSITY_TABLE = {
    "M": 5.0,
    "K": 2.0,
    "G": 1.4,
    "F": 0.7,
    "A": 0.4,
}


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

@dataclass
class StellarTarget:
    """
    One candidate host star from the TIC with derived selection scores.

    Attributes
    ----------
    tic_id          TIC identifier (integer)
    ra, dec         Sky coordinates [deg]
    teff            Effective temperature [K]
    radius          Stellar radius [R⊙]
    mass            Stellar mass [M⊙]
    tmag            TESS magnitude
    logg            log g [cgs]
    distance_pc     Distance [pc]  (NaN if unknown)
    spectral_class  'M', 'K', 'G', 'F', 'A', or '?'
    density_solar   Estimated mean stellar density [ρ⊙]  (ρ⊙ = 1.41 g/cm³)
    priority_score  Selection score (higher = more valuable)
    """
    tic_id:          int
    ra:              float
    dec:             float
    teff:            float
    radius:          float
    mass:            float
    tmag:            float
    logg:            float         = float("nan")
    distance_pc:     float         = float("nan")
    spectral_class:  str           = "?"
    density_solar:   float         = 1.0
    priority_score:  float         = 0.0

    def __post_init__(self):
        self.spectral_class = _classify_star(self.teff)
        self.density_solar  = _estimate_density(self.mass, self.radius)


def _classify_star(teff: float) -> str:
    if   _MCLASS[0] <= teff < _MCLASS[1]: return "M"
    elif _KCLASS[0] <= teff < _KCLASS[1]: return "K"
    elif _GCLASS[0] <= teff < _GCLASS[1]: return "G"
    elif _FCLASS[0] <= teff < _FCLASS[1]: return "F"
    elif teff >= _FCLASS[1]:              return "A"
    else:                                  return "?"


def _estimate_density(mass: float, radius: float) -> float:
    """ρ / ρ⊙ = (M/M⊙) / (R/R⊙)³"""
    if radius > 0 and np.isfinite(radius) and np.isfinite(mass):
        return float(mass / radius**3)
    return 1.0


# ---------------------------------------------------------------------------
# TIC queries
# ---------------------------------------------------------------------------

def query_km_dwarfs(
    ra_center_deg: float = 83.8,
    dec_center_deg: float = -5.4,
    search_radius_deg: float = 15.0,
    tmag_max: float = 12.0,
    teff_min: float = 2700.0,
    teff_max: float = 5300.0,
    max_results: int = 500,
) -> list[StellarTarget]:
    """
    Query the TIC for K- and M-dwarf stars in a sky cone.

    Parameters
    ----------
    ra_center_deg, dec_center_deg : float
        Sky cone centre (J2000).
    search_radius_deg : float
        Cone search radius [degrees].
    tmag_max : float
        Faintest TESS magnitude included.
    teff_min, teff_max : float
        Effective temperature range [K].
    max_results : int
        Maximum number of rows returned from the TIC query.

    Returns
    -------
    list[StellarTarget]
        Ranked list of K/M dwarf candidates (brightest, most valuable first).
    """
    from astroquery.mast import Catalogs
    import astropy.coordinates as coord
    import astropy.units as u

    print(f"  Querying TIC for K/M dwarfs: cone ({ra_center_deg:.1f}°, {dec_center_deg:.1f}°) "
          f"r={search_radius_deg:.1f}°, Tmag≤{tmag_max}, Teff={teff_min:.0f}–{teff_max:.0f} K ...")

    try:
        catalogue = Catalogs.query_region(
            coord.SkyCoord(ra=ra_center_deg * u.deg, dec=dec_center_deg * u.deg),
            radius=search_radius_deg * u.deg,
            catalog="TIC",
        )
    except Exception as exc:
        print(f"  TIC cone query failed: {exc}")
        return []

    return _parse_tic_table(catalogue, tmag_max, teff_min, teff_max, max_results)


def query_by_tic_ids(tic_ids: list[int]) -> list[StellarTarget]:
    """
    Retrieve TIC stellar parameters for a specific list of TIC IDs.

    Parameters
    ----------
    tic_ids : list[int]

    Returns
    -------
    list[StellarTarget]
    """
    from astroquery.mast import Catalogs

    id_str = ",".join(str(i) for i in tic_ids)
    print(f"  Querying TIC for {len(tic_ids)} target(s) ...")
    try:
        catalogue = Catalogs.query_criteria(catalog="TIC", ID=list(tic_ids))
    except Exception as exc:
        print(f"  TIC ID query failed: {exc}")
        # Return minimal stubs so the pipeline can continue
        stubs = []
        for tid in tic_ids:
            stubs.append(StellarTarget(
                tic_id=tid, ra=float("nan"), dec=float("nan"),
                teff=5000.0, radius=1.0, mass=1.0, tmag=10.0,
            ))
        return stubs

    return _parse_tic_table(catalogue, tmag_max=99.0, teff_min=0, teff_max=99999,
                            max_results=len(tic_ids) * 2)


def _parse_tic_table(
    table,
    tmag_max: float,
    teff_min: float,
    teff_max: float,
    max_results: int,
) -> list[StellarTarget]:
    """Parse an astropy Table from a TIC query into StellarTarget objects."""
    import numpy as np

    def _safe(row, col, default=float("nan")):
        try:
            v = row[col]
            return float(v) if (v is not None and np.isfinite(float(v))) else default
        except Exception:
            return default

    targets = []
    for row in table:
        try:
            tic_id  = int(row["ID"])
            teff    = _safe(row, "Teff")
            tmag    = _safe(row, "Tmag")
            radius  = _safe(row, "rad", default=1.0)
            mass    = _safe(row, "mass", default=1.0)
            ra      = _safe(row, "ra")
            dec     = _safe(row, "dec")
            logg    = _safe(row, "logg")
            dist    = _safe(row, "d")

            # Apply filters
            if np.isnan(teff) or not (teff_min <= teff <= teff_max):
                continue
            if np.isnan(tmag) or tmag > tmag_max:
                continue
            if radius <= 0 or np.isnan(radius):
                radius = 1.0
            if mass <= 0 or np.isnan(mass):
                mass = 1.0

            t = StellarTarget(
                tic_id=tic_id,
                ra=ra, dec=dec,
                teff=teff, radius=radius, mass=mass,
                tmag=tmag, logg=logg, distance_pc=dist,
            )
            targets.append(t)

            if len(targets) >= max_results:
                break

        except Exception:
            continue

    print(f"  Found {len(targets)} K/M dwarf candidates in TIC.")

    # Score and rank
    for t in targets:
        t.priority_score = _compute_priority_score(t)

    targets.sort(key=lambda t: t.priority_score, reverse=True)
    return targets


# ---------------------------------------------------------------------------
# Priority scoring
# ---------------------------------------------------------------------------

_TYPE_WEIGHT = {"M": 1.0, "K": 0.85, "G": 0.6, "F": 0.4, "A": 0.2, "?": 0.3}


def _compute_priority_score(t: StellarTarget) -> float:
    """
    Compute a [0–1] target priority score.

    Components
    ----------
    brightness_score   : prefers Tmag 6–11  (brighter = easier RV follow-up)
    type_score         : prefers M > K > G > F > A
    size_score         : prefers smaller stars (larger transit signal)
    """
    # Brightness: peak weight at Tmag~9, drop off at extremes
    tmag_centre = 9.0
    tmag_width  = 3.0
    brightness  = np.exp(-0.5 * ((t.tmag - tmag_centre) / tmag_width) ** 2)

    # Stellar type
    type_w = _TYPE_WEIGHT.get(t.spectral_class, 0.3)

    # Size: prefer smaller (1/(1+R)) normalised so R=0.5 gives ~0.67
    size_w = 1.0 / (1.0 + max(0.1, t.radius))

    return float(0.4 * brightness + 0.4 * type_w + 0.2 * size_w)


# ---------------------------------------------------------------------------
# Variability assessment (post-download)
# ---------------------------------------------------------------------------

def measure_photometric_variability(lc) -> float:
    """
    Estimate the intrinsic stellar variability from a light curve.

    Returns the 90th-percentile minus 10th-percentile range of the
    flux in the detrended light curve (a robust scatter estimate).
    Higher values indicate more variable stars, which are harder to
    search for transit signals.

    Parameters
    ----------
    lc : lightkurve.LightCurve

    Returns
    -------
    variability : float   [normalised flux units, ~ppm/1e6]
    """
    flux = lc.flux.value if hasattr(lc.flux, "value") else np.asarray(lc.flux)
    flux = flux[np.isfinite(flux)]
    if len(flux) < 10:
        return float("nan")
    p10, p90 = np.nanpercentile(flux, [10, 90])
    return float(p90 - p10)


def print_target_summary(targets: list[StellarTarget], n: int = 10) -> None:
    """Print a ranked summary of the top-N targets."""
    print(f"\n{'Rank':<5} {'TIC':<12} {'Type':<5} {'Teff':>6} {'R/R⊙':>6} "
          f"{'Tmag':>6} {'d_pc':>7} {'Score':>6}")
    print("-" * 60)
    for i, t in enumerate(targets[:n]):
        dist = f"{t.distance_pc:.0f}" if np.isfinite(t.distance_pc) else "  —"
        print(f"{i+1:<5} {t.tic_id:<12} {t.spectral_class:<5} {t.teff:>6.0f} "
              f"{t.radius:>6.2f} {t.tmag:>6.2f} {dist:>7} {t.priority_score:>6.3f}")
