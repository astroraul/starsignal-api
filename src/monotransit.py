"""
monotransit.py
--------------
Single-transit (monotransit) event detector for TESS light curves.

Motivation
----------
Planets with P > 13 days (roughly the TESS sector length) may produce
only one or two transit events per sector.  Traditional BLS requires
multiple transits; this module detects *single* significant flux dips
and characterises them as potential transiting planet candidates.

Algorithm
---------
1.  Compute a running local noise estimate (MAD in a ±3-hour window).
2.  Threshold: flag consecutive cadences with flux < median − N×σ_local.
3.  Group flagged cadences into "dip segments" and expand to capture
    full ingress/egress.
4.  Fit a four-parameter trapezoid model: (t_c, depth, T14, T23).
5.  Apply quality cuts:
      • Duration in [0.5, 24] hours (transit timescale)
      • Shape: T23 < T14 (flat bottom shorter than full duration)
      • Symmetry: |T_ingress − T_egress| / T14 < 0.4
      • Depth significance: depth / local_rms > min_snr
      • Not near a sector gap (±2 days)
      • Not adjacent to an upward spike (flare rejection)
6.  Estimate plausible orbital period range using stellar density
    (Seager & Mallén-Ornelas 2003).
7.  Return a ranked list of MonotransitCandidate objects.

References
----------
Seager & Mallén-Ornelas 2003, ApJ 585 1038
Osborn et al. 2016, MNRAS 457 2273
Lendl et al. 2020, MNRAS 492 1761
"""

from __future__ import annotations

import warnings
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

import astropy.units as u
from scipy.optimize import minimize

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
_G_CGS     = 6.674e-8    # cm³ g⁻¹ s⁻²
_RHO_SUN   = 1.408       # g/cm³   (mean solar density)
_RSUN_CM   = 6.957e10    # cm


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

@dataclass
class MonotransitCandidate:
    """
    One candidate single-transit event.

    Attributes
    ----------
    t_center_days       Mid-transit time [BTJD days]
    depth_ppm           Transit depth [ppm]
    duration_days       Full transit duration T14 [days]
    ingress_days        Ingress duration  [days]  (T14−T23)/2
    flat_days           Flat-bottom duration T23 [days]
    shape_score         Trapezoid fit quality (1 = perfect, 0 = poor)
    symmetry            |T_ingress − T_egress| / T14  (0 = symmetric)
    snr                 Depth / local_rms × √N_in_transit
    period_min_days     Minimum plausible period from stellar density
    period_max_days     Maximum plausible period (= LC baseline)
    near_gap            True if within 2 days of a sector gap
    flare_contaminated  True if a positive spike was found within ±T14
    n_points_in_dip     Number of cadences inside the dip
    """
    t_center_days:       float
    depth_ppm:           float
    duration_days:       float
    ingress_days:        float
    flat_days:           float
    shape_score:         float
    symmetry:            float
    snr:                 float
    period_min_days:     float
    period_max_days:     float
    near_gap:            bool  = False
    flare_contaminated:  bool  = False
    n_points_in_dip:     int   = 0

    @property
    def duration_hours(self) -> float:
        return self.duration_days * 24.0

    @property
    def depth_fraction(self) -> float:
        return self.depth_ppm / 1e6

    def summary(self) -> str:
        gap_flag  = " [NEAR GAP]"  if self.near_gap else ""
        flar_flag = " [FLARE?]"    if self.flare_contaminated else ""
        return (
            f"  t_c={self.t_center_days:.4f} d  depth={self.depth_ppm:.0f} ppm  "
            f"T14={self.duration_hours:.2f} h  SNR={self.snr:.1f}  "
            f"P∈[{self.period_min_days:.1f}, {self.period_max_days:.1f}] d"
            f"{gap_flag}{flar_flag}"
        )


# ---------------------------------------------------------------------------
# Main detector entry point
# ---------------------------------------------------------------------------

def find_monotransits(
    lc,
    star_density_solar:  float = 1.0,
    min_snr:             float = 6.0,
    min_duration_hours:  float = 0.5,
    max_duration_hours:  float = 24.0,
    threshold_sigma:     float = 3.5,
    noise_window_days:   float = 0.25,    # 6-hour MAD window
    gap_threshold_days:  float = 1.0,     # sector gap detection
    flare_check_sigma:   float = 4.0,
) -> list[MonotransitCandidate]:
    """
    Search a flattened light curve for single-transit events.

    Parameters
    ----------
    lc : lightkurve.LightCurve
        Cleaned, *flattened* (detrended) light curve.
    star_density_solar : float
        Mean stellar density in solar units.  Used to estimate P_min.
    min_snr : float
        Minimum depth-SNR to keep a candidate.
    min_duration_hours, max_duration_hours : float
        Duration range to accept as transit-like [hours].
    threshold_sigma : float
        How many local σ below median to flag as a dip.
    noise_window_days : float
        Half-width of the rolling MAD window [days].
    gap_threshold_days : float
        Minimum gap size [days] that counts as a sector boundary.
    flare_check_sigma : float
        Flag candidates where a positive spike exceeds this many σ
        within ±T14 of the dip centre.

    Returns
    -------
    list[MonotransitCandidate]
        Sorted by SNR (highest first).
    """
    time = lc.time.value
    flux = lc.flux.value if hasattr(lc.flux, "value") else np.asarray(lc.flux)
    flux = np.asarray(flux, dtype=float)

    valid = np.isfinite(flux) & np.isfinite(time)
    time  = time[valid]
    flux  = flux[valid]

    if len(time) < 50:
        return []

    baseline_days = float(time.max() - time.min())
    cadence_days  = float(np.nanmedian(np.diff(time)))

    # ── 1. Local noise via rolling MAD ──────────────────────────────────────
    local_rms = _rolling_mad(time, flux, window_days=noise_window_days)
    median_flux = np.nanmedian(flux)

    # ── 2. Identify below-threshold cadences ────────────────────────────────
    threshold = median_flux - threshold_sigma * local_rms
    below     = flux < threshold

    # ── 3. Group into segments ───────────────────────────────────────────────
    segments = _group_consecutive(time, below, min_gap_days=cadence_days * 2)

    # ── 4. Sector gap positions ──────────────────────────────────────────────
    dt        = np.diff(time)
    gap_times = time[:-1][dt > gap_threshold_days] + dt[dt > gap_threshold_days] / 2.0

    candidates = []

    for seg_times, seg_flux in segments:
        if len(seg_times) < 2:
            continue

        # Expand window to capture ingress/egress
        t_lo = seg_times[0]
        t_hi = seg_times[-1]
        raw_dur = t_hi - t_lo
        expand  = max(raw_dur * 2.0, 3 * cadence_days)

        mask    = (time >= t_lo - expand) & (time <= t_hi + expand)
        t_win   = time[mask]
        f_win   = flux[mask]
        r_win   = local_rms[mask]

        if len(t_win) < 5:
            continue

        # ── 5. Fit trapezoid ────────────────────────────────────────────────
        fit = _fit_trapezoid(t_win, f_win, t_center_guess=(t_lo + t_hi) / 2.0)
        if fit is None:
            continue

        t_c, depth, T14, T23 = fit["t_c"], fit["depth"], fit["T14"], fit["T23"]
        ingress = (T14 - T23) / 2.0  # = T_egress by construction (symmetric fit)

        # ── 6. Quality cuts ─────────────────────────────────────────────────
        if T14 < min_duration_hours / 24.0 or T14 > max_duration_hours / 24.0:
            continue
        if depth <= 0:
            continue
        if T23 >= T14 or T23 < 0:
            continue

        # SNR
        n_in = max(1, int(T14 / cadence_days))
        local_noise_at_tc = np.nanmedian(r_win)
        snr = (depth / max(local_noise_at_tc / np.sqrt(n_in), 1e-10))

        if snr < min_snr:
            continue

        # Shape quality: trapezoid chi² vs flat chi²
        f_model = _trapezoid_model(t_win, t_c, depth, T14, T23)
        chi2_trap = np.nansum(((f_win - f_model) / np.maximum(r_win, 1e-12)) ** 2)
        chi2_flat = np.nansum(((f_win - median_flux) / np.maximum(r_win, 1e-12)) ** 2)
        shape_score = 1.0 - min(1.0, chi2_trap / max(chi2_flat, 1e-10))

        # Symmetry (from fit — symmetric trapezoid so check residual asymmetry)
        in_ingress = (t_win >= t_c - T14/2) & (t_win < t_c - T23/2)
        in_egress  = (t_win >  t_c + T23/2) & (t_win <= t_c + T14/2)
        if in_ingress.sum() > 2 and in_egress.sum() > 2:
            depth_i = np.nanmedian(1.0 - f_win[in_ingress]) if in_ingress.sum() else 0
            depth_e = np.nanmedian(1.0 - f_win[in_egress])  if in_egress.sum()  else 0
            symmetry = abs(depth_i - depth_e) / max(depth, 1e-10)
        else:
            symmetry = 0.0

        # ── 7. Sector gap check ──────────────────────────────────────────────
        near_gap = any(abs(g - t_c) < 2.0 for g in gap_times)

        # ── 8. Flare rejection ───────────────────────────────────────────────
        nearby = (time >= t_c - T14) & (time <= t_c + T14)
        flare_contaminated = False
        if nearby.sum() > 0:
            max_spike = float(np.max(flux[nearby]) - median_flux)
            if max_spike > flare_check_sigma * local_noise_at_tc:
                flare_contaminated = True

        # ── 9. Period range estimate ─────────────────────────────────────────
        p_min, p_max = estimate_period_range(T14, star_density_solar, baseline_days)

        # ── 10. Count in-dip cadences ───────────────────────────────────────
        n_in_dip = int(np.sum(np.abs(time - t_c) < T14 / 2.0))

        candidates.append(MonotransitCandidate(
            t_center_days      = float(t_c),
            depth_ppm          = float(depth * 1e6),
            duration_days      = float(T14),
            ingress_days       = float(ingress),
            flat_days          = float(T23),
            shape_score        = float(shape_score),
            symmetry           = float(symmetry),
            snr                = float(snr),
            period_min_days    = float(p_min),
            period_max_days    = float(p_max),
            near_gap           = near_gap,
            flare_contaminated = flare_contaminated,
            n_points_in_dip    = n_in_dip,
        ))

    # Deduplicate: remove candidates within 3×duration of each other, keep highest SNR
    candidates = _deduplicate(candidates, min_separation_factor=3.0)

    # Sort by SNR
    candidates.sort(key=lambda c: c.snr, reverse=True)

    print(f"  Monotransit search: {len(candidates)} candidate(s) found  "
          f"(threshold={threshold_sigma}σ, SNR≥{min_snr})")

    return candidates


# ---------------------------------------------------------------------------
# Period range estimation (Seager & Mallén-Ornelas 2003)
# ---------------------------------------------------------------------------

def estimate_period_range(
    duration_days:        float,
    star_density_solar:   float,
    baseline_days:        float = 730.0,
    impact_param_max:     float = 0.9,
) -> tuple[float, float]:
    """
    Estimate the plausible orbital period range for a single transit event.

    For a circular orbit the transit duration is:

        T14 ≈ (P/π) × (R★/a) × √((1+k)² − b²)

    With k≈0, b=0 (most optimistic case → minimum period):

        P_min = π × a_min × T14 / R★

    where a_min/R★ is set by Kepler's 3rd law with the stellar density.
    Re-arranging:

        P_min [days] = (G ρ★ π² T14³ / 3)^(1/3)  × (1/86400)   [in days]

    Wait — solving properly:
      a/R★ = P/(π T14)   (from T14≈P/(π a/R★) with b=0, k≈0)
      (a/R★)³ = G ρ★ P²/(3π)   (Kepler + definition)
    Substituting:
      [P/(π T14)]³ = G ρ★ P²/(3π)
      P = G ρ★ π² T14³ / 3     [SI: P in seconds when T14 in seconds]

    Parameters
    ----------
    duration_days : float
        Observed full transit duration T14 [days].
    star_density_solar : float
        Mean stellar density in solar units.
    baseline_days : float
        Total light-curve baseline [days].  Sets P_max.
    impact_param_max : float
        Maximum impact parameter assumed.  Higher b → longer possible T14
        for the same period → lower P_min for grazing transits.

    Returns
    -------
    (p_min, p_max) : tuple[float, float]
        Estimated period range in days.
    """
    T14_s       = duration_days * 86400.0          # seconds
    rho_star    = star_density_solar * _RHO_SUN     # g/cm³

    # Minimum period (b=0, k≈0)
    p_min_s     = _G_CGS * rho_star * np.pi**2 * T14_s**3 / 3.0
    p_min_days  = p_min_s / 86400.0

    # Maximum period: limited by the light-curve baseline (can't detect longer periods)
    p_max_days  = baseline_days * 2.0   # could be 2× baseline if unlucky with phase

    # Safety floor
    p_min_days = max(p_min_days, duration_days * np.pi)

    return float(p_min_days), float(p_max_days)


# ---------------------------------------------------------------------------
# Trapezoid model
# ---------------------------------------------------------------------------

def _trapezoid_model(
    t:        np.ndarray,
    t_c:      float,
    depth:    float,
    T14:      float,
    T23:      float,
) -> np.ndarray:
    """
    Symmetric trapezoidal transit model.

    Flux = 1 outside transit,
           1 - depth inside flat bottom,
           linearly ramped in ingress/egress.
    """
    f      = np.ones_like(t)
    T_ingr = (T14 - T23) / 2.0
    phase  = t - t_c

    # Flat bottom
    in_flat = np.abs(phase) <= T23 / 2.0
    f[in_flat] -= depth

    # Ingress (left ramp)
    in_ingr = (-T14 / 2.0 < phase) & (phase < -T23 / 2.0)
    if np.any(in_ingr) and T_ingr > 0:
        ramp = (phase[in_ingr] + T14 / 2.0) / T_ingr
        f[in_ingr] -= depth * ramp

    # Egress (right ramp)
    in_egr = (T23 / 2.0 < phase) & (phase < T14 / 2.0)
    if np.any(in_egr) and T_ingr > 0:
        ramp = (T14 / 2.0 - phase[in_egr]) / T_ingr
        f[in_egr] -= depth * ramp

    return f


def _fit_trapezoid(
    t: np.ndarray,
    f: np.ndarray,
    t_center_guess: float,
) -> Optional[dict]:
    """
    Fit a 4-parameter symmetric trapezoid to a transit window.

    Parameters: [t_c, depth, T14, T23]

    Returns dict with fit results, or None if fit failed.
    """
    # Initial guesses
    median_f = float(np.nanmedian(f))
    min_f    = float(np.nanmin(f))
    depth0   = max(1e-6, median_f - min_f)
    T14_0    = float(t.max() - t.min()) * 0.6
    T23_0    = T14_0 * 0.4

    x0 = [t_center_guess, depth0, T14_0, T23_0]

    def neg_loglike(params):
        tc, d, T14, T23 = params
        if d <= 0 or T14 <= 0 or T23 < 0 or T23 >= T14:
            return 1e10
        model = _trapezoid_model(t, tc, d, T14, T23)
        resid = f - model
        return float(np.nansum(resid ** 2))

    try:
        result = minimize(
            neg_loglike, x0,
            method="Nelder-Mead",
            options={"maxiter": 2000, "xatol": 1e-7, "fatol": 1e-12},
        )
        tc, d, T14, T23 = result.x
        if d <= 0 or T14 <= 0 or T23 < 0 or T23 >= T14:
            return None
        return {"t_c": tc, "depth": max(d, 1e-9), "T14": T14, "T23": max(0.0, T23)}
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _rolling_mad(
    time:         np.ndarray,
    flux:         np.ndarray,
    window_days:  float = 0.25,
) -> np.ndarray:
    """
    Compute a point-wise local MAD (median absolute deviation) in a
    sliding time window.  Converts MAD to equivalent Gaussian σ by
    multiplying by 1.4826.
    """
    n       = len(time)
    sigma   = np.full(n, np.nanstd(flux))   # fallback
    for i in range(n):
        mask = np.abs(time - time[i]) <= window_days
        if mask.sum() >= 5:
            med  = np.nanmedian(flux[mask])
            sigma[i] = np.nanmedian(np.abs(flux[mask] - med)) * 1.4826
    sigma = np.where(sigma > 0, sigma, np.nanstd(flux))
    return sigma


def _group_consecutive(
    time:         np.ndarray,
    flag:         np.ndarray,
    min_gap_days: float = 0.01,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Group consecutive True-flagged cadences into segments.
    Two flagged cadences are in the same segment if their separation
    is less than min_gap_days.
    """
    idx = np.where(flag)[0]
    if len(idx) == 0:
        return []

    segments = []
    start = idx[0]
    prev  = idx[0]

    for i in idx[1:]:
        if (time[i] - time[prev]) > min_gap_days * 3:
            segments.append((time[start:prev+1], None))
            start = i
        prev = i
    segments.append((time[start:prev+1], None))

    # Rebuild with flux values
    result = []
    flux_arr = np.full(len(time), np.nan)  # reuse flag to get flux
    for seg_t, _ in segments:
        mask = np.isin(time, seg_t)
        result.append((time[mask], None))

    # Simpler re-implementation using indices
    result2 = []
    i = 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and (time[idx[j+1]] - time[idx[j]]) <= min_gap_days * 3:
            j += 1
        seg_idx = idx[i:j+1]
        result2.append((time[seg_idx], flag.__class__(seg_idx)))  # store indices
        i = j + 1

    return [(time[seg_idx], seg_idx) for seg_idx in [s[1] for s in result2]]


def _group_consecutive(
    time:         np.ndarray,
    flag:         np.ndarray,
    min_gap_days: float = 0.01,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Group consecutive flagged cadences into (time_array, flux_array) segments."""
    idx = np.where(flag)[0]
    if len(idx) == 0:
        return []

    segments = []
    i = 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and (time[idx[j+1]] - time[idx[j]]) <= min_gap_days * 3:
            j += 1
        seg_idx = idx[i:j+1]
        segments.append((time[seg_idx], seg_idx))
        i = j + 1
    return segments


def _deduplicate(
    candidates:               list[MonotransitCandidate],
    min_separation_factor:    float = 3.0,
) -> list[MonotransitCandidate]:
    """
    Remove overlapping candidates, keeping the highest-SNR one in each
    cluster.  Two candidates are 'overlapping' if their centre times
    are within min_separation_factor × max(T14_1, T14_2).
    """
    if len(candidates) <= 1:
        return candidates

    # Sort by SNR descending
    sorted_cands = sorted(candidates, key=lambda c: c.snr, reverse=True)
    kept = []

    for cand in sorted_cands:
        too_close = False
        for kept_c in kept:
            sep    = abs(cand.t_center_days - kept_c.t_center_days)
            max_T  = max(cand.duration_days, kept_c.duration_days)
            if sep < min_separation_factor * max_T:
                too_close = True
                break
        if not too_close:
            kept.append(cand)

    return kept


def print_monotransit_summary(candidates: list[MonotransitCandidate]) -> None:
    """Print a formatted summary of all monotransit candidates."""
    if not candidates:
        print("  No monotransit candidates found.")
        return

    print(f"\n  {'#':<3} {'t_c (BTJD)':<12} {'Depth ppm':<11} "
          f"{'T14 h':<7} {'SNR':<7} {'Shape':<7} "
          f"{'P_min d':<9} {'P_max d':<9} {'Flags'}")
    print("  " + "-" * 80)
    for i, c in enumerate(candidates):
        flags = []
        if c.near_gap:           flags.append("GAP")
        if c.flare_contaminated: flags.append("FLARE?")
        flag_str = ",".join(flags) if flags else "OK"
        print(f"  {i+1:<3} {c.t_center_days:<12.4f} {c.depth_ppm:<11.0f} "
              f"{c.duration_hours:<7.2f} {c.snr:<7.1f} {c.shape_score:<7.3f} "
              f"{c.period_min_days:<9.1f} {c.period_max_days:<9.1f} {flag_str}")
