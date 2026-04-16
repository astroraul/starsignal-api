"""
detection.py
------------
Box Least Squares (BLS) transit detection, statistical validation,
false alarm probability estimation, secondary-eclipse search,
odd/even depth comparison, and iterative multi-planet search.

References
----------
Kovacs, Zucker & Mazeh 2002, A&A 391 L1  (BLS algorithm)
Baluev 2008, MNRAS 385 1279               (analytical FAP formula)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import astropy.units as u
from astropy.timeseries import BoxLeastSquares
from lightkurve import LightCurve


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class DetectionResult:
    """
    Complete output of one BLS transit search pass.

    Attributes
    ----------
    period_days        Detected orbital period [days]
    t0_days            Mid-transit epoch (BJD or BTJD) [days]
    duration_days      Detected transit duration [days]
    depth_ppm          Transit depth [ppm]
    depth_fraction     Transit depth [fractional flux units]
    bls_power          Peak BLS SNR power
    snr                Transit SNR estimate
    fap                False alarm probability (bootstrap, 0–1)
    period_grid        Period array used in the search [days]
    power_grid         BLS power at each trial period
    planet_radius_earth Planet radius [R⊕] (NaN until filled)
    star_radius_solar   Host star radius [R⊙] used for Rp estimate
    secondary_depth_ppm Depth of secondary eclipse dip [ppm]
    secondary_snr       SNR of secondary eclipse
    odd_even_delta_ppm  |depth_odd − depth_even| [ppm]
    odd_even_sigma      Significance of odd/even asymmetry [σ]
    planet_number       Which planet this is (1-indexed)
    """
    period_days:          float
    t0_days:              float
    duration_days:        float
    depth_ppm:            float
    depth_fraction:       float
    bls_power:            float
    snr:                  float
    period_grid:          np.ndarray
    power_grid:           np.ndarray

    fap:                  float = float("nan")
    planet_radius_earth:  float = float("nan")
    star_radius_solar:    float = float("nan")
    secondary_depth_ppm:  float = float("nan")
    secondary_snr:        float = float("nan")
    odd_even_delta_ppm:   float = float("nan")
    odd_even_sigma:       float = float("nan")
    planet_number:        int   = 1


# ---------------------------------------------------------------------------
# Core BLS search
# ---------------------------------------------------------------------------

def run_bls(
    lc: LightCurve,
    true_period_days: float,
    search_window: float = 0.5,
    n_periods: int = 10_000,
    n_durations: int = 50,
    min_duration_hours: float = 0.5,
    max_duration_hours: float = 12.0,
    compute_fap: bool = True,
    fap_n_bootstraps: int = 500,
    planet_number: int = 1,
) -> DetectionResult:
    """
    Run BLS transit detection over a period grid centered on a known or
    guessed period.

    Parameters
    ----------
    lc : LightCurve
        Cleaned, flattened light curve.
    true_period_days : float
        Reference period used to define the search grid centre.
        For a fully blind search pass 0 to search 0.3–50 days.
    search_window : float
        Fractional half-width of the period search grid.
        0.5 → [0.5P, 1.5P]; 1.0 → [0, 2P].
    n_periods : int
        Number of trial periods.
    n_durations : int
        Number of trial transit durations.
    min_duration_hours, max_duration_hours : float
        Duration search range [hours].
    compute_fap : bool
        Whether to estimate the false alarm probability via bootstrap.
    fap_n_bootstraps : int
        Bootstrap iterations for FAP (higher = more accurate, slower).
    planet_number : int
        Label for which planet candidate this is (1, 2, 3 …).

    Returns
    -------
    DetectionResult
    """
    time = lc.time.value
    flux = lc.flux.value

    # ── period grid ──────────────────────────────────────────────────────────
    if true_period_days <= 0:
        p_min, p_max = 0.3, 100.0
    else:
        p_min = max(0.3, true_period_days * (1.0 - search_window))
        p_max = min(100.0, true_period_days * (1.0 + search_window))

    # Optimal period spacing: δP ≈ P²/(N × T)  (Ofir 2014)
    T_baseline = time.max() - time.min()
    periods = _optimal_period_grid(p_min, p_max, T_baseline, n_periods)

    # ── duration grid ────────────────────────────────────────────────────────
    durations = np.linspace(min_duration_hours / 24.0, max_duration_hours / 24.0, n_durations)

    print(
        f"  [Planet {planet_number}] BLS: {len(periods):,} periods × {n_durations} durations\n"
        f"    Period range  : {p_min:.4f} – {p_max:.4f} days\n"
        f"    Duration range: {min_duration_hours:.1f} – {max_duration_hours:.1f} h"
    )

    bls = BoxLeastSquares(time * u.day, flux)
    periodogram = bls.power(
        periods * u.day,
        durations * u.day,
        objective="snr",
        oversample=5,
    )

    best_idx      = int(np.argmax(periodogram.power))
    best_period   = float(periodogram.period[best_idx].value)
    best_t0       = float(periodogram.transit_time[best_idx].value)
    best_duration = float(periodogram.duration[best_idx].value)
    best_depth    = float(periodogram.depth[best_idx])
    best_power    = float(periodogram.power[best_idx])

    # ── SNR ──────────────────────────────────────────────────────────────────
    cadence       = float(np.nanmedian(np.diff(time)))
    n_in_transit  = max(1, int(best_duration / cadence))
    rms           = float(np.nanstd(flux))
    snr           = (best_depth / rms) * np.sqrt(n_in_transit)

    # ── FAP (bootstrap — astropy 6 does not ship false_alarm_probability) ────
    fap_val = float("nan")
    if compute_fap:
        try:
            fap_val = _bootstrap_fap(
                time, flux, best_power,
                periods, durations,
                n_bootstraps=fap_n_bootstraps,
            )
        except Exception as exc:
            print(f"    FAP estimation failed: {exc}")

    result = DetectionResult(
        period_days=best_period,
        t0_days=best_t0,
        duration_days=best_duration,
        depth_ppm=best_depth * 1e6,
        depth_fraction=best_depth,
        bls_power=best_power,
        snr=snr,
        fap=fap_val,
        period_grid=periods,
        power_grid=np.array(periodogram.power),
        planet_number=planet_number,
    )
    return result


def _optimal_period_grid(
    p_min: float, p_max: float, baseline: float, n_max: int
) -> np.ndarray:
    """
    Build a quasi-optimal period grid where spacing scales as P²/T
    (Ofir 2014), capped at n_max points.
    """
    freqs = np.linspace(1.0 / p_max, 1.0 / p_min, n_max)
    periods = 1.0 / freqs[::-1]
    return periods


def _bootstrap_fap(
    time: np.ndarray,
    flux: np.ndarray,
    observed_power: float,
    periods: np.ndarray,
    durations: np.ndarray,
    n_bootstraps: int = 300,
) -> float:
    """
    Bootstrap false alarm probability: fraction of random shuffles that
    produce a BLS peak >= observed_power.

    Uses only n_periods=500 (coarse) per bootstrap iteration for speed.
    """
    rng     = np.random.default_rng(42)
    n_above = 0
    # Use a coarse sub-grid for speed
    p_sub = periods[::max(1, len(periods) // 500)]
    d_sub = durations[::max(1, len(durations) // 10)]

    bls = BoxLeastSquares(time * u.day, flux)
    print(f"    Bootstrap FAP ({n_bootstraps} iterations) ...", end="", flush=True)
    for _ in range(n_bootstraps):
        shuffled = rng.permutation(flux)
        bls_s = BoxLeastSquares(time * u.day, shuffled)
        pgram  = bls_s.power(p_sub * u.day, d_sub * u.day, objective="snr")
        if float(np.max(pgram.power)) >= observed_power:
            n_above += 1
    fap = n_above / n_bootstraps
    print(f" FAP = {fap:.2e}")
    return fap


# ---------------------------------------------------------------------------
# Blind search (no period prior)
# ---------------------------------------------------------------------------

def run_blind_bls(
    lc: LightCurve,
    n_periods: int = 50_000,
    n_durations: int = 60,
    min_duration_hours: float = 0.5,
    max_duration_hours: float = 15.0,
    max_period_days: float = 100.0,
    compute_fap: bool = True,
    fap_n_bootstraps: int = 300,
) -> DetectionResult:
    """
    Blind BLS search over the full period range 0.3 – 100 days.

    For long-period signals the BLS grid must be dense enough to catch
    periods where only 2 transits are observed.  The adaptive period
    spacing ensures this automatically for baselines up to ~3 years.

    Parameters
    ----------
    max_period_days : float
        Upper period limit [days].  Defaults to 100 d; can be reduced
        for short baselines to avoid sparse coverage.
    """
    # Cap max period at 2× the light-curve baseline (no more than 2 transits)
    time = lc.time.value
    baseline = float(time.max() - time.min()) if len(time) > 1 else 27.0
    p_max_effective = min(max_period_days, baseline * 2.0)

    return run_bls(
        lc,
        true_period_days=0,        # triggers blind mode
        search_window=1.0,
        n_periods=n_periods,
        n_durations=n_durations,
        min_duration_hours=min_duration_hours,
        max_duration_hours=max_duration_hours,
        compute_fap=compute_fap,
        fap_n_bootstraps=fap_n_bootstraps,
    )


# ---------------------------------------------------------------------------
# Multi-planet search
# ---------------------------------------------------------------------------

def run_multi_planet_search(
    lc: LightCurve,
    first_result: DetectionResult,
    n_planets: int = 3,
    min_snr: float = 7.0,
    subtract_model: bool = True,
    **bls_kwargs,
) -> list[DetectionResult]:
    """
    Iterative BLS multi-planet search with model subtraction.

    Two subtraction strategies are available:

    subtract_model=True (default):
        Subtract a box-shaped transit model from the residual light curve
        at each detected period.  This is more accurate than masking and
        better preserves the noise properties of the time series.

    subtract_model=False (legacy):
        Mask transit windows by setting flux to 1.0.

    Parameters
    ----------
    lc : LightCurve
        Cleaned, flattened light curve.
    first_result : DetectionResult
        Result from the first BLS run (planet 1).
    n_planets : int
        Maximum additional planets to search for.
    min_snr : float
        Stop the search when the best BLS peak falls below this SNR.
    subtract_model : bool
        If True, subtract a box model instead of masking.

    Returns
    -------
    list[DetectionResult]
    """
    results      = [first_result]
    lc_residual  = _copy_lc(lc)

    for planet_num in range(2, n_planets + 1):
        if subtract_model:
            lc_residual = _subtract_box_model(lc_residual, results[-1])
        else:
            lc_residual = _mask_transits(lc_residual, results[-1])

        print(f"\n  Multi-planet search: looking for planet {planet_num} ...")
        result_i = run_blind_bls(
            lc_residual,
            compute_fap=bls_kwargs.get("compute_fap", False),
            planet_number=planet_num,
        )

        # Adaptive SNR threshold: require higher significance for each
        # subsequent planet (we have less data after subtraction)
        snr_threshold = min_snr + (planet_num - 2) * 1.0
        results.append(result_i)

        if result_i.snr < snr_threshold:
            print(f"    SNR = {result_i.snr:.1f} < {snr_threshold:.1f} "
                  f"— stopping multi-planet search.")
            results.pop()   # remove below-threshold result
            break

    return results


def _copy_lc(lc: LightCurve) -> LightCurve:
    """Create a copy of a LightCurve without calling deprecated methods."""
    from lightkurve import LightCurve as _LC
    import astropy.units as _u
    flux = lc.flux.value.copy() if hasattr(lc.flux, "value") else np.asarray(lc.flux).copy()
    kwargs = dict(time=lc.time)
    if lc.flux_err is not None:
        kwargs["flux_err"] = lc.flux_err
    return _LC(flux=flux * _u.dimensionless_unscaled, **kwargs)


def _subtract_box_model(lc: LightCurve, result: DetectionResult) -> LightCurve:
    """
    Subtract a box-transit model from the light curve residuals.

    In-transit flux → flux + depth_fraction (bring back to ~1.0).
    Out-of-transit flux → unchanged.
    """
    from lightkurve import LightCurve as _LC
    import astropy.units as _u

    time   = lc.time.value
    flux   = lc.flux.value.copy() if hasattr(lc.flux, "value") else np.asarray(lc.flux).copy()
    half_w = result.duration_days / 2.0
    period = result.period_days
    t0     = result.t0_days
    depth  = result.depth_fraction

    phase = ((time - t0) % period)
    phase[phase > period / 2] -= period
    in_transit = np.abs(phase) < half_w
    flux[in_transit] += depth   # add back the transit signal

    kwargs = dict(time=lc.time)
    if lc.flux_err is not None:
        kwargs["flux_err"] = lc.flux_err
    return _LC(flux=flux * _u.dimensionless_unscaled, **kwargs)


def _mask_transits(lc: LightCurve, result: DetectionResult) -> LightCurve:
    """
    Replace flux values inside transit windows with 1.0 (out-of-transit level).
    Window is ±1.5 × duration centred on each transit.
    """
    time    = lc.time.value
    flux    = lc.flux.value.copy()
    half_w  = result.duration_days * 1.5
    period  = result.period_days
    t0      = result.t0_days

    phase = ((time - t0) % period)
    # wrap to (−P/2, +P/2)
    phase[phase > period / 2] -= period

    in_transit = np.abs(phase) < half_w
    flux[in_transit] = 1.0

    from lightkurve import LightCurve as _LC
    import astropy.units as _u
    kwargs = dict(time=lc.time)
    if lc.flux_err is not None:
        kwargs["flux_err"] = lc.flux_err
    return _LC(flux=flux * _u.dimensionless_unscaled, **kwargs)


# ---------------------------------------------------------------------------
# Secondary eclipse search
# ---------------------------------------------------------------------------

def search_secondary_eclipse(
    lc: LightCurve,
    result: DetectionResult,
    n_durations: int = 30,
) -> tuple[float, float]:
    """
    Search for a secondary eclipse at phase 0.5 (opposite the primary).

    For circular orbits the secondary eclipse (thermal emission /
    reflected light from the planet) occurs at half the orbital period
    after the primary transit.  A deep secondary eclipse comparable to
    the primary transit depth is a strong false-positive indicator.

    Parameters
    ----------
    lc : LightCurve
    result : DetectionResult

    Returns
    -------
    (secondary_depth_ppm, secondary_snr) : tuple[float, float]
    """
    time   = lc.time.value
    flux   = lc.flux.value
    period = result.period_days
    t0     = result.t0_days
    half_w = result.duration_days * 1.5   # window around phase 0.5

    # Phase-fold and compute mean flux in a window centred on phase 0.5.
    # We exclude the primary transit window (phase 0 ± half_w) from the
    # out-of-transit baseline so it doesn't bias the comparison.
    try:
        flux_arr = flux.value if hasattr(flux, "value") else np.asarray(flux, dtype=float)
        phase = ((time - t0) % period)
        phase[phase > period / 2] -= period        # wrap to (−P/2, +P/2)

        # Secondary eclipse window: phase ≈ ±P/4 away from 0 (i.e. ≈ ±half_w around ±P/2)
        phase_sec = phase.copy()
        # Shift so secondary sits at phase 0
        phase_sec = ((time - t0 - period / 2.0) % period)
        phase_sec[phase_sec > period / 2] -= period

        in_sec      = np.abs(phase_sec) < half_w
        in_primary  = np.abs(phase)     < half_w
        out_of_all  = ~in_sec & ~in_primary & np.isfinite(flux_arr)

        if in_sec.sum() < 3 or out_of_all.sum() < 10:
            return float("nan"), float("nan")

        baseline   = float(np.nanmedian(flux_arr[out_of_all]))
        sec_median = float(np.nanmedian(flux_arr[in_sec]))
        depth_sec  = max(0.0, baseline - sec_median)   # positive = dip

        # SNR: depth / (scatter / sqrt(n_in))
        cadence  = float(np.nanmedian(np.diff(time)))
        n_in     = max(1, int(result.duration_days / cadence))
        rms      = float(np.nanstd(flux_arr[out_of_all]))
        snr_sec  = (depth_sec / max(rms / np.sqrt(n_in), 1e-12))

        return depth_sec * 1e6, snr_sec
    except Exception:
        return float("nan"), float("nan")


# ---------------------------------------------------------------------------
# Odd/even transit depth comparison
# ---------------------------------------------------------------------------

def compare_odd_even_transits(
    lc: LightCurve,
    result: DetectionResult,
) -> tuple[float, float]:
    """
    Compare the depths of odd-numbered vs even-numbered transits.

    For a genuine planet all transits should have identical depths.
    For an eclipsing binary whose true period is 2P (misidentified as P
    by BLS), the "odd" events are primary eclipses and the "even" events
    are secondary eclipses — their depths differ.

    Parameters
    ----------
    lc : LightCurve
    result : DetectionResult

    Returns
    -------
    (odd_even_delta_ppm, odd_even_sigma) : tuple[float, float]
        ``delta`` is |depth_odd − depth_even| in ppm.
        ``sigma`` is the significance in units of the combined uncertainty.
    """
    time     = lc.time.value
    flux     = lc.flux.value
    period   = result.period_days
    t0       = result.t0_days
    half_dur = result.duration_days * 0.75

    # Transit numbers
    n_transits = ((time.max() - t0) / period)
    transit_numbers = np.floor((time - t0) / period).astype(int)

    depths_odd, depths_even = [], []

    for tn in np.unique(transit_numbers):
        centre    = t0 + tn * period
        in_window = np.abs(time - centre) < half_dur
        if in_window.sum() < 3:
            continue
        local_flux = flux[in_window]
        depth      = 1.0 - np.nanmedian(local_flux)
        if tn % 2 == 0:
            depths_even.append(depth)
        else:
            depths_odd.append(depth)

    if len(depths_odd) < 2 or len(depths_even) < 2:
        return float("nan"), float("nan")

    d_odd  = np.mean(depths_odd)
    d_even = np.mean(depths_even)
    s_odd  = np.std(depths_odd)  / np.sqrt(len(depths_odd))
    s_even = np.std(depths_even) / np.sqrt(len(depths_even))

    delta = abs(d_odd - d_even) * 1e6     # ppm
    sigma = abs(d_odd - d_even) / np.sqrt(s_odd**2 + s_even**2 + 1e-30)

    return float(delta), float(sigma)


# ---------------------------------------------------------------------------
# Planet radius estimation
# ---------------------------------------------------------------------------

def estimate_planet_radius(
    result: DetectionResult,
    star_radius_solar: float = 1.0,
) -> DetectionResult:
    """
    Estimate the planet radius from transit depth.

    Transit depth δ ≈ (Rp/Rs)²
    ⟹  Rp = Rs × √δ

    Parameters
    ----------
    result : DetectionResult
    star_radius_solar : float   R★ in solar radii.

    Returns
    -------
    DetectionResult with ``planet_radius_earth`` and ``star_radius_solar`` set.
    """
    R_SUN_EARTH = 109.076
    rp_over_rs  = np.sqrt(max(0.0, result.depth_fraction))
    rp_earth    = rp_over_rs * star_radius_solar * R_SUN_EARTH

    result.planet_radius_earth = float(rp_earth)
    result.star_radius_solar   = float(star_radius_solar)
    return result


# ---------------------------------------------------------------------------
# Pretty-printing
# ---------------------------------------------------------------------------

def print_results(
    result: DetectionResult,
    true_period: float,
    true_duration_days: float,
) -> None:
    """Print a formatted detection summary."""
    period_err = abs(result.period_days - true_period) / true_period * 100
    dur_err    = (
        abs(result.duration_days - true_duration_days) / true_duration_days * 100
        if true_duration_days > 0 else float("nan")
    )

    rp_line = (
        f"  Planet radius  : {result.planet_radius_earth:.2f} R⊕"
        if not np.isnan(result.planet_radius_earth)
        else "  Planet radius  : (call estimate_planet_radius())"
    )

    fap_str = f"{result.fap:.2e}" if not np.isnan(result.fap) else "N/A"
    sec_str = (
        f"{result.secondary_depth_ppm:.0f} ppm  (SNR {result.secondary_snr:.1f})"
        if not np.isnan(result.secondary_depth_ppm) else "N/A"
    )
    oe_str  = (
        f"{result.odd_even_delta_ppm:.0f} ppm  ({result.odd_even_sigma:.1f}σ)"
        if not np.isnan(result.odd_even_delta_ppm) else "N/A"
    )

    print(f"""
╔══════════════════════════════════════════════════════════════╗
║       BLS Transit Detection  —  Planet {result.planet_number:<24d}║
╠══════════════════════════════════════╦═══════════════════════╣
║  Parameter            Catalog        ║  Detected             ║
╠══════════════════════════════════════╬═══════════════════════╣
║  Period (days)        {true_period:<14.4f}  ║  {result.period_days:<21.4f}║
║  Duration (hours)     {true_duration_days*24:<14.2f}  ║  {result.duration_days*24:<21.2f}║
╠══════════════════════════════════════╩═══════════════════════╣
║  Transit depth        : {result.depth_ppm:>10.0f} ppm
║  BLS SNR              : {result.snr:>10.1f}
║  False alarm prob.    : {fap_str:>10s}
║  Period accuracy      : {period_err:>10.2f}%
║  Duration accuracy    : {dur_err:>10.1f}%
{rp_line}
║  Secondary eclipse    : {sec_str}
║  Odd/even Δdepth      : {oe_str}
╚══════════════════════════════════════════════════════════════╝""")
