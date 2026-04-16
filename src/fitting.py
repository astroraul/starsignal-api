"""
fitting.py
----------
Mandel-Agol transit model fitting using the batman package.

The fit parameters are:
  t0       – mid-transit time (fixed to BLS result as starting point)
  per      – orbital period (fixed to BLS best period)
  rp       – Rp / Rs   (free)
  a        – a / Rs    (free; initialised from Kepler's 3rd law)
  inc      – orbital inclination [deg]  (free)
  u1, u2   – quadratic limb-darkening coefficients (fixed from Teff lookup)

Optimisation is via scipy.optimize.minimize (Nelder-Mead) to find the
maximum-likelihood solution; optional MCMC via emcee samples the full
posterior and returns parameter uncertainties.

References
----------
Kreidberg 2015, PASP 127 1161           (batman package)
Mandel & Agol 2002, ApJ 580 L171        (transit model)
Claret & Bloemen 2011, A&A 529 A75      (limb-darkening tables)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import astropy.units as u
from scipy.optimize import minimize, differential_evolution

try:
    import batman
    _BATMAN_AVAILABLE = True
except ImportError:
    _BATMAN_AVAILABLE = False
    warnings.warn(
        "batman-package not installed.  Install it with: pip install batman-package\n"
        "Transit model fitting will be unavailable.",
        ImportWarning,
        stacklevel=2,
    )

try:
    import emcee
    _EMCEE_AVAILABLE = True
except ImportError:
    _EMCEE_AVAILABLE = False

from lightkurve import LightCurve
from detection import DetectionResult
from catalog import compute_a_over_rs


# ---------------------------------------------------------------------------
# Limb-darkening lookup table (quadratic law, Claret & Bloemen 2011 TESS band)
# Bins: Teff [K] → (u1, u2)
# ---------------------------------------------------------------------------
_LD_TABLE = [
    # (Teff_min, Teff_max, u1, u2)
    (2500,  3500, 0.72, 0.09),
    (3500,  4500, 0.62, 0.13),
    (4500,  5500, 0.46, 0.22),
    (5500,  6200, 0.38, 0.26),
    (6200,  7000, 0.30, 0.25),
    (7000,  9000, 0.22, 0.22),
    (9000, 50000, 0.14, 0.18),
]


def get_limb_darkening(teff: float) -> tuple[float, float]:
    """
    Return quadratic limb-darkening coefficients (u1, u2) for a given T_eff.
    Values are appropriate for the TESS bandpass.
    """
    for tmin, tmax, u1, u2 in _LD_TABLE:
        if tmin <= teff < tmax:
            return u1, u2
    return 0.38, 0.26   # solar default


# ---------------------------------------------------------------------------
# FitResult container
# ---------------------------------------------------------------------------

@dataclass
class FitResult:
    """
    Best-fit transit model parameters.

    Parameters with ``_err`` suffix are 1-σ uncertainties from MCMC
    (NaN if MCMC was not run).
    """
    t0:              float           # mid-transit epoch [days]
    period:          float           # orbital period [days]  (fixed)
    rp_over_rs:      float           # Rp / Rs
    a_over_rs:       float           # a / Rs
    inclination_deg: float           # orbital inclination [deg]
    impact_param:    float           # b = (a/Rs) cos(i)
    u1:              float           # LD coefficient 1
    u2:              float           # LD coefficient 2
    chi2_reduced:    float           # reduced χ²
    rp_earth:        float           # Rp in Earth radii
    star_radius_solar: float

    # MCMC uncertainties (NaN if not run)
    t0_err:          float = float("nan")
    rp_over_rs_err:  float = float("nan")
    a_over_rs_err:   float = float("nan")
    inc_err:         float = float("nan")
    rp_earth_err:    float = float("nan")

    # Full MCMC chain (None if not run)
    mcmc_samples:    Optional[np.ndarray] = field(default=None, repr=False)


# ---------------------------------------------------------------------------
# Public fitting functions
# ---------------------------------------------------------------------------

def fit_transit_model(
    lc_flat: LightCurve,
    result: DetectionResult,
    star_radius_solar: float = 1.0,
    star_teff: float = 5778.0,
    run_mcmc: bool = False,
    mcmc_nwalkers: int = 32,
    mcmc_nsteps: int = 2000,
    mcmc_burnin: int = 500,
) -> FitResult:
    """
    Fit a Mandel-Agol transit model to the phase-folded light curve.

    Parameters
    ----------
    lc_flat : LightCurve
        Cleaned, flattened light curve.
    result : DetectionResult
        BLS detection result (provides period, t0, duration priors).
    star_radius_solar : float
        Stellar radius [R⊙] — needed to convert Rp/Rs to Earth radii.
    star_teff : float
        Stellar effective temperature [K] — used for LD lookup.
    run_mcmc : bool
        If True, run emcee MCMC after MAP optimisation to get uncertainties.
    mcmc_nwalkers, mcmc_nsteps, mcmc_burnin : int
        MCMC configuration.

    Returns
    -------
    FitResult
    """
    if not _BATMAN_AVAILABLE:
        raise ImportError("batman-package is required.  pip install batman-package")

    # ── Phase-fold and bin the light curve ───────────────────────────────────
    # Fitting on a binned phase-fold is far more robust than fitting the full
    # ~400 k-point time series: it avoids sector offset biases, speeds up
    # the optimiser by 100×, and is the standard approach in the literature.
    lc_folded = lc_flat.fold(period=result.period_days, epoch_time=result.t0_days)
    lc_binned = lc_folded.bin(time_bin_size=0.005 * u.day)  # ~7-min bins

    # Work in phase space: time = phase offset from transit centre
    time = np.asarray(lc_binned.time.value, dtype=float)
    flux = np.asarray(lc_binned.flux.value
                      if hasattr(lc_binned.flux, "value")
                      else lc_binned.flux, dtype=float)

    if lc_binned.flux_err is not None:
        ferr_raw = np.asarray(lc_binned.flux_err.value
                              if hasattr(lc_binned.flux_err, "value")
                              else lc_binned.flux_err, dtype=float)
        ferr = np.where(np.isfinite(ferr_raw) & (ferr_raw > 0),
                        ferr_raw, np.nanstd(flux) / 10)
    else:
        ferr = np.full_like(flux, max(np.nanstd(flux) / 10, 1e-5))

    # Remove NaN bins
    good = np.isfinite(flux) & np.isfinite(ferr)
    time, flux, ferr = time[good], flux[good], ferr[good]

    # In phase space t0 = 0 by construction (epoch_time was t0)
    t0_phase = 0.0
    period   = result.period_days

    u1, u2    = get_limb_darkening(star_teff)
    a0        = compute_a_over_rs(period, star_radius_solar)
    # Use catalog depth (not BLS recovered depth) for initial Rp/Rs — BLS
    # depth can be biased low by detrending window effects.
    depth_catalog = result.depth_ppm / 1e6   # fractional
    rp0 = np.sqrt(max(1e-6, depth_catalog))
    # Impact parameter for near-central transit as starting point
    inc0 = float(np.degrees(np.arccos(np.clip(0.3 / a0, 0, 0.99))))

    # Free parameters: [t0_offset, rp, a, inc]
    # Key physical constraint: b = a*cos(i) < 1 - rp  (non-grazing transit)
    # This is enforced inside the likelihood as a hard penalty.
    p0     = np.array([t0_phase, rp0, a0, inc0])
    bounds = [(-result.duration_days * 0.5, result.duration_days * 0.5),
              (0.01,  0.15),
              (2.0,   60.0),
              (80.0,  90.0)]

    print(f"  Fitting batman transit model on {len(flux)}-point phase-fold "
          f"(u1={u1:.2f}, u2={u2:.2f}) ...")
    print(f"  Initial guess: Rp/Rs={rp0:.4f}  a/Rs={a0:.2f}  inc={inc0:.2f}°")

    def neg_log_likelihood(params):
        dt, rp, a, inc = params
        if not (0.01 < rp < 0.15 and 2.0 < a < 60.0 and 80.0 < inc <= 90.0):
            return 1e10
        # Enforce non-grazing: impact param b = a*cos(i) < 1 - rp
        b = a * np.cos(np.radians(inc))
        if b >= 1.0 - rp:          # grazing or no transit
            return 1e10
        model = _batman_model(time, period, dt, rp, a, inc, u1, u2)
        resid = flux - model
        return float(0.5 * np.sum((resid / ferr) ** 2))

    # Grid search: try several (rp, a, inc) starting points to avoid local minima
    best_val  = np.inf
    best_p    = p0.copy()
    for rp_try in [rp0, rp0 * 0.9, rp0 * 1.1]:
        for a_try in [a0 * 0.8, a0, a0 * 1.2]:
            for inc_try in [83.0, 86.0, 88.5]:
                p_try = np.array([0.0, rp_try, a_try, inc_try])
                val   = neg_log_likelihood(p_try)
                if val < best_val:
                    best_val = val
                    best_p   = p_try

    opt = minimize(
        neg_log_likelihood,
        best_p,
        method="Nelder-Mead",
        options={"maxiter": 50_000, "xatol": 1e-9, "fatol": 1e-9,
                 "adaptive": True},
    )

    t0_fit, rp_fit, a_fit, inc_fit = opt.x
    # Clamp to physical range
    rp_fit  = float(np.clip(rp_fit,  0.001, 0.5))
    a_fit   = float(np.clip(a_fit,   1.5,   100.0))
    inc_fit = float(np.clip(inc_fit, 50.0,  90.0))

    model_flux = _batman_model(time, period, t0_fit, rp_fit, a_fit, inc_fit, u1, u2)
    resid      = flux - model_flux
    n_free     = 4
    chi2_red   = float(np.sum((resid / ferr)**2) / max(1, len(flux) - n_free))
    b_fit      = float(a_fit * np.cos(np.radians(inc_fit)))
    rp_earth   = float(rp_fit * star_radius_solar * 109.076)

    # Store t0 in absolute time for external use
    t0_abs   = result.t0_days + t0_fit

    print(
        f"  MAP fit: Rp/Rs={rp_fit:.4f}  a/Rs={a_fit:.2f}  "
        f"inc={inc_fit:.2f}°  b={b_fit:.3f}  χ²_r={chi2_red:.2f}"
    )

    fit = FitResult(
        t0=t0_abs,
        period=result.period_days,
        rp_over_rs=rp_fit,
        a_over_rs=a_fit,
        inclination_deg=inc_fit,
        impact_param=b_fit,
        u1=u1,
        u2=u2,
        chi2_reduced=chi2_red,
        rp_earth=rp_earth,
        star_radius_solar=star_radius_solar,
    )

    if run_mcmc:
        if not _EMCEE_AVAILABLE:
            warnings.warn("emcee not installed.  Skipping MCMC.  pip install emcee")
        else:
            fit = _run_mcmc(fit, time, flux, ferr, result.period_days, u1, u2,
                            star_radius_solar, a0, mcmc_nwalkers, mcmc_nsteps, mcmc_burnin)

    return fit


def evaluate_model(
    time: np.ndarray,
    fit: FitResult,
    phase_space: bool = True,
) -> np.ndarray:
    """
    Return the batman transit model evaluated at *time*.

    Parameters
    ----------
    time : np.ndarray
        Time array.  If ``phase_space=True`` (default) this is phase offset
        in days from transit centre (i.e. t0 = 0).  If ``phase_space=False``
        this is absolute time in days and fit.t0 is used as the epoch.
    fit : FitResult
    phase_space : bool
        If True, set t0 = 0 (time is relative to transit centre).
    """
    if not _BATMAN_AVAILABLE:
        raise ImportError("batman-package is required.")
    t0_use = 0.0 if phase_space else fit.t0
    return _batman_model(
        time,
        fit.period,
        t0_use,
        fit.rp_over_rs,
        fit.a_over_rs,
        fit.inclination_deg,
        fit.u1,
        fit.u2,
    )


def print_fit_results(fit: FitResult) -> None:
    """Pretty-print the transit model fit results."""
    rp_err_str = (
        f" ± {fit.rp_earth_err:.2f}" if not np.isnan(fit.rp_earth_err) else ""
    )
    rp_rs_err_str = (
        f" ± {fit.rp_over_rs_err:.4f}" if not np.isnan(fit.rp_over_rs_err) else ""
    )
    a_err_str = (
        f" ± {fit.a_over_rs_err:.2f}" if not np.isnan(fit.a_over_rs_err) else ""
    )

    print(f"""
╔══════════════════════════════════════════════════════════════╗
║              Batman Mandel-Agol Transit Fit                  ║
╠══════════════════════════════════════════════════════════════╣
║  Rp / Rs          : {fit.rp_over_rs:.5f}{rp_rs_err_str}
║  a / Rs           : {fit.a_over_rs:.3f}{a_err_str}
║  Inclination      : {fit.inclination_deg:.3f}°
║  Impact param  b  : {fit.impact_param:.4f}
║  Mid-transit t0   : {fit.t0:.6f} days
║  LD (u1, u2)      : ({fit.u1:.3f}, {fit.u2:.3f})
║  Reduced χ²       : {fit.chi2_reduced:.3f}
║  Planet radius    : {fit.rp_earth:.3f}{rp_err_str} R⊕
╚══════════════════════════════════════════════════════════════╝""")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _batman_model(
    time: np.ndarray,
    period: float,
    t0: float,
    rp: float,
    a: float,
    inc: float,
    u1: float,
    u2: float,
) -> np.ndarray:
    """Evaluate a circular quadratic-LD transit model at *time*."""
    params = batman.TransitParams()
    params.t0        = t0
    params.per       = period
    params.rp        = rp
    params.a         = a
    params.inc       = inc
    params.ecc       = 0.0
    params.w         = 90.0
    params.limb_dark = "quadratic"
    params.u         = [u1, u2]

    m = batman.TransitModel(params, time, supersample_factor=7, exp_time=0.02083)
    return m.light_curve(params)


def _run_mcmc(
    fit: FitResult,
    time: np.ndarray,
    flux: np.ndarray,
    ferr: np.ndarray,
    period: float,
    u1: float,
    u2: float,
    star_radius_solar: float,
    a0_kepler: float,
    nwalkers: int,
    nsteps: int,
    burnin: int,
) -> FitResult:
    """
    Run emcee MCMC to obtain posterior parameter distributions.

    Priors (Kempton et al. 2018 / standard transit fitting convention):
      t0   : Gaussian(0, 0.1 d) — phase offset from BLS t0
      rp   : Uniform(0.01, 0.15)
      a    : Gaussian(a0_kepler, 0.1 * a0_kepler) — centred on Kepler's 3rd law
      inc  : Uniform(80, 90) deg
      hard rejection: b = a*cos(i) >= 1 - rp (enforce non-grazing)
    """
    print(f"  Running MCMC ({nwalkers} walkers × {nsteps} steps, "
          f"burn-in={burnin}) ...")

    sigma_a = 0.10 * a0_kepler   # 10% Gaussian width on a/Rs

    def log_prior(params):
        t0, rp, a, inc = params
        # Hard bounds
        if not (0.01 < rp < 0.15 and 2.0 < a < 60.0 and 80.0 <= inc <= 90.0):
            return -np.inf
        # Non-grazing constraint
        b = a * np.cos(np.radians(inc))
        if b >= 1.0 - rp:
            return -np.inf
        # Gaussian priors
        lp_t0 = -0.5 * (t0 / 0.1) ** 2
        lp_a  = -0.5 * ((a - a0_kepler) / sigma_a) ** 2
        return lp_t0 + lp_a   # uniform on rp and inc within bounds

    def log_likelihood(params):
        t0, rp, a, inc = params
        model = _batman_model(time, period, t0, rp, a, inc, u1, u2)
        return -0.5 * float(np.sum(((flux - model) / ferr) ** 2))

    def log_prob(params):
        lp = log_prior(params)
        if not np.isfinite(lp):
            return -np.inf
        ll = log_likelihood(params)
        if not np.isfinite(ll):
            return -np.inf
        return lp + ll

    # Initialise walkers from MAP solution.
    # t0 in MCMC is phase-space offset (0 = transit centre).
    # fit.t0 is absolute, but fitting was done in phase space with t0_phase=0;
    # the MAP t0_fit is a small phase-offset that was stored in fit.t0 as
    # t0_abs = result.t0_days + t0_fit.  We want only the offset part.
    t0_phase_map = 0.0   # restart at transit centre; walkers explore ±
    p_map = np.array([t0_phase_map, fit.rp_over_rs, fit.a_over_rs, fit.inclination_deg])

    # Clamp MAP a/Rs and inc to prior bounds before initialising
    p_map[2] = float(np.clip(p_map[2], 2.0 + 1e-3, 60.0 - 1e-3))
    p_map[3] = float(np.clip(p_map[3], 80.0, 89.99))
    # If MAP b >= 1-rp, reset to physical solution using Kepler's law
    b_map = p_map[2] * np.cos(np.radians(p_map[3]))
    if b_map >= 1.0 - p_map[1]:
        p_map[2] = a0_kepler
        p_map[3] = float(np.degrees(np.arccos(np.clip(0.2 / a0_kepler, 0, 0.999))))
        p_map[3] = float(np.clip(p_map[3], 80.0, 89.0))

    ndim = len(p_map)
    scales = np.array([0.01, 1e-3, 0.5, 0.1])   # per-dimension walk scale
    p_init = p_map + scales * np.random.randn(nwalkers, ndim)
    # Force all walkers to satisfy prior on first step
    for i in range(nwalkers):
        for _ in range(200):
            if np.isfinite(log_prior(p_init[i])):
                break
            p_init[i] = p_map + scales * np.random.randn(ndim)
        else:
            p_init[i] = p_map.copy()

    sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sampler.run_mcmc(p_init, nsteps, progress=True)

    # Discard burn-in, flatten
    samples = sampler.get_chain(discard=burnin, flat=True)
    # Drop any degenerate samples
    finite_mask = np.all(np.isfinite(samples), axis=1)
    samples = samples[finite_mask]
    if len(samples) < 100:
        warnings.warn("MCMC: fewer than 100 finite samples after burn-in; "
                      "results may be unreliable.")
    fit.mcmc_samples = samples

    t0_s, rp_s, a_s, inc_s = samples.T
    b_s = a_s * np.cos(np.radians(inc_s))

    fit.t0              = float(np.median(t0_s))    # phase-space offset
    fit.rp_over_rs      = float(np.median(rp_s))
    fit.a_over_rs       = float(np.median(a_s))
    fit.inclination_deg = float(np.median(inc_s))
    fit.impact_param    = float(np.median(b_s))
    fit.rp_earth        = float(np.median(rp_s) * star_radius_solar * 109.076)

    fit.t0_err         = float(np.std(t0_s))
    fit.rp_over_rs_err = float(np.std(rp_s))
    fit.a_over_rs_err  = float(np.std(a_s))
    fit.inc_err        = float(np.std(inc_s))
    fit.rp_earth_err   = float(np.std(rp_s) * star_radius_solar * 109.076)

    b_med = fit.impact_param
    print(
        f"  MCMC: Rp/Rs = {fit.rp_over_rs:.4f} ± {fit.rp_over_rs_err:.4f}  "
        f"a/Rs = {fit.a_over_rs:.2f} ± {fit.a_over_rs_err:.2f}  "
        f"i = {fit.inclination_deg:.2f}°  b = {b_med:.3f}  "
        f"Rp = {fit.rp_earth:.2f} ± {fit.rp_earth_err:.2f} Re"
    )
    return fit


def make_corner_plot(
    fit: FitResult,
    save_path: str,
    toi_label: str = "",
    star_radius_solar: float = 1.0,
) -> None:
    """
    Generate a corner plot of the MCMC posterior.

    Uses the ``corner`` package if available, otherwise falls back to a
    matplotlib scatter-matrix.
    """
    import matplotlib.pyplot as plt

    if fit.mcmc_samples is None:
        warnings.warn("No MCMC samples in FitResult; cannot make corner plot.")
        return

    samples = fit.mcmc_samples          # shape (N, 4)
    t0_s, rp_s, a_s, inc_s = samples.T
    b_s    = a_s * np.cos(np.radians(inc_s))
    rp_re  = rp_s * star_radius_solar * 109.076

    # Build a 5-column sample array: t0, Rp/Rs, a/Rs, inc, Rp[Re]
    data   = np.column_stack([t0_s, rp_s, a_s, inc_s, rp_re])
    labels = [r"$\Delta t_0$ [d]", r"$R_p/R_\star$",
              r"$a/R_\star$", r"$i$ [deg]", r"$R_p\,[R_\oplus]$"]

    try:
        import corner
        fig = corner.corner(
            data, labels=labels,
            quantiles=[0.16, 0.5, 0.84],
            show_titles=True, title_fmt=".4f",
            title_kwargs={"fontsize": 10},
        )
        if toi_label:
            fig.suptitle(f"MCMC Posterior — {toi_label}", fontsize=11, y=1.01)
    except ImportError:
        # Fallback: simple scatter matrix with marginal histograms
        ndim = data.shape[1]
        fig, axes = plt.subplots(ndim, ndim, figsize=(10, 10))
        for i in range(ndim):
            for j in range(ndim):
                ax = axes[i, j]
                if i == j:
                    ax.hist(data[:, i], bins=40, color="steelblue", density=True)
                    ax.set_xlabel(labels[i], fontsize=7)
                elif i > j:
                    ax.scatter(data[:, j], data[:, i], s=0.5, alpha=0.1,
                               color="steelblue", rasterized=True)
                    ax.set_xlabel(labels[j], fontsize=7)
                    ax.set_ylabel(labels[i], fontsize=7)
                else:
                    ax.set_visible(False)
        if toi_label:
            fig.suptitle(f"MCMC Posterior — {toi_label}", fontsize=11)
        fig.tight_layout()

    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Corner plot saved: {save_path}")
