"""
plotting.py
-----------
All matplotlib visualisations for the exoplanet transit detection pipeline.

Figures are saved to ``{repo_root}/plots/`` and shown interactively when
``plt.show()`` is called (works in Jupyter / Colab with %matplotlib inline).

Plot catalogue
--------------
  01  plot_raw_vs_clean        Raw / trend / flattened (3-panel)
  02  plot_periodogram         BLS power spectrum
  03  plot_phase_fold          Phase-folded transit (full + zoom)
  04  plot_fitted_transit      Phase-fold + batman model overlay
  05  plot_vetting_summary     Odd/even & secondary eclipse panels
  06  plot_summary_dashboard   4-panel publication-style dashboard
  07  plot_multi_planet        One panel per detected planet candidate
  08  plot_mcmc_corner         MCMC posterior corner plot (optional)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import astropy.units as u
from lightkurve import LightCurve

from detection import DetectionResult

try:
    from fitting import FitResult, evaluate_model
    _FITTING_AVAILABLE = True
except ImportError:
    _FITTING_AVAILABLE = False

try:
    import corner
    _CORNER_AVAILABLE = True
except ImportError:
    _CORNER_AVAILABLE = False


PLOTS_DIR = Path(__file__).parent.parent / "plots"
PLOTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Global style (GitHub dark-mode palette)
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "figure.facecolor":  "#0d1117",
    "axes.facecolor":    "#0d1117",
    "axes.edgecolor":    "#30363d",
    "axes.labelcolor":   "#c9d1d9",
    "xtick.color":       "#8b949e",
    "ytick.color":       "#8b949e",
    "text.color":        "#c9d1d9",
    "grid.color":        "#21262d",
    "grid.linewidth":    0.6,
    "legend.framealpha": 0.3,
    "legend.edgecolor":  "#30363d",
    "font.family":       "monospace",
    "font.size":         10,
})

BLUE   = "#58a6ff"
ORANGE = "#f0883e"
GREEN  = "#3fb950"
RED    = "#f85149"
PURPLE = "#d2a8ff"
GRAY   = "#8b949e"
WHITE  = "#e6edf3"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _save(fig: plt.Figure, name: str) -> Path:
    path = PLOTS_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"  Saved → {path}")
    return path


def _phase_fold(lc: LightCurve, period: float, t0: float):
    """Return (lc_folded, lc_binned) as lightkurve objects."""
    lc_folded = lc.fold(period=period, epoch_time=t0)
    lc_binned = lc_folded.bin(time_bin_size=0.005 * u.day)
    return lc_folded, lc_binned


# ---------------------------------------------------------------------------
# 01 – Raw vs clean
# ---------------------------------------------------------------------------

def plot_raw_vs_clean(
    lc_raw: LightCurve,
    lc_flat: LightCurve,
    trend: LightCurve,
    toi_id: str,
) -> None:
    """Three-panel: raw PDCSAP flux / trend overlay / flattened."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    fig.suptitle(
        f"TOI-{toi_id}  |  Light Curve Reduction",
        fontsize=13, color=WHITE, y=0.99,
    )

    t = lc_raw.time.value

    axes[0].scatter(t, lc_raw.flux.value, s=0.7, alpha=0.5, color=BLUE, rasterized=True)
    axes[0].set_ylabel("Norm. flux")
    axes[0].set_title("Raw PDCSAP / SAP flux", fontsize=10)
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(t, lc_raw.flux.value, s=0.7, alpha=0.25, color=GRAY, rasterized=True)
    axes[1].plot(trend.time.value, trend.flux.value, color=ORANGE, lw=1.2,
                 label="Detrend model")
    axes[1].set_ylabel("Norm. flux")
    axes[1].set_title("Stellar variability trend", fontsize=10)
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    axes[2].scatter(lc_flat.time.value, lc_flat.flux.value, s=0.7, alpha=0.5,
                    color=GREEN, rasterized=True)
    axes[2].axhline(1.0, color=GRAY, lw=0.8, ls="--", alpha=0.6)
    axes[2].set_ylabel("Norm. flux")
    axes[2].set_xlabel("Time (BTJD days)")
    axes[2].set_title("Flattened — ready for BLS", fontsize=10)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    _save(fig, f"01_lightcurve_{toi_id.replace('.', '_')}.png")
    plt.show()


# ---------------------------------------------------------------------------
# 02 – BLS periodogram
# ---------------------------------------------------------------------------

def plot_periodogram(
    result: DetectionResult,
    true_period: float,
    toi_id: str,
) -> None:
    """BLS power spectrum with detected & catalog periods marked."""
    fig, ax = plt.subplots(figsize=(13, 4))
    fig.suptitle(f"TOI-{toi_id}  |  BLS Periodogram", fontsize=13, color=WHITE)

    ax.plot(result.period_grid, result.power_grid, lw=0.7, color=BLUE, alpha=0.85)
    ax.axvline(result.period_days, color=RED, lw=1.8, ls="--",
               label=f"Detected  {result.period_days:.4f} d")
    ax.axvline(true_period, color=GREEN, lw=1.4, ls=":",
               label=f"Catalog   {true_period:.4f} d")

    # Harmonics
    for mult, label in [(0.5, "½×"), (2.0, "2×"), (3.0, "3×")]:
        hp = result.period_days * mult
        if result.period_grid[0] <= hp <= result.period_grid[-1]:
            ax.axvline(hp, color=ORANGE, lw=0.9, ls=":", alpha=0.5, label=f"{label} harmonic")

    fap_str = f"  FAP={result.fap:.2e}" if not np.isnan(result.fap) else ""
    snr_str = f"SNR={result.snr:.1f}{fap_str}"
    ax.text(0.02, 0.95, snr_str, transform=ax.transAxes,
            fontsize=9, color=WHITE, va="top")

    ax.set_xlabel("Period (days)")
    ax.set_ylabel("BLS SNR power")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, f"02_periodogram_{toi_id.replace('.', '_')}.png")
    plt.show()


# ---------------------------------------------------------------------------
# 03 – Phase-folded transit
# ---------------------------------------------------------------------------

def plot_phase_fold(
    lc_flat: LightCurve,
    result: DetectionResult,
    toi_id: str,
    zoom_factor: float = 5.0,
) -> None:
    """Phase-fold + bin the light curve and show transit shape."""
    lc_folded, lc_binned = _phase_fold(lc_flat, result.period_days, result.t0_days)
    half_w = result.duration_days * zoom_factor

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f"TOI-{toi_id}  |  Phase-Folded  P={result.period_days:.4f} d  "
        f"depth={result.depth_ppm:.0f} ppm  SNR={result.snr:.1f}",
        fontsize=12, color=WHITE,
    )

    for ax, title, xlim in [
        (ax1, "Full orbit", (-result.period_days / 2, result.period_days / 2)),
        (ax2, f"Transit zoom ({zoom_factor:.0f}× duration)", (-half_w, half_w)),
    ]:
        ax.scatter(lc_folded.time.value, lc_folded.flux.value,
                   s=0.7, alpha=0.2, color=BLUE, rasterized=True)
        ax.plot(lc_binned.time.value, lc_binned.flux.value,
                color=ORANGE, lw=2.0, label="Binned")
        ax.axhline(1.0, color=GRAY, lw=0.8, ls="--", alpha=0.5)
        ax.axvline(0.0, color=RED, lw=0.8, ls=":", alpha=0.5, label="t₀")
        ax.set_xlim(xlim)
        ax.set_xlabel("Phase (days)")
        ax.set_ylabel("Normalized flux")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    _save(fig, f"03_phase_fold_{toi_id.replace('.', '_')}.png")
    plt.show()


# ---------------------------------------------------------------------------
# 04 – Fitted transit model overlay
# ---------------------------------------------------------------------------

def plot_fitted_transit(
    lc_flat: LightCurve,
    result: DetectionResult,
    fit,               # FitResult — typed loosely to avoid import cycle
    toi_id: str,
    zoom_factor: float = 6.0,
) -> None:
    """Phase-fold the data and overlay the batman best-fit model."""
    lc_folded, lc_binned = _phase_fold(lc_flat, result.period_days, result.t0_days)
    half_w = result.duration_days * zoom_factor

    # Evaluate model on a fine phase grid (phase_space=True → t0=0)
    t_model    = np.linspace(-half_w, half_w, 2000)
    flux_model = evaluate_model(t_model, fit, phase_space=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    title = (
        f"TOI-{toi_id}  |  Batman Transit Fit  "
        f"Rp={fit.rp_earth:.2f} R⊕  χ²r={fit.chi2_reduced:.2f}"
    )
    fig.suptitle(title, fontsize=12, color=WHITE)

    for ax, xlim, title_ax in [
        (ax1, (-result.period_days / 2, result.period_days / 2), "Full orbit"),
        (ax2, (-half_w, half_w), "Transit zoom + model"),
    ]:
        ax.scatter(lc_folded.time.value, lc_folded.flux.value,
                   s=0.7, alpha=0.2, color=BLUE, rasterized=True, label="Data")
        ax.plot(lc_binned.time.value, lc_binned.flux.value,
                color=ORANGE, lw=2.0, label="Binned data")
        ax.plot(t_model, flux_model, color=RED, lw=2.0, ls="-", label="Batman model",
                zorder=5)
        ax.axhline(1.0, color=GRAY, lw=0.8, ls="--", alpha=0.5)
        ax.set_xlim(xlim)
        ax.set_xlabel("Phase (days)")
        ax.set_ylabel("Normalized flux")
        ax.set_title(title_ax, fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    _save(fig, f"04_model_fit_{toi_id.replace('.', '_')}.png")
    plt.show()


# ---------------------------------------------------------------------------
# 05 – Vetting summary (odd/even + secondary)
# ---------------------------------------------------------------------------

def plot_vetting_summary(
    lc_flat: LightCurve,
    result: DetectionResult,
    toi_id: str,
) -> None:
    """
    Two-panel plot for false-positive vetting.

    Left  – Odd vs even transit phase-folds overlaid.
    Right – Phase-fold shifted to phase 0.5 to highlight secondary eclipse.
    """
    period = result.period_days
    t0     = result.t0_days
    time   = lc_flat.time.value
    flux   = lc_flat.flux.value

    # ── split odd / even transits ────────────────────────────────────────────
    phase = ((time - t0) % period)
    phase[phase > period / 2] -= period
    transit_num = np.floor((time - t0) / period).astype(int)

    half_w = result.duration_days * 4.0
    mask   = np.abs(phase) < half_w

    t_win   = phase[mask]
    f_win   = flux[mask]
    tn_win  = transit_num[mask]

    odd_mask  = tn_win % 2 != 0
    even_mask = tn_win % 2 == 0

    # ── secondary eclipse at phase 0.5 ───────────────────────────────────────
    phase_sec = ((time - t0 - period / 2.0) % period)
    phase_sec[phase_sec > period / 2] -= period
    mask_sec  = np.abs(phase_sec) < half_w

    fig, (ax_oe, ax_sec) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"TOI-{toi_id}  |  False-Positive Vetting", fontsize=13, color=WHITE)

    # Odd/even panel
    ax_oe.scatter(t_win[odd_mask],  f_win[odd_mask],  s=4, alpha=0.5,
                  color=BLUE, label="Odd transits")
    ax_oe.scatter(t_win[even_mask], f_win[even_mask], s=4, alpha=0.5,
                  color=ORANGE, label="Even transits")
    ax_oe.axhline(1.0, color=GRAY, lw=0.8, ls="--", alpha=0.5)
    ax_oe.axvline(0.0, color=RED, lw=0.8, ls=":", alpha=0.4)
    ax_oe.set_xlim(-half_w, half_w)
    ax_oe.set_xlabel("Phase (days)")
    ax_oe.set_ylabel("Normalized flux")
    ax_oe.set_title("Odd vs even transits", fontsize=10)
    ax_oe.legend(fontsize=9)
    ax_oe.grid(True, alpha=0.3)

    # Add delta annotation
    oe_delta = result.odd_even_delta_ppm
    oe_sigma = result.odd_even_sigma
    if not np.isnan(oe_sigma):
        color = RED if oe_sigma > 3 else GREEN
        ax_oe.text(0.03, 0.05,
                   f"Δdepth = {oe_delta:.0f} ppm  ({oe_sigma:.1f}σ)",
                   transform=ax_oe.transAxes, color=color, fontsize=9)

    # Secondary eclipse panel
    ax_sec.scatter(phase_sec[mask_sec], flux[mask_sec], s=4, alpha=0.5,
                   color=PURPLE, rasterized=True)
    ax_sec.axhline(1.0, color=GRAY, lw=0.8, ls="--", alpha=0.5)
    ax_sec.axvline(0.0, color=ORANGE, lw=1.2, ls=":", alpha=0.6,
                   label="Secondary at phase 0.5")
    ax_sec.set_xlim(-half_w, half_w)
    ax_sec.set_xlabel("Phase from secondary (days)")
    ax_sec.set_ylabel("Normalized flux")
    ax_sec.set_title("Secondary eclipse search", fontsize=10)
    ax_sec.legend(fontsize=9)
    ax_sec.grid(True, alpha=0.3)

    sec_d = result.secondary_depth_ppm
    sec_s = result.secondary_snr
    if not np.isnan(sec_d):
        color = RED if (sec_d > 0.1 * result.depth_ppm and sec_s > 3) else GREEN
        ax_sec.text(0.03, 0.05,
                    f"Secondary = {sec_d:.0f} ppm  SNR={sec_s:.1f}",
                    transform=ax_sec.transAxes, color=color, fontsize=9)

    plt.tight_layout()
    _save(fig, f"05_vetting_{toi_id.replace('.', '_')}.png")
    plt.show()


# ---------------------------------------------------------------------------
# 06 – Summary dashboard (publication style)
# ---------------------------------------------------------------------------

def plot_summary_dashboard(
    lc_flat: LightCurve,
    result: DetectionResult,
    true_period: float,
    true_duration_days: float,
    toi_id: str,
    fit=None,
) -> None:
    """4-panel dashboard: periodogram + light curve + phase-fold + zoom."""
    lc_folded, lc_binned = _phase_fold(lc_flat, result.period_days, result.t0_days)

    fig = plt.figure(figsize=(16, 10))
    fig.patch.set_facecolor("#0d1117")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.28)

    # ── Panel A: periodogram ──────────────────────────────────────────────────
    ax_pg = fig.add_subplot(gs[0, :])
    ax_pg.plot(result.period_grid, result.power_grid, lw=0.7, color=BLUE, alpha=0.9)
    ax_pg.axvline(result.period_days, color=RED, lw=2, ls="--",
                  label=f"Detected  {result.period_days:.4f} d")
    ax_pg.axvline(true_period, color=GREEN, lw=1.5, ls=":",
                  label=f"Catalog   {true_period:.4f} d")
    fap_str = f"  FAP={result.fap:.2e}" if not np.isnan(result.fap) else ""
    ax_pg.set_title(f"BLS Periodogram  SNR={result.snr:.1f}{fap_str}", fontsize=11)
    ax_pg.set_xlabel("Period (days)")
    ax_pg.set_ylabel("BLS SNR power")
    ax_pg.legend(fontsize=9)
    ax_pg.grid(True, alpha=0.3)

    # ── Panel B: full phase-fold ──────────────────────────────────────────────
    ax_full = fig.add_subplot(gs[1, 0])
    ax_full.scatter(lc_folded.time.value, lc_folded.flux.value,
                    s=0.7, alpha=0.2, color=BLUE, rasterized=True)
    ax_full.plot(lc_binned.time.value, lc_binned.flux.value, color=ORANGE, lw=2)
    ax_full.axhline(1.0, color=GRAY, lw=0.8, ls="--", alpha=0.5)
    ax_full.set_xlim(-result.period_days / 2, result.period_days / 2)
    ax_full.set_xlabel("Phase (days)")
    ax_full.set_ylabel("Normalized flux")
    ax_full.set_title("Full orbit (phase-folded)", fontsize=11)
    ax_full.grid(True, alpha=0.3)

    # ── Panel C: transit zoom (+ optional model) ──────────────────────────────
    ax_zoom = fig.add_subplot(gs[1, 1])
    half_w = result.duration_days * 4.0
    ax_zoom.scatter(lc_folded.time.value, lc_folded.flux.value,
                    s=1.2, alpha=0.25, color=BLUE, rasterized=True)
    ax_zoom.plot(lc_binned.time.value, lc_binned.flux.value,
                 color=ORANGE, lw=2.5, label="Binned data")
    ax_zoom.axhline(1.0, color=GRAY, lw=0.8, ls="--", alpha=0.5)
    ax_zoom.axvline(0.0, color=RED, lw=0.8, ls=":", alpha=0.5)

    if fit is not None and _FITTING_AVAILABLE:
        t_model    = np.linspace(-half_w, half_w, 2000)
        flux_model = evaluate_model(t_model, fit, phase_space=True)
        ax_zoom.plot(t_model, flux_model, color=RED, lw=2.0,
                     ls="-", label="Batman model", zorder=5)

    # Depth arrow
    mid_flux = 1.0 - result.depth_fraction
    ax_zoom.annotate(
        "", xy=(0, mid_flux), xytext=(0, 1.0),
        arrowprops=dict(arrowstyle="<->", color=RED, lw=1.4),
    )
    ax_zoom.text(half_w * 0.1, (1.0 + mid_flux) / 2,
                 f"{result.depth_ppm:.0f} ppm", color=RED, fontsize=9, va="center")

    ax_zoom.set_xlim(-half_w, half_w)
    ax_zoom.set_xlabel("Phase (days)")
    ax_zoom.set_ylabel("Normalized flux")
    ax_zoom.set_title("Transit zoom", fontsize=11)
    ax_zoom.legend(fontsize=9)
    ax_zoom.grid(True, alpha=0.3)

    # ── Super-title ───────────────────────────────────────────────────────────
    period_err = abs(result.period_days - true_period) / true_period * 100
    rp_str = (f"{result.planet_radius_earth:.2f} R⊕"
              if not np.isnan(result.planet_radius_earth) else "N/A")
    if fit is not None:
        rp_str = f"{fit.rp_earth:.2f} R⊕ (batman fit)"

    fig.suptitle(
        f"Exoplanet Transit Detection  ·  TOI-{toi_id}\n"
        f"P = {result.period_days:.4f} d  |  depth = {result.depth_ppm:.0f} ppm  "
        f"|  SNR = {result.snr:.1f}  |  Rp ≈ {rp_str}  |  ΔP = {period_err:.2f}%",
        fontsize=12, color=WHITE, y=1.01,
    )

    _save(fig, f"06_dashboard_{toi_id.replace('.', '_')}.png")
    plt.show()


# ---------------------------------------------------------------------------
# 07 – Multi-planet overview
# ---------------------------------------------------------------------------

def plot_multi_planet(
    lc_flat: LightCurve,
    results: list[DetectionResult],
    toi_id: str,
) -> None:
    """One phase-fold panel per detected planet candidate."""
    n = len(results)
    if n == 0:
        return

    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), squeeze=False)
    fig.suptitle(f"TOI-{toi_id}  |  Multi-Planet Search ({n} candidates)",
                 fontsize=13, color=WHITE, y=1.01)

    colors = [BLUE, GREEN, PURPLE, ORANGE]

    for i, result in enumerate(results):
        ax  = axes[0][i]
        col = colors[i % len(colors)]
        lc_folded, lc_binned = _phase_fold(lc_flat, result.period_days, result.t0_days)
        half_w = result.duration_days * 5.0

        ax.scatter(lc_folded.time.value, lc_folded.flux.value,
                   s=0.8, alpha=0.2, color=col, rasterized=True)
        ax.plot(lc_binned.time.value, lc_binned.flux.value, color=ORANGE, lw=2)
        ax.axhline(1.0, color=GRAY, lw=0.8, ls="--", alpha=0.5)
        ax.axvline(0.0, color=RED, lw=0.8, ls=":", alpha=0.5)
        ax.set_xlim(-half_w, half_w)
        ax.set_xlabel("Phase (days)")
        ax.set_ylabel("Normalized flux")
        ax.set_title(
            f"Planet {result.planet_number}: P={result.period_days:.4f} d  "
            f"SNR={result.snr:.1f}",
            fontsize=10,
        )
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    _save(fig, f"07_multiplanet_{toi_id.replace('.', '_')}.png")
    plt.show()


# ---------------------------------------------------------------------------
# 08 – MCMC corner plot
# ---------------------------------------------------------------------------

def plot_mcmc_corner(fit, toi_id: str) -> None:
    """Corner plot of the emcee MCMC posterior (requires corner package)."""
    if not _CORNER_AVAILABLE:
        print("  corner package not installed.  pip install corner")
        return
    if fit.mcmc_samples is None:
        print("  No MCMC samples found — run fit_transit_model with run_mcmc=True.")
        return

    labels = ["t₀ (days)", "Rp/Rs", "a/Rs", "inc (°)"]
    fig = corner.corner(
        fit.mcmc_samples,
        labels=labels,
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True,
        title_kwargs={"fontsize": 10},
        color=BLUE,
    )
    fig.suptitle(f"TOI-{toi_id}  |  MCMC Posterior", fontsize=13, color=WHITE)
    _save(fig, f"08_mcmc_corner_{toi_id.replace('.', '_')}.png")
    plt.show()
