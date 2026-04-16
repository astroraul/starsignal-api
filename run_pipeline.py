"""
Headless pipeline runner for TOI-4470.01.
Catalog parameters are hardcoded to avoid network dependency.
lightkurve uses its local MAST cache when available.
"""
import matplotlib
matplotlib.use("Agg")

import sys, json, warnings, numpy as np
from pathlib import Path
warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent / "src"))

from lightcurve import download_lightcurve, clean_lightcurve
from detection  import run_bls, estimate_planet_radius, print_results
from fitting    import fit_transit_model, print_fit_results
from vetting    import vet_candidate, print_vetting_report
from plotting   import (plot_raw_vs_clean, plot_periodogram, plot_phase_fold,
                         plot_fitted_transit, plot_vetting_summary,
                         plot_summary_dashboard)

# ── Hardcoded TOI-4470.01 parameters (from NASA Exoplanet Archive) ───────────
TOI_ID        = "4470.01"
TIC_ID        = 256364928
TRUE_PERIOD   = 2.2185748    # days
TRUE_DURATION = 1.8234 / 24  # days  (1.8234 h)
TRUE_DEPTH    = 25854.2      # ppm
STAR_RADIUS   = 0.776484     # R_sun
STAR_TEFF     = 5023.0       # K

print("\n╔══════════════════════════════════════════════╗")
print("║  TOI-4470.01  Full Pipeline  (headless)     ║")
print("╚══════════════════════════════════════════════╝\n")
print(f"  Using hardcoded catalog params for TOI-{TOI_ID}")
print(f"  P={TRUE_PERIOD:.6f} d  depth={TRUE_DEPTH:.0f} ppm  R*={STAR_RADIUS:.3f} Rsun\n")

# ── Download light curve ─────────────────────────────────────────────────────
print(f"▶ 1/6  Downloading TIC {TIC_ID}  (uses cache if available)")
lc_raw = download_lightcurve(TIC_ID)

# ── Detrend ─────────────────────────────────────────────────────────────────
print("\n▶ 2/6  Cleaning & detrending (Wotan biweight)")
lc_flat, trend = clean_lightcurve(lc_raw, transit_duration_days=TRUE_DURATION)

# ── Plot 01 ──────────────────────────────────────────────────────────────────
print("\n▶ 3/6  Plot 01 — raw vs clean")
plot_raw_vs_clean(lc_raw, lc_flat, trend, toi_id=TOI_ID)

# ── BLS detection ────────────────────────────────────────────────────────────
print("\n▶ 4/6  BLS transit detection")
result = run_bls(lc_flat, true_period_days=TRUE_PERIOD, compute_fap=True,
                 fap_n_bootstraps=300)
result = estimate_planet_radius(result, star_radius_solar=STAR_RADIUS)
print_results(result, true_period=TRUE_PERIOD, true_duration_days=TRUE_DURATION)

plot_periodogram(result, true_period=TRUE_PERIOD, toi_id=TOI_ID)
plot_phase_fold(result=result, lc_flat=lc_flat, toi_id=TOI_ID)

# ── Batman fit ───────────────────────────────────────────────────────────────
print("\n▶ 5/6  Batman Mandel-Agol model fit")
fit = fit_transit_model(lc_flat, result,
                        star_radius_solar=STAR_RADIUS,
                        star_teff=STAR_TEFF,
                        run_mcmc=False)
print_fit_results(fit)
plot_fitted_transit(lc_flat, result, fit, toi_id=TOI_ID)

# ── Vetting + dashboard ───────────────────────────────────────────────────────
print("\n▶ 6/6  Vetting + summary dashboard")
report = vet_candidate(lc_flat, result,
                       fit_a_over_rs=fit.a_over_rs,
                       fit_impact_param=fit.impact_param)
print_vetting_report(report)
plot_vetting_summary(lc_flat, result, toi_id=TOI_ID)
plot_summary_dashboard(lc_flat, result, TRUE_PERIOD, TRUE_DURATION,
                       toi_id=TOI_ID, fit=fit)

print("\n✓  All plots saved to ./plots/")

# ── Save numbers for paper ────────────────────────────────────────────────────
numbers = dict(
    toi=TOI_ID, tic_id=TIC_ID,
    period_catalog=TRUE_PERIOD,
    period_detected=result.period_days,
    depth_ppm=result.depth_ppm,
    duration_h=result.duration_days * 24,
    snr=result.snr,
    fap=result.fap,
    rp_bls=result.planet_radius_earth,
    rp_batman=fit.rp_earth,
    rp_over_rs=fit.rp_over_rs,
    a_over_rs=fit.a_over_rs,
    inclination=fit.inclination_deg,
    impact_param=fit.impact_param,
    chi2_red=fit.chi2_reduced,
    star_radius=STAR_RADIUS,
    star_teff=STAR_TEFF,
    vetting=report.disposition,
)
with open("plots/pipeline_numbers.json", "w") as f:
    json.dump(numbers, f, indent=2, default=str)
print("  Numbers → plots/pipeline_numbers.json\n")
