"""
run_discovery.py
----------------
Runs the full exoplanet detection pipeline on three unconfirmed TESS
planet candidates and saves all plots + a JSON summary for the paper.

Targets (all PC / unconfirmed as of 2026):
  TOI-4597.01  TIC 68573534   F-dwarf T=7.8  P=4.67d  hot Jupiter
  TOI-7475.01  TIC 376866659  F-dwarf T=8.1  P=3.25d  hot Jupiter
  TOI-1059.01  TIC 380783252  K-dwarf T=9.8  P=9.45d  warm Jupiter
"""
import matplotlib
matplotlib.use("Agg")

import sys, json, warnings, math, numpy as np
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
from catalog    import compute_a_over_rs, compute_equilibrium_temperature, compute_insolation

# ── Target definitions ────────────────────────────────────────────────────────
TARGETS = [
    dict(
        toi_id      = "4597.01",
        tic_id      = 68573534,
        period      = 4.666379,   # days
        duration    = 2.526 / 24, # days
        depth_ppm   = 6900.0,
        star_radius = 1.57,       # R_sun
        star_teff   = 7712.0,     # K
        star_tmag   = 7.824,
        star_logg   = 4.0,
        label       = "Hot Jupiter around bright F-star",
    ),
    dict(
        toi_id      = "7475.01",
        tic_id      = 376866659,
        period      = 3.252762,
        duration    = 4.470528 / 24,
        depth_ppm   = 5247.343334,
        star_radius = 1.72569,
        star_teff   = 6389.29,
        star_tmag   = 8.145,
        star_logg   = 4.1,
        label       = "Hot Jupiter around F-dwarf",
    ),
    dict(
        toi_id      = "1059.01",
        tic_id      = 380783252,
        period      = 9.449651,
        duration    = 2.021 / 24,
        depth_ppm   = 19750.0,
        star_radius = 0.94,
        star_teff   = 5509.0,
        star_tmag   = 9.783,
        star_logg   = 4.5,
        label       = "Warm Jupiter around K-dwarf",
    ),
]

results_all = []

for cfg in TARGETS:
    toi  = cfg["toi_id"]
    tid  = cfg["tic_id"]
    P    = cfg["period"]
    dur  = cfg["duration"]
    rs   = cfg["star_radius"]
    teff = cfg["star_teff"]

    print(f"\n{'='*60}")
    print(f"  TOI-{toi}  |  TIC {tid}  |  {cfg['label']}")
    print(f"{'='*60}")

    # ── Download ──────────────────────────────────────────────────────────────
    print(f"\n▶ [1/6] Download  TIC {tid}")
    lc_raw = download_lightcurve(tid)

    # ── Detrend ───────────────────────────────────────────────────────────────
    print(f"\n▶ [2/6] Detrend")
    lc_flat, trend = clean_lightcurve(lc_raw, transit_duration_days=dur, method="auto")

    # ── Plot 01 ───────────────────────────────────────────────────────────────
    plot_raw_vs_clean(lc_raw, lc_flat, trend, toi_id=toi)

    # ── BLS ───────────────────────────────────────────────────────────────────
    print(f"\n▶ [3/6] BLS detection")
    result = run_bls(lc_flat, true_period_days=P, compute_fap=True,
                     fap_n_bootstraps=300)
    result = estimate_planet_radius(result, star_radius_solar=rs)
    print_results(result, true_period=P, true_duration_days=dur)
    plot_periodogram(result, true_period=P, toi_id=toi)
    plot_phase_fold(result=result, lc_flat=lc_flat, toi_id=toi)

    # ── Batman fit ────────────────────────────────────────────────────────────
    print(f"\n▶ [4/6] Batman transit model fit")
    fit = fit_transit_model(lc_flat, result, star_radius_solar=rs,
                            star_teff=teff, run_mcmc=False)
    print_fit_results(fit)
    plot_fitted_transit(lc_flat, result, fit, toi_id=toi)

    # ── Vetting ───────────────────────────────────────────────────────────────
    print(f"\n▶ [5/6] False-positive vetting")
    report = vet_candidate(lc_flat, result,
                           fit_a_over_rs=fit.a_over_rs,
                           fit_impact_param=fit.impact_param)
    print_vetting_report(report)
    plot_vetting_summary(lc_flat, result, toi_id=toi)

    # ── Dashboard ─────────────────────────────────────────────────────────────
    print(f"\n▶ [6/6] Summary dashboard")
    plot_summary_dashboard(lc_flat, result, P, dur, toi_id=toi, fit=fit)

    # ── Physical parameters ───────────────────────────────────────────────────
    a_rs = compute_a_over_rs(P, rs)
    teq  = compute_equilibrium_temperature(teff, a_rs)
    insol = compute_insolation(teff, rs, a_rs)
    rp_catalog = np.sqrt(cfg["depth_ppm"] / 1e6) * rs * 109.076

    rec = dict(
        toi_id          = toi,
        tic_id          = tid,
        label           = cfg["label"],
        star_tmag       = cfg["star_tmag"],
        star_radius     = rs,
        star_teff       = teff,
        star_logg       = cfg["star_logg"],
        period_catalog  = P,
        period_detected = result.period_days,
        period_accuracy = abs(result.period_days - P) / P * 100,
        depth_catalog   = cfg["depth_ppm"],
        depth_bls       = result.depth_ppm,
        duration_h      = result.duration_days * 24,
        snr             = result.snr,
        fap             = result.fap,
        rp_catalog      = rp_catalog,
        rp_bls          = result.planet_radius_earth,
        rp_batman       = fit.rp_earth,
        rp_over_rs      = fit.rp_over_rs,
        a_over_rs       = fit.a_over_rs,
        inclination     = fit.inclination_deg,
        impact_param    = fit.impact_param,
        chi2_red        = fit.chi2_reduced,
        a_over_rs_kep   = a_rs,
        teq             = teq,
        insolation      = insol,
        vetting         = report.disposition,
        odd_even_sigma  = report.odd_even_sigma,
        sec_depth_ppm   = report.secondary_depth_ppm,
        sec_snr         = report.secondary_snr,
        dur_ratio       = report.duration_ratio,
    )
    results_all.append(rec)
    print(f"\n  ✓ TOI-{toi} complete  |  disposition: {report.disposition}  |  Rp={fit.rp_earth:.2f} Re")

# ── Save summary JSON ─────────────────────────────────────────────────────────
out_path = Path("plots/discovery_numbers.json")
with open(out_path, "w") as f:
    json.dump(results_all, f, indent=2, default=str)
print(f"\n\n✓ All three targets complete.")
print(f"  Numbers → {out_path}")
print(f"  Plots   → ./plots/")
