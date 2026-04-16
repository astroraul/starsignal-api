"""
run_kmdwarf_paper.py
--------------------
Pipeline runner for the discovery paper:
"Three Sub-Neptune Planet Candidates in the Temperate Zones of K-dwarf Stars"

Targets (all unconfirmed TOI PCs as of 2026-04):
  1. TIC 22903436  — TOI-7032.01 — K4V, P=17.75d, depth=1203ppm, Teq≈490K
  2. TIC 354518617 — TOI-2540.01 — M0V, P=12.72d, depth=1144ppm, Teq≈483K
  3. TIC 303317324 — TOI-4310.01 — K5V, P=29.57d, depth=1403ppm, Teq≈387K

Saves: plots/kmdwarf_numbers.json  +  6 PNG plots per target
"""

import sys, os, json, warnings
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import numpy as np
warnings.filterwarnings("ignore")

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from lightcurve   import download_lightcurve, clean_lightcurve
from detection    import run_blind_bls, run_multi_planet_search, estimate_planet_radius
from fitting      import fit_transit_model, make_corner_plot
from vetting      import vet_candidate
from novelty_filter import NoveltyFilter
from scoring      import score_candidate, ScoringInput

PLOTS = ROOT / "plots"
PLOTS.mkdir(exist_ok=True)

TARGETS = [
    dict(
        toi_id   = "7032.01",
        tic_id   = 22903436,
        label    = "Temperate sub-Neptune around K4V",
        period   = 17.7456043,
        depth    = 1203.0,
        duration = 2.675,
        ra       = 205.84663,
        dec      = 39.24879,
        tmag     = 8.153,
        st_rad   = 0.72,
        st_teff  = 4526.0,
        st_logg  = 4.6,
        st_mass  = 0.72,
    ),
    dict(
        toi_id   = "2540.01",
        tic_id   = 354518617,
        label    = "Temperate sub-Neptune around M0V",
        period   = 12.7187255,
        depth    = 1144.179,
        duration = 3.158,
        ra       = 82.558548,
        dec      = -42.697946,
        tmag     = 8.273,
        st_rad   = 0.661,
        st_teff  = 4036.0,
        st_logg  = 4.6,
        st_mass  = 0.60,
    ),
    dict(
        toi_id   = "4310.01",
        tic_id   = 303317324,
        label    = "Habitable-zone sub-Neptune around K5V",
        period   = 29.5667355,
        depth    = 1403.339,
        duration = 5.809,
        ra       = 351.90353,
        dec      = -25.50841,
        tmag     = 9.496,
        st_rad   = 0.721,
        st_teff  = 4159.0,
        st_logg  = 4.6,
        st_mass  = 0.65,
    ),
]


def run_one(t: dict, nf: NoveltyFilter) -> dict:
    tic  = t["tic_id"]
    print(f"\n{'='*65}")
    print(f"  TIC {tic}  TOI-{t['toi_id']}  —  {t['label']}")
    print(f"  P={t['period']:.4f} d  depth={t['depth']:.0f} ppm  "
          f"Teff={t['st_teff']:.0f} K  Tmag={t['tmag']:.2f}")
    print(f"{'='*65}")

    # ── Download + clean ───────────────────────────────────────────────────
    lc_raw  = download_lightcurve(tic)
    lc_flat, trend = clean_lightcurve(lc_raw, t["duration"] / 24.0)
    baseline = float(lc_raw.time.value.max() - lc_raw.time.value.min())

    # ── BLS (centered on catalog period) ──────────────────────────────────
    from detection import run_bls
    result = run_bls(
        lc_flat,
        true_period_days      = t["period"],
        search_window         = 0.05,
        n_periods             = 20_000,
        n_durations           = 50,
        min_duration_hours    = 1.0,
        max_duration_hours    = t["duration"] * 2.0,
        compute_fap           = True,
        fap_n_bootstraps      = 300,
    )
    result = estimate_planet_radius(result, t["st_rad"])

    print(f"  BLS: P={result.period_days:.5f} d  SNR={result.snr:.1f}  "
          f"FAP={result.fap:.2e}  depth={result.depth_ppm:.0f} ppm")

    # ── Batman fit + MCMC ─────────────────────────────────────────────────
    fit = fit_transit_model(
        lc_flat, result,
        star_radius_solar = t["st_rad"],
        star_teff         = t["st_teff"],
        run_mcmc          = True,
        mcmc_nwalkers     = 32,
        mcmc_nsteps       = 2000,
        mcmc_burnin       = 500,
    )
    print(f"  Fit (MCMC): Rp/Rs={fit.rp_over_rs:.4f}±{fit.rp_over_rs_err:.4f}  "
          f"a/Rs={fit.a_over_rs:.2f}±{fit.a_over_rs_err:.2f}  "
          f"i={fit.inclination_deg:.2f}°  b={fit.impact_param:.3f}  "
          f"Rp={fit.rp_earth:.2f}±{fit.rp_earth_err:.2f} Re")

    # Save corner plot
    toi_tag = t["toi_id"].replace(".", "_")
    corner_path = str(PLOTS / f"km_04_corner_{toi_tag}.png")
    make_corner_plot(fit, corner_path,
                     toi_label=f"TOI-{t['toi_id']}",
                     star_radius_solar=t["st_rad"])

    # b is physical by construction (MCMC enforces b < 1-rp)
    b_phys = fit.impact_param
    a_phys = fit.a_over_rs

    # ── Vetting ────────────────────────────────────────────────────────────
    report = vet_candidate(
        lc_flat, result,
        fit_a_over_rs    = a_phys,
        fit_impact_param = b_phys,
        star_ra          = t["ra"],
        star_dec         = t["dec"],
        star_tmag        = t["tmag"],
    )
    print(f"  Vetting: {report.disposition}  beta={report.beta_red_noise:.2f}  "
          f"odd/even={report.odd_even_sigma:.2f}sigma  "
          f"sec_snr={report.secondary_snr:.2f}")

    # ── Novelty ────────────────────────────────────────────────────────────
    novelty = nf.check(tic, result.period_days)
    print(f"  Novelty: {novelty.status}")

    # ── Kepler / physical params ───────────────────────────────────────────
    from catalog import compute_a_over_rs, compute_equilibrium_temperature, compute_insolation
    G = 6.674e-11; Msun=1.989e30; Rsun=6.957e8; AU=1.496e11
    ms  = t["st_mass"]
    rs  = t["st_rad"]
    Per = result.period_days
    a_m = (G * ms * Msun * (Per * 86400)**2 / (4 * np.pi**2))**(1/3)
    a_au = a_m / AU
    Teq = float(t["st_teff"] * (rs * Rsun / (2 * a_m))**0.5 * (1 - 0.3)**0.25)
    S   = float((t["st_teff"] / 5778)**4 * (rs)**2 / (a_au)**2)

    R_SUN_EARTH = 109.076
    rp_re_batman = float(fit.rp_over_rs * rs * R_SUN_EARTH)

    # ── Plots ──────────────────────────────────────────────────────────────
    _save_plots(lc_raw, lc_flat, trend, result, fit, t)

    return {
        "toi_id":          t["toi_id"],
        "tic_id":          tic,
        "label":           t["label"],
        "star_tmag":       t["tmag"],
        "star_radius":     rs,
        "star_teff":       t["st_teff"],
        "star_logg":       t["st_logg"],
        "period_catalog":  t["period"],
        "period_detected": result.period_days,
        "period_accuracy": abs(result.period_days - t["period"]) / t["period"] * 100,
        "depth_catalog":   t["depth"],
        "depth_bls":       result.depth_ppm,
        "duration_h":      t["duration"],
        "snr":             result.snr,
        "fap":             result.fap,
        "rp_over_rs":      fit.rp_over_rs,
        "rp_over_rs_err":  fit.rp_over_rs_err,
        "rp_bls_re":       result.planet_radius_earth,
        "rp_batman_re":    fit.rp_earth,
        "rp_batman_re_err": fit.rp_earth_err,
        "a_over_rs":       fit.a_over_rs,
        "a_over_rs_err":   fit.a_over_rs_err,
        "inclination":     fit.inclination_deg,
        "inc_err":         fit.inc_err,
        "impact_param":    fit.impact_param,
        "chi2_red":        fit.chi2_reduced,
        "a_au":            a_au,
        "teq_k":           Teq,
        "insolation_se":   S,
        "vetting":         report.disposition,
        "odd_even_sigma":  report.odd_even_sigma,
        "sec_depth_ppm":   report.secondary_depth_ppm,
        "sec_snr":         report.secondary_snr,
        "dur_ratio":       report.duration_ratio,
        "beta_red":        report.beta_red_noise,
        "n_gaia":          report.n_gaia_neighbors,
        "max_contam":      report.max_contamination,
        "novelty":         novelty.status,
    }


def _save_plots(lc_raw, lc_flat, trend, result, fit, t):
    import matplotlib.pyplot as plt
    from fitting import evaluate_model

    tic = t["tic_id"]
    toi = t["toi_id"].replace(".", "_")
    P   = result.period_days

    # Use cleaned LC time arrays throughout — lc_raw may have extra points before sigma-clipping
    time_f  = lc_flat.time.value
    flux_f  = (lc_flat.flux.value if hasattr(lc_flat.flux, "value") else np.asarray(lc_flat.flux))
    time_tr = trend.time.value
    flux_tr = (trend.flux.value   if hasattr(trend.flux,   "value") else np.asarray(trend.flux))
    # Reconstructed normalised flux: detrended * trend = original (after cleaning)
    flux_raw_clean = flux_f * flux_tr  # approximate raw normalised flux on cleaned grid

    # ── 1. Full light curve ────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    axes[0].plot(time_f,  flux_raw_clean, ".", ms=1, color="#444", alpha=0.4, rasterized=True)
    axes[0].plot(time_tr, flux_tr,        "-", lw=1.5, color="tomato", alpha=0.8, label="Trend")
    axes[0].set_ylabel("Flux"); axes[0].legend(fontsize=8)
    axes[0].set_title(f"TIC {tic}  (TOI-{t['toi_id']}) — {t['label']}", fontsize=10)
    axes[1].plot(time_f, flux_f, ".", ms=1, color="#444", alpha=0.4, rasterized=True)
    axes[1].axhline(1, color="gray", lw=0.5, ls="--")
    axes[1].set_xlabel("Time [BTJD]"); axes[1].set_ylabel("Detrended flux")
    fig.tight_layout()
    fig.savefig(PLOTS / f"km_01_lightcurve_{toi}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    # ── 2. Periodogram ────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(result.period_grid, result.power_grid, lw=0.8, color="steelblue")
    ax.axvline(result.period_days,   color="red",    lw=1.5, ls="--", label=f"Detected P={result.period_days:.4f} d")
    ax.axvline(t["period"],          color="green",  lw=1.5, ls=":",  label=f"Catalog P={t['period']:.4f} d")
    ax.set_xlabel("Period [days]"); ax.set_ylabel("BLS SNR")
    ax.set_title(f"TOI-{t['toi_id']} BLS Periodogram")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(PLOTS / f"km_02_periodogram_{toi}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    # ── 3. Phase-fold + batman model ──────────────────────────────────────
    phase = ((time_f - result.t0_days) % P) / P
    phase[phase > 0.5] -= 1.0
    sort_i = np.argsort(phase)
    ph_s   = phase[sort_i] * P * 24      # hours
    fl_s   = flux_f[sort_i]

    t_model = np.linspace(-t["duration"]*1.8, t["duration"]*1.8, 500) / 24.0
    flux_model = evaluate_model(t_model, fit, phase_space=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ph_s, fl_s, ".", ms=2, color="#444", alpha=0.3, rasterized=True, label="TESS photometry")

    # Bin for clarity
    bins = np.linspace(ph_s.min(), ph_s.max(), 80)
    ph_bin, fl_bin = [], []
    for i in range(len(bins)-1):
        m = (ph_s >= bins[i]) & (ph_s < bins[i+1])
        if m.sum() > 0:
            ph_bin.append(np.nanmean(ph_s[m]))
            fl_bin.append(np.nanmean(fl_s[m]))
    ax.plot(ph_bin, fl_bin, "o", ms=4, color="navy", zorder=4, label="Binned (15-min)")
    ax.plot(t_model * 24, flux_model, "-", color="tomato", lw=2, zorder=5, label="Mandel–Agol model")

    ax.set_xlim(-t["duration"]*1.5, t["duration"]*1.5)
    ax.set_xlabel("Time from mid-transit [h]"); ax.set_ylabel("Normalised flux")
    ax.set_title(f"TOI-{t['toi_id']}  P={P:.4f} d  depth={result.depth_ppm:.0f} ppm")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(PLOTS / f"km_03_phasefit_{toi}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plots saved for TOI-{t['toi_id']}")


def main():
    nf = NoveltyFilter()
    try:
        nf.load()
    except Exception as e:
        print(f"  Warning: novelty filter load failed: {e}")

    results = []
    for t in TARGETS:
        try:
            r = run_one(t, nf)
            results.append(r)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"  FAILED: TIC {t['tic_id']}: {e}")

    out = PLOTS / "kmdwarf_numbers.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {len(results)} results to {out}")


if __name__ == "__main__":
    main()
