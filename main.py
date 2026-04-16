"""
main.py
-------
Command-line entry point for the TESS exoplanet transit detection pipeline.

Usage examples
--------------
  python main.py                            # default target TOI-144.01
  python main.py --toi 144.01               # explicit target
  python main.py --list                     # show 20 best targets and exit
  python main.py --toi 144.01 --fit         # run batman model fit
  python main.py --toi 144.01 --fit --mcmc  # fit + MCMC uncertainties
  python main.py --toi 144.01 --vet         # run FP vetting suite
  python main.py --toi 144.01 --multi 3    # search for up to 3 planets
  python main.py --toi 144.01 --blind      # full blind BLS (no period prior)
  python main.py --toi 144.01 --no-plot    # skip interactive windows

Pipeline stages
---------------
  1. Fetch TOI catalog from NASA Exoplanet Archive (TAP endpoint)
  2. Download TESS light curve from MAST via lightkurve
  3. Clean & detrend (sigma-clip + Wotan/spline flatten)
  4. BLS transit detection + FAP estimation
  5. [optional] batman Mandel-Agol model fit
  6. [optional] False-positive vetting (odd/even, secondary eclipse)
  7. [optional] Multi-planet iterative BLS search
  8. Generate plots (saved to ./plots/)
"""

import sys
import argparse
import math
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from catalog import (
    fetch_toi_catalog,
    get_target,
    print_top_targets,
    compute_a_over_rs,
    compute_equilibrium_temperature,
    compute_insolation,
)
from lightcurve import download_lightcurve, clean_lightcurve
from detection import (
    run_bls,
    run_blind_bls,
    run_multi_planet_search,
    estimate_planet_radius,
    print_results,
)
from plotting import (
    plot_raw_vs_clean,
    plot_periodogram,
    plot_phase_fold,
    plot_fitted_transit,
    plot_vetting_summary,
    plot_summary_dashboard,
    plot_multi_planet,
    plot_mcmc_corner,
)

DEFAULT_TOI = "144.01"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="TESS Exoplanet Transit Detector — paper-grade pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--toi",          default=DEFAULT_TOI,
                   help="TOI identifier, e.g. 144.01  (default: %(default)s)")
    p.add_argument("--list",         action="store_true",
                   help="Print top 20 targets by depth and exit")
    p.add_argument("--blind",        action="store_true",
                   help="Blind BLS search (no catalog period prior)")
    p.add_argument("--fit",          action="store_true",
                   help="Fit a batman Mandel-Agol transit model")
    p.add_argument("--mcmc",         action="store_true",
                   help="Run emcee MCMC to get parameter uncertainties (slow)")
    p.add_argument("--vet",          action="store_true",
                   help="Run false-positive vetting suite")
    p.add_argument("--multi",        type=int, default=1, metavar="N",
                   help="Search for up to N planets (default: 1)")
    p.add_argument("--star-radius",  type=float, default=None,
                   help="Override stellar radius [R⊙] (default: from catalog)")
    p.add_argument("--min-depth",    type=float, default=500.0,
                   help="Minimum transit depth [ppm] for catalog filter (default: 500)")
    p.add_argument("--no-plot",      action="store_true",
                   help="Skip interactive plot windows (PNGs still saved)")
    p.add_argument("--detrend",      default="auto",
                   choices=["auto", "wotan", "spline"],
                   help="Detrending method (default: auto)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    print("\n╔══════════════════════════════════════════════╗")
    print("║   TESS Exoplanet Transit Detector  v2.0     ║")
    print("╚══════════════════════════════════════════════╝\n")

    # ── Step 1: TOI Catalog ──────────────────────────────────────────────────
    print("▶ Step 1/5  Fetching TOI catalog")
    catalog = fetch_toi_catalog(min_depth_ppm=args.min_depth)

    if args.list:
        print_top_targets(catalog, n=20)
        return

    # ── Step 2: Select target ────────────────────────────────────────────────
    print(f"\n▶ Step 2/5  Selecting target TOI-{args.toi}")
    target = get_target(catalog, args.toi)

    tic_id         = int(target["tid"])
    true_period    = float(target["pl_orbper"])
    true_duration  = float(target["duration_days"])     # days
    true_depth_ppm = float(target["pl_trandep"])

    # Stellar parameters (use catalog values if available)
    star_radius = args.star_radius
    if star_radius is None:
        star_radius = float(target["st_rad"]) if not math.isnan(float(target["st_rad"])) else 1.0

    star_teff = float(target["st_teff"]) if not math.isnan(float(target["st_teff"])) else 5778.0
    star_logg = float(target["st_logg"]) if not math.isnan(float(target["st_logg"])) else 4.44
    tfop_disp = str(target.get("tfopwg_disp", "N/A"))

    # Pre-compute a/Rs and planetary parameters for reporting
    a_over_rs = compute_a_over_rs(true_period, star_radius)
    teq        = compute_equilibrium_temperature(star_teff, a_over_rs)
    insol      = compute_insolation(star_teff, star_radius, a_over_rs)

    print(
        f"  TOI            : {args.toi}\n"
        f"  TIC ID         : {tic_id}\n"
        f"  Period         : {true_period:.4f} d\n"
        f"  Duration       : {true_duration * 24:.2f} h\n"
        f"  Depth (catalog): {true_depth_ppm:.0f} ppm\n"
        f"  R★             : {star_radius:.2f} R⊙\n"
        f"  T★             : {star_teff:.0f} K\n"
        f"  TFOP disp.     : {tfop_disp}\n"
        f"  a/R★           : {a_over_rs:.1f}\n"
        f"  T_eq (A=0.3)   : {teq:.0f} K\n"
        f"  Insolation     : {insol:.2f} S⊕"
    )

    # ── Step 3: Download & clean ─────────────────────────────────────────────
    print(f"\n▶ Step 3/5  Downloading TESS light curve  (TIC {tic_id})")
    lc_raw = download_lightcurve(tic_id)

    print(f"\n▶ Step 4/5  Cleaning and detrending")
    lc_flat, trend = clean_lightcurve(
        lc_raw,
        transit_duration_days=true_duration,
        method=args.detrend,
    )

    if not args.no_plot:
        plot_raw_vs_clean(lc_raw, lc_flat, trend, toi_id=args.toi)

    # ── Step 4: BLS detection ────────────────────────────────────────────────
    print(f"\n▶ Step 5/5  BLS transit detection")

    if args.blind:
        print("  Mode: blind search (no period prior)")
        result = run_blind_bls(lc_flat, compute_fap=True)
    else:
        result = run_bls(lc_flat, true_period_days=true_period, compute_fap=True)

    result = estimate_planet_radius(result, star_radius_solar=star_radius)
    print_results(result, true_period=true_period, true_duration_days=true_duration)

    if not args.no_plot:
        plot_periodogram(result, true_period=true_period, toi_id=args.toi)
        plot_phase_fold(result=result, lc_flat=lc_flat, toi_id=args.toi)

    # ── Optional: batman model fit ───────────────────────────────────────────
    fit = None
    if args.fit:
        print("\n▶ [optional] Batman Mandel-Agol transit model fit")
        try:
            from fitting import fit_transit_model, print_fit_results
            fit = fit_transit_model(
                lc_flat,
                result,
                star_radius_solar=star_radius,
                star_teff=star_teff,
                run_mcmc=args.mcmc,
            )
            print_fit_results(fit)
            if not args.no_plot:
                plot_fitted_transit(lc_flat, result, fit, toi_id=args.toi)
                if args.mcmc and fit.mcmc_samples is not None:
                    plot_mcmc_corner(fit, toi_id=args.toi)
        except ImportError as exc:
            print(f"  Skipping batman fit: {exc}")

    # ── Optional: false-positive vetting ────────────────────────────────────
    if args.vet:
        print("\n▶ [optional] False-positive vetting")
        from vetting import vet_candidate, print_vetting_report
        a_fit  = fit.a_over_rs     if fit else None
        b_fit  = fit.impact_param  if fit else None
        report = vet_candidate(lc_flat, result,
                               fit_a_over_rs=a_fit, fit_impact_param=b_fit)
        print_vetting_report(report)
        if not args.no_plot:
            plot_vetting_summary(lc_flat, result, toi_id=args.toi)

    # ── Optional: multi-planet search ───────────────────────────────────────
    all_results = [result]
    if args.multi > 1:
        print(f"\n▶ [optional] Multi-planet search (up to {args.multi} planets)")
        all_results = run_multi_planet_search(lc_flat, result, n_planets=args.multi)
        for r in all_results[1:]:
            r = estimate_planet_radius(r, star_radius_solar=star_radius)
            print_results(r, true_period=r.period_days,
                          true_duration_days=r.duration_days)
        if not args.no_plot:
            plot_multi_planet(lc_flat, all_results, toi_id=args.toi)

    # ── Summary dashboard ────────────────────────────────────────────────────
    if not args.no_plot:
        print("\n▶ Generating summary dashboard  (saved to ./plots/)")
        plot_summary_dashboard(
            lc_flat=lc_flat,
            result=result,
            true_period=true_period,
            true_duration_days=true_duration,
            toi_id=args.toi,
            fit=fit,
        )

    print("\n✓ Done.  Plots saved to ./plots/\n")


if __name__ == "__main__":
    main()
