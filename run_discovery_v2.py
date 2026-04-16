"""
run_discovery_v2.py
-------------------
Master discovery pipeline for finding NEW exoplanet candidates in TESS data.

This script implements the full discovery strategy optimised for:
  • Long-period planets (10–100 days)
  • Single-transit (monotransit) events
  • Multi-planet systems via iterative model subtraction
  • Planets around quiet K and M dwarf hosts

Pipeline stages
---------------
1.  Target selection — Query TIC for K/M dwarfs; rank by priority score
2.  Light-curve download — Fetch all TESS sectors via lightkurve/MAST
3.  Detrending — Wotan biweight filter (or spline fallback)
4.  BLS detection — Blind search 0.3–100 days with 50k period grid
5.  Monotransit detection — Trapezoid-fit single-dip scanner
6.  Multi-planet search — Iterative BLS after model subtraction (up to 3 planets)
7.  Transit model fitting — batman Mandel-Agol fit on binned phase-fold
8.  Vetting — 5 tests: odd/even, secondary eclipse, duration, red noise, Gaia
9.  Novelty filter — Cross-match against TOI + confirmed planet catalogs
10. Scoring & ranking — Weighted score prioritising K/M dwarfs, novel signals

Usage
-----
    # Automatic target query (K/M dwarfs in TESS CVZ)
    python run_discovery_v2.py --auto --n_targets 10

    # Specific TIC IDs
    python run_discovery_v2.py --tic_ids 259962054 441420236 120898765

    # Resume without re-downloading (uses cached light curves)
    python run_discovery_v2.py --tic_ids 259962054 --no_download

Output
------
    plots/discovery_v2_<TIC>_*.png    — diagnostic plots for each candidate
    discovery_v2_results.json          — full ranked candidate list
    discovery_v2_summary.txt           — human-readable summary

References
----------
Kovacs, Zucker & Mazeh 2002, A&A 391 L1  (BLS)
Mandel & Agol 2002, ApJ 580 L171         (transit model)
Hippke et al. 2019, AJ 158 143           (Wotan detrending)
Pont et al. 2006, MNRAS 373 231          (red noise)
Seager & Mallen-Ornelas 2003, ApJ 585 1038 (monotransit period range)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore")

# ── Path setup ───────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

# ── Pipeline imports ─────────────────────────────────────────────────────────
from lightcurve     import download_lightcurve, clean_lightcurve
from detection      import (run_blind_bls, run_multi_planet_search,
                             estimate_planet_radius, DetectionResult)
from fitting        import fit_transit_model as fit_transit, FitResult as TransitFit
from vetting        import vet_candidate, print_vetting_report, VettingReport
from plotting       import (plot_raw_vs_clean, plot_periodogram,
                             plot_phase_fold, plot_fitted_transit, plot_vetting_summary)
from target_selection import (query_km_dwarfs, query_by_tic_ids,
                               StellarTarget, measure_photometric_variability)
from monotransit    import find_monotransits, print_monotransit_summary
from novelty_filter import NoveltyFilter, NoveltyResult
from scoring        import (score_candidate, rank_candidates,
                             print_ranked_summary, ScoringInput, CandidateScore)


# ── Default parameters ───────────────────────────────────────────────────────
PLOTS_DIR           = ROOT / "plots"
MIN_BLS_SNR         = 7.0     # minimum BLS SNR to pursue fitting + vetting
MIN_MONO_SNR        = 6.0     # minimum monotransit SNR
MAX_PLANETS         = 3       # max planets per star via iterative search
FAP_BOOTSTRAPS      = 200     # bootstrap iterations (reduce for speed)
BLS_PERIODS         = 50_000  # BLS period grid size
MAX_PERIOD_DAYS     = 100.0   # maximum BLS search period
DETREND_METHOD      = "auto"  # 'wotan', 'spline', or 'auto'


# ============================================================================
# Main pipeline
# ============================================================================

def run_pipeline_on_target(
    target:         StellarTarget,
    novelty_filter: NoveltyFilter,
    plots_dir:      Path = PLOTS_DIR,
    do_fit:         bool = True,
    do_mono:        bool = True,
    do_multi:       bool = True,
    fap_bootstraps: int  = FAP_BOOTSTRAPS,
    max_period:     float = MAX_PERIOD_DAYS,
) -> list[CandidateScore]:
    """
    Run the full discovery pipeline on one stellar target.

    Returns a list of scored candidates (may be empty if no signals found).
    """
    tic = target.tic_id
    print(f"\n{'='*70}")
    print(f"  TIC {tic}  ({target.spectral_class}-star  "
          f"Teff={target.teff:.0f} K  R={target.radius:.2f} R⊙  "
          f"Tmag={target.tmag:.2f})")
    print(f"{'='*70}")

    candidates: list[CandidateScore] = []

    # ── 1. Download light curve ───────────────────────────────────────────────
    try:
        lc_raw = download_lightcurve(tic, prefer_spoc=True)
    except Exception as exc:
        print(f"  [SKIP] Light-curve download failed: {exc}")
        return []

    # Measure variability of raw LC
    variability = measure_photometric_variability(lc_raw)
    print(f"  Variability (10th–90th pct range): {variability*1e6:.0f} ppm")

    baseline_days = float(lc_raw.time.value.max() - lc_raw.time.value.min())

    # ── 2. Detrend ────────────────────────────────────────────────────────────
    transit_duration_estimate = 0.1   # days (~2.4 h, conservative guess)
    try:
        lc_flat, trend = clean_lightcurve(
            lc_raw,
            transit_duration_days=transit_duration_estimate,
            method=DETREND_METHOD,
        )
    except Exception as exc:
        print(f"  [SKIP] Detrending failed: {exc}")
        return []

    # ── 3. Blind BLS search (0.3–100 days) ───────────────────────────────────
    print(f"\n  --- BLS Search (0.3–{max_period:.0f} d) ---")
    try:
        bls_result = run_blind_bls(
            lc_flat,
            n_periods     = BLS_PERIODS,
            n_durations   = 60,
            max_period_days = max_period,
            compute_fap   = True,
            fap_n_bootstraps = fap_bootstraps,
        )
        bls_result = estimate_planet_radius(bls_result, target.radius)
    except Exception as exc:
        print(f"  [SKIP] BLS failed: {exc}")
        bls_result = None

    # ── 4. Monotransit detection ──────────────────────────────────────────────
    mono_candidates = []
    if do_mono:
        print(f"\n  --- Monotransit Search ---")
        try:
            mono_candidates = find_monotransits(
                lc_flat,
                star_density_solar = target.density_solar,
                min_snr            = MIN_MONO_SNR,
            )
            print_monotransit_summary(mono_candidates)
        except Exception as exc:
            print(f"  Monotransit search failed: {exc}")

    # ── 5. Decide which BLS signals to pursue ────────────────────────────────
    bls_signals: list[DetectionResult] = []
    if bls_result is not None and bls_result.snr >= MIN_BLS_SNR:
        bls_signals.append(bls_result)
    else:
        snr_str = f"{bls_result.snr:.1f}" if bls_result else "N/A"
        print(f"\n  BLS peak SNR={snr_str} < {MIN_BLS_SNR} — no significant periodic signal.")

    # ── 6. Multi-planet search ────────────────────────────────────────────────
    all_detections: list[tuple[DetectionResult, str]] = []  # (result, type)

    if bls_signals and do_multi:
        print(f"\n  --- Multi-planet search (up to {MAX_PLANETS} planets) ---")
        try:
            multi_results = run_multi_planet_search(
                lc_flat,
                bls_signals[0],
                n_planets      = MAX_PLANETS,
                subtract_model = True,
                compute_fap    = False,
            )
            for i, r in enumerate(multi_results):
                label = "multi" if len(multi_results) > 1 else "multi"
                all_detections.append((r, label))
        except Exception as exc:
            print(f"  Multi-planet search failed: {exc}")
            all_detections.append((bls_signals[0], "multi"))
    elif bls_signals:
        all_detections.append((bls_signals[0], "multi"))

    # Add monotransits as separate detections
    for mc in mono_candidates[:3]:   # cap at 3 monotransit candidates
        # Convert MonotransitCandidate to DetectionResult for unified processing
        det = DetectionResult(
            period_days    = mc.period_min_days,   # use minimum period as estimate
            t0_days        = mc.t_center_days,
            duration_days  = mc.duration_days,
            depth_ppm      = mc.depth_ppm,
            depth_fraction = mc.depth_ppm / 1e6,
            bls_power      = mc.snr,
            snr            = mc.snr,
            period_grid    = np.array([mc.period_min_days]),
            power_grid     = np.array([mc.snr]),
            planet_number  = len(all_detections) + 1,
        )
        det = estimate_planet_radius(det, target.radius)
        all_detections.append((det, "single"))

    if not all_detections:
        print(f"  No candidates to vet for TIC {tic}.")
        return []

    # ── 7. Fit + Vet + Score each detection ──────────────────────────────────
    for det, transit_type in all_detections:
        print(f"\n  --- Planet {det.planet_number} (P={det.period_days:.4f} d, "
              f"SNR={det.snr:.1f}, type={transit_type}) ---")

        # Save diagnostic plots
        _save_plots(lc_raw, lc_flat, trend, det, target, plots_dir)

        # Fit batman model
        fit_result: TransitFit | None = None
        a_over_rs, b_param = None, None
        if do_fit and transit_type != "single":
            try:
                fit_result = fit_transit(
                    lc_flat, det,
                    star_radius_solar=target.radius,
                    star_teff=target.teff,
                    star_logg=target.logg if np.isfinite(target.logg) else 4.5,
                )
                a_over_rs = fit_result.a_over_rs
                b_param   = fit_result.impact_param
                print(f"  Batman fit: Rp/Rs={fit_result.rp_over_rs:.4f}  "
                      f"a/Rs={a_over_rs:.2f}  i={fit_result.inclination_deg:.2f}°  "
                      f"b={b_param:.3f}  chi2r={fit_result.chi2_reduced:.2f}")
                # Update planet radius from batman fit
                R_SUN_EARTH = 109.076
                det.planet_radius_earth = float(
                    fit_result.rp_over_rs * target.radius * R_SUN_EARTH
                )
            except Exception as exc:
                print(f"  Batman fit failed: {exc}")

        # Vet
        try:
            report = vet_candidate(
                lc_flat, det,
                fit_a_over_rs    = a_over_rs,
                fit_impact_param = b_param,
                star_ra          = target.ra,
                star_dec         = target.dec,
                star_tmag        = target.tmag,
            )
            print_vetting_report(report)
        except Exception as exc:
            print(f"  Vetting failed: {exc}")
            report = VettingReport(
                odd_even_delta_ppm=float("nan"), odd_even_sigma=float("nan"),
                passes_odd_even=True, secondary_depth_ppm=float("nan"),
                secondary_snr=float("nan"), secondary_ratio=float("nan"),
                passes_secondary=True, duration_ratio=float("nan"),
                passes_duration=True, disposition="UNKNOWN", vetting_score=0.5,
            )

        # Novelty check
        novelty = novelty_filter.check(tic, det.period_days)
        print(f"  Novelty: {novelty.status}"
              + (f"  ({novelty.match_name})" if novelty.match_name else ""))

        # Score
        n_transits = max(1, int(baseline_days / det.period_days)) if det.period_days > 0 else 1
        score = score_candidate(ScoringInput(
            tic_id              = tic,
            period_days         = det.period_days,
            planet_number       = det.planet_number,
            snr                 = det.snr,
            fap                 = det.fap,
            n_transits          = n_transits if transit_type != "single" else 1,
            planet_radius_earth = det.planet_radius_earth,
            spectral_class      = target.spectral_class,
            star_radius_solar   = target.radius,
            tmag                = target.tmag,
            novelty_status      = novelty.status,
            vetting_disposition = report.disposition,
            vetting_score       = report.vetting_score,
            transit_type        = transit_type,
        ))
        score.transit_type = transit_type

        print(f"  Score: {score.score:.3f}  Tier: {score.tier}  "
              f"[sig={score.significance_score:.2f}  nov={score.novelty_score:.2f}  "
              f"star={score.stellar_score:.2f}  rad={score.radius_score:.2f}  "
              f"vet={score.vetting_score_val:.2f}]")

        candidates.append(score)

    return candidates


# ============================================================================
# Plot helper
# ============================================================================

def _save_plots(lc_raw, lc_flat, trend, det, target, plots_dir: Path) -> None:
    """Save diagnostic plots for one detection."""
    tic = target.tic_id
    p   = det.period_days
    plots_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{tic}_P{p:.3f}"

    try:
        fig, axes = plt.subplots(3, 1, figsize=(14, 10))
        fig.suptitle(f"TIC {tic}  |  P = {p:.4f} d  |  SNR = {det.snr:.1f}",
                     fontsize=12, fontweight="bold")

        time_raw  = lc_raw.time.value
        flux_raw  = (lc_raw.flux.value if hasattr(lc_raw.flux, "value")
                     else np.asarray(lc_raw.flux))
        time_flat = lc_flat.time.value
        flux_flat = (lc_flat.flux.value if hasattr(lc_flat.flux, "value")
                     else np.asarray(lc_flat.flux))
        flux_trend = (trend.flux.value if hasattr(trend.flux, "value")
                      else np.asarray(trend.flux))

        # Raw + trend
        axes[0].plot(time_raw, flux_raw, "k.", ms=1, alpha=0.5, rasterized=True)
        axes[0].plot(time_raw, flux_trend, "r-", lw=1.5, alpha=0.7, label="Trend")
        axes[0].set_ylabel("Flux")
        axes[0].legend(loc="upper right", fontsize=8)
        axes[0].set_title("Raw light curve + Wotan trend", fontsize=9)

        # Flattened
        axes[1].plot(time_flat, flux_flat, "k.", ms=1, alpha=0.5, rasterized=True)
        axes[1].axhline(1.0, color="gray", lw=0.5, ls="--")
        axes[1].set_ylabel("Normalised flux")
        axes[1].set_title("Detrended light curve", fontsize=9)

        # Phase fold
        period = det.period_days
        t0     = det.t0_days
        phase  = ((time_flat - t0) % period) / period
        phase[phase > 0.5] -= 1.0
        sort_idx = np.argsort(phase)
        axes[2].plot(phase[sort_idx] * 24 * period, flux_flat[sort_idx],
                     "k.", ms=1.5, alpha=0.6, rasterized=True)
        axes[2].axhline(1.0 - det.depth_fraction, color="r", lw=1.5,
                        ls="--", label=f"depth={det.depth_ppm:.0f} ppm")
        axes[2].set_xlim(-3 * det.duration_days * 24, 3 * det.duration_days * 24)
        axes[2].set_xlabel("Time from mid-transit [h]")
        axes[2].set_ylabel("Normalised flux")
        axes[2].legend(fontsize=8)
        axes[2].set_title(f"Phase fold (P={period:.4f} d)", fontsize=9)

        fig.tight_layout()
        fname = plots_dir / f"discovery_v2_{tag}.png"
        fig.savefig(fname, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"  Plot saved: {fname.name}")

    except Exception as exc:
        print(f"  Plot failed: {exc}")


# ============================================================================
# Entry point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="TESS exoplanet discovery pipeline v2 — K/M dwarfs, long periods, monotransits"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--tic_ids", nargs="+", type=int, metavar="TIC",
        help="One or more TIC IDs to analyse"
    )
    group.add_argument(
        "--auto", action="store_true",
        help="Auto-query TIC for top K/M dwarf targets"
    )
    parser.add_argument(
        "--n_targets",  type=int,   default=5,
        help="Number of auto-selected targets (default: 5)"
    )
    parser.add_argument(
        "--ra",         type=float, default=83.8,
        help="RA centre for auto target query [deg]"
    )
    parser.add_argument(
        "--dec",        type=float, default=-5.4,
        help="Dec centre for auto target query [deg]"
    )
    parser.add_argument(
        "--radius_deg", type=float, default=15.0,
        help="Sky cone radius for auto target query [deg]"
    )
    parser.add_argument(
        "--tmag_max",   type=float, default=12.0,
        help="Faintest Tmag for target selection"
    )
    parser.add_argument(
        "--max_period", type=float, default=MAX_PERIOD_DAYS,
        help=f"Maximum BLS period [days] (default: {MAX_PERIOD_DAYS})"
    )
    parser.add_argument(
        "--no_fit",   action="store_true", help="Skip batman model fitting"
    )
    parser.add_argument(
        "--no_mono",  action="store_true", help="Skip monotransit search"
    )
    parser.add_argument(
        "--no_multi", action="store_true", help="Skip multi-planet search"
    )
    parser.add_argument(
        "--fap",      type=int, default=FAP_BOOTSTRAPS,
        help=f"Bootstrap FAP iterations (default: {FAP_BOOTSTRAPS})"
    )
    parser.add_argument(
        "--output_json", type=str, default="discovery_v2_results.json",
        help="Output JSON filename"
    )
    args = parser.parse_args()

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Target selection ──────────────────────────────────────────────────────
    if args.auto:
        targets = query_km_dwarfs(
            ra_center_deg     = args.ra,
            dec_center_deg    = args.dec,
            search_radius_deg = args.radius_deg,
            tmag_max          = args.tmag_max,
            max_results       = args.n_targets * 5,
        )[:args.n_targets]
    else:
        targets = query_by_tic_ids(args.tic_ids)

    if not targets:
        print("No targets to process. Exiting.")
        sys.exit(1)

    print(f"\n  Processing {len(targets)} target(s).")

    # ── Load novelty filter ───────────────────────────────────────────────────
    novelty_filter = NoveltyFilter(period_tol=0.01)
    try:
        novelty_filter.load()
    except Exception as exc:
        print(f"  [WARN] Could not load novelty filter: {exc}")

    # ── Run pipeline on all targets ───────────────────────────────────────────
    all_candidates: list[CandidateScore] = []

    for target in targets:
        try:
            cands = run_pipeline_on_target(
                target,
                novelty_filter,
                plots_dir      = PLOTS_DIR,
                do_fit         = not args.no_fit,
                do_mono        = not args.no_mono,
                do_multi       = not args.no_multi,
                fap_bootstraps = args.fap,
                max_period     = args.max_period,
            )
            all_candidates.extend(cands)
        except Exception as exc:
            print(f"\n  [ERROR] TIC {target.tic_id}: {exc}")
            traceback.print_exc()

    # ── Rank and display ──────────────────────────────────────────────────────
    if not all_candidates:
        print("\n  No candidates found across all targets.")
        return

    ranked = rank_candidates(all_candidates)
    print_ranked_summary(ranked)

    # Filter to novel candidates only for summary
    novel = [c for c in ranked if c.novelty_status in ("NOVEL", "UNKNOWN")]
    if novel:
        print(f"\n  NOVEL candidates: {len(novel)}")
        for c in novel[:10]:
            label = ("single-transit" if c.transit_type == "single"
                     else f"P={c.period_days:.3f} d")
            rp_s = f"{c.planet_radius_earth:.1f}" if np.isfinite(c.planet_radius_earth) else "?"
            print(f"    Rank {c.rank}  TIC {c.tic_id}  {label}  "
                  f"Rp≈{rp_s} R⊕  SNR={c.snr:.1f}  score={c.score:.3f}  "
                  f"[{c.vetting_disposition}]")

    # ── Save JSON output ──────────────────────────────────────────────────────
    output = []
    for c in ranked:
        output.append({
            "rank":               c.rank,
            "tic_id":             c.tic_id,
            "period_days":        c.period_days,
            "planet_number":      c.planet_number,
            "score":              round(c.score, 4),
            "tier":               c.tier,
            "snr":                round(c.snr, 2) if np.isfinite(c.snr) else None,
            "fap":                round(c.fap, 4) if np.isfinite(c.fap) else None,
            "planet_radius_earth": (round(c.planet_radius_earth, 2)
                                    if np.isfinite(c.planet_radius_earth) else None),
            "spectral_class":     c.spectral_class,
            "novelty_status":     c.novelty_status,
            "vetting_disposition":c.vetting_disposition,
            "transit_type":       c.transit_type,
            "significance_score": round(c.significance_score, 3),
            "novelty_score":      round(c.novelty_score, 3),
            "stellar_score":      round(c.stellar_score, 3),
            "radius_score":       round(c.radius_score, 3),
            "vetting_score_val":  round(c.vetting_score_val, 3),
        })

    out_path = ROOT / args.output_json
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Results saved to {out_path}")

    # ── Plain-text summary ────────────────────────────────────────────────────
    summary_path = ROOT / "discovery_v2_summary.txt"
    with open(summary_path, "w") as f:
        f.write("TESS Exoplanet Discovery Pipeline v2 — Candidate Summary\n")
        f.write("=" * 60 + "\n\n")
        for c in ranked:
            rp_s = f"{c.planet_radius_earth:.1f}" if np.isfinite(c.planet_radius_earth) else "?"
            fap_s = (f"{c.fap:.2e}" if (not np.isnan(c.fap) and c.fap > 0)
                     else ("<3.3e-3" if c.fap == 0.0 else "N/A"))
            f.write(
                f"Rank {c.rank:<3} | TIC {c.tic_id:<12} | "
                f"P={c.period_days:.4f} d | Rp≈{rp_s} R⊕ | "
                f"SNR={c.snr:.1f} | FAP={fap_s} | "
                f"Score={c.score:.3f} | Tier {c.tier} | "
                f"{c.novelty_status} | {c.vetting_disposition} | {c.transit_type}\n"
            )
    print(f"  Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
