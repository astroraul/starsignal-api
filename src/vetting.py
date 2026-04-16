"""
vetting.py
----------
False positive vetting for TESS planet candidates.

The TFOP Working Group (TFOPWG) uses a formal disposition scheme:
  PC   – Planet Candidate (passes all vetting checks)
  APC  – Ambiguous Planet Candidate
  FP   – False Positive
  FA   – False Alarm (noise / artefact)
  KP   – Known Planet

This module implements five automated vetting tests:

  1. Odd/even transit depth test
     A significant difference in depth between alternating transits
     indicates an eclipsing binary (EB) whose true period is 2P.

  2. Secondary eclipse test
     A secondary eclipse at phase 0.5 with depth comparable to the
     primary is a strong FP indicator (reflects stellar companion).

  3. Transit duration test
     Compare the observed duration to the expected duration from the
     fitted a/Rs and impact parameter.  Grossly inconsistent values
     suggest a grazing EB or a background EB.

  4. Red-noise (β) test  [Pont et al. 2006]
     Compare the out-of-transit scatter at the transit timescale to
     the expected white-noise floor.  β > 2.5 suggests correlated
     noise inflating the apparent SNR.

  5. Gaia contamination check
     Query Gaia DR3 for nearby sources within the TESS aperture
     (~42 arcsec = 2 pixels).  A nearby source of comparable brightness
     could host an eclipsing binary that dilutes into the aperture.

References
----------
Guerrero et al. 2021, ApJS 254 39  (TESS TOI catalogue overview)
Sullivan et al. 2015, ApJ 809 77   (TESS false-positive rates)
Pont, Zucker & Queloz 2006, MNRAS 373 231  (red-noise formalism)
"""

from __future__ import annotations

import warnings
import numpy as np
from dataclasses import dataclass, field
from typing import List
from lightkurve import LightCurve

from detection import DetectionResult, search_secondary_eclipse, compare_odd_even_transits

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

@dataclass
class VettingReport:
    """
    Summary of all automated false-positive vetting tests.

    Attributes
    ----------
    odd_even_delta_ppm     |depth_odd − depth_even| in ppm
    odd_even_sigma         Significance of asymmetry in σ
    passes_odd_even        True if |sigma| < 3
    secondary_depth_ppm    Depth of secondary eclipse dip [ppm]
    secondary_snr          SNR of secondary eclipse
    secondary_ratio        secondary_depth / primary_depth
    passes_secondary       True if secondary_ratio < 0.1
    duration_ratio         T_obs / T_expected  (1.0 = perfect agreement)
    passes_duration        True if 0.5 < duration_ratio < 2.0
    disposition            Automated disposition: 'PC', 'APC', or 'FP'
    vetting_score          Fraction of tests passed (0–1)
    notes                  Human-readable explanations
    """
    odd_even_delta_ppm:  float
    odd_even_sigma:      float
    passes_odd_even:     bool

    secondary_depth_ppm: float
    secondary_snr:       float
    secondary_ratio:     float
    passes_secondary:    bool

    duration_ratio:      float
    passes_duration:     bool

    # ── Red-noise (β) test ─────────────────────────────────────────────────
    beta_red_noise:      float = float("nan")  # σ_red / σ_white  (1.0 = white noise)
    passes_red_noise:    bool  = True

    # ── Gaia contamination ─────────────────────────────────────────────────
    n_gaia_neighbors:    int   = 0             # sources within 42" aperture
    max_contamination:   float = 0.0           # max flux ratio of neighbor/target
    passes_gaia:         bool  = True
    gaia_notes:          str   = ""

    disposition:         str        = "PC"
    vetting_score:       float      = 1.0
    notes:               List[str]  = field(default_factory=list)


# ---------------------------------------------------------------------------
# Main vetting entry point
# ---------------------------------------------------------------------------

def vet_candidate(
    lc_flat: LightCurve,
    result: DetectionResult,
    fit_a_over_rs: float | None = None,
    fit_impact_param: float | None = None,
    star_ra: float | None = None,
    star_dec: float | None = None,
    star_tmag: float | None = None,
) -> VettingReport:
    """
    Run the full automated vetting suite and return a VettingReport.

    Parameters
    ----------
    lc_flat : LightCurve
        Cleaned, flattened light curve.
    result : DetectionResult
        BLS detection result.
    fit_a_over_rs : float, optional
        a / R★ from batman fit.  If provided, used for duration vetting.
    fit_impact_param : float, optional
        Impact parameter b from batman fit.
    star_ra, star_dec : float, optional
        Sky coordinates [deg] for Gaia contamination check.
    star_tmag : float, optional
        TESS magnitude of host star (used for Gaia flux ratio).

    Returns
    -------
    VettingReport
    """
    notes  = []
    passed = []

    # ── 1. Odd/even depth test ───────────────────────────────────────────────
    oe_delta, oe_sigma = compare_odd_even_transits(lc_flat, result)
    if np.isnan(oe_sigma):
        passes_oe = True   # insufficient data — assume OK
        notes.append("Odd/even: insufficient transits to test.")
    elif oe_sigma > 3.0:
        passes_oe = False
        notes.append(
            f"FAIL — Odd/even: depth asymmetry {oe_delta:.0f} ppm at {oe_sigma:.1f}σ. "
            "Possible eclipsing binary at 2P."
        )
    else:
        passes_oe = True
        notes.append(f"OK   — Odd/even: {oe_delta:.0f} ppm ({oe_sigma:.1f}σ) — consistent.")
    passed.append(passes_oe)

    result.odd_even_delta_ppm = oe_delta
    result.odd_even_sigma     = oe_sigma

    # ── 2. Secondary eclipse test ────────────────────────────────────────────
    sec_depth, sec_snr = search_secondary_eclipse(lc_flat, result)
    result.secondary_depth_ppm = sec_depth
    result.secondary_snr       = sec_snr

    if np.isnan(sec_depth):
        passes_sec = True
        sec_ratio  = float("nan")
        notes.append("Secondary eclipse: could not evaluate.")
    else:
        sec_ratio = sec_depth / max(1.0, result.depth_ppm)
        if sec_ratio > 0.1 and sec_snr > 3.0:
            passes_sec = False
            notes.append(
                f"FAIL — Secondary eclipse: {sec_depth:.0f} ppm (SNR {sec_snr:.1f}), "
                f"{sec_ratio*100:.1f}% of primary depth. Likely eclipsing binary."
            )
        else:
            passes_sec = True
            notes.append(
                f"OK   — Secondary eclipse: {sec_depth:.0f} ppm (SNR {sec_snr:.1f})."
            )
    passed.append(passes_sec)

    # ── 3. Transit duration test ─────────────────────────────────────────────
    if fit_a_over_rs is not None and fit_impact_param is not None:
        b   = np.clip(fit_impact_param, 0.0, 1.0)
        rp  = np.sqrt(max(1e-8, result.depth_fraction))
        # Approximate transit duration (Winn 2010, Eq. 14)
        t_exp_days = (
            result.period_days / np.pi
            * np.arcsin(
                np.sqrt(
                    np.clip((1.0 + rp)**2 - b**2, 0, None)
                ) / max(1.5, fit_a_over_rs)
            )
        )
        dur_ratio = result.duration_days / max(1e-10, t_exp_days)
        passes_dur = 0.5 < dur_ratio < 2.0
        if not passes_dur:
            notes.append(
                f"FAIL — Duration: observed {result.duration_days*24:.2f}h, "
                f"expected {t_exp_days*24:.2f}h  (ratio {dur_ratio:.2f}). "
                "Possible grazing or background EB."
            )
        else:
            notes.append(
                f"OK   — Duration: ratio = {dur_ratio:.2f}  "
                f"({result.duration_days*24:.2f}h observed, {t_exp_days*24:.2f}h expected)."
            )
        passed.append(passes_dur)
    else:
        dur_ratio  = float("nan")
        passes_dur = True    # not enough info to fail
        notes.append("Duration test: skipped (no fitted model available).")

    # ── 4. Red-noise β test  (Pont, Zucker & Queloz 2006) ───────────────────
    beta, passes_beta = compute_red_noise_beta(lc_flat, result)
    if np.isfinite(beta):
        if not passes_beta:
            notes.append(
                f"FAIL — Red noise: β={beta:.2f} > 2.5  "
                "SNR is likely inflated by correlated systematics."
            )
        else:
            notes.append(f"OK   — Red noise: β={beta:.2f}  (white-noise regime).")
    else:
        notes.append("Red noise: insufficient data to compute β.")
    passed.append(passes_beta)

    # ── 5. Gaia contamination check ──────────────────────────────────────────
    n_neighbors, max_contam, gaia_note = 0, 0.0, ""
    passes_gaia = True
    if star_ra is not None and star_dec is not None:
        n_neighbors, max_contam, gaia_note, passes_gaia = check_gaia_contamination(
            star_ra, star_dec, star_tmag or 10.0
        )
        notes.append(gaia_note)
    else:
        notes.append("Gaia contamination: skipped (no sky coordinates provided).")
    passed.append(passes_gaia)

    # ── Overall disposition ──────────────────────────────────────────────────
    score  = sum(passed) / len(passed) if passed else 0.0
    n_fail = sum(1 for p in passed if not p)

    if n_fail == 0:
        disposition = "PC"
    elif n_fail == 1:
        disposition = "APC"
    else:
        disposition = "FP"

    return VettingReport(
        odd_even_delta_ppm  = oe_delta,
        odd_even_sigma      = oe_sigma,
        passes_odd_even     = passes_oe,
        secondary_depth_ppm = sec_depth,
        secondary_snr       = sec_snr,
        secondary_ratio     = sec_ratio,
        passes_secondary    = passes_sec,
        duration_ratio      = dur_ratio,
        passes_duration     = passes_dur,
        beta_red_noise      = beta,
        passes_red_noise    = passes_beta,
        n_gaia_neighbors    = n_neighbors,
        max_contamination   = max_contam,
        passes_gaia         = passes_gaia,
        gaia_notes          = gaia_note,
        disposition         = disposition,
        vetting_score       = score,
        notes               = notes,
    )


# ---------------------------------------------------------------------------
# Red-noise β factor  (Pont, Zucker & Queloz 2006, MNRAS 373 231)
# ---------------------------------------------------------------------------

def compute_red_noise_beta(
    lc_flat: LightCurve,
    result: DetectionResult,
    beta_threshold: float = 2.5,
) -> tuple[float, bool]:
    """
    Estimate the red-noise inflation factor β = σ_red / σ_white.

    The method bins the out-of-transit light curve at the transit
    timescale and compares the observed scatter to the expected
    1/√N white-noise prediction.

    A value β ≈ 1 means the noise is white (uncorrelated).
    β > beta_threshold indicates significant correlated systematics
    that could inflate the apparent transit SNR.

    Parameters
    ----------
    lc_flat : LightCurve
    result : DetectionResult
    beta_threshold : float
        β value above which the test fails.  Default 2.5.

    Returns
    -------
    (beta, passes) : tuple[float, bool]
    """
    try:
        time = lc_flat.time.value
        flux = lc_flat.flux.value if hasattr(lc_flat.flux, "value") else np.asarray(lc_flat.flux)
        flux = np.asarray(flux, dtype=float)

        # Mask in-transit points
        period = result.period_days
        t0     = result.t0_days
        half_w = result.duration_days * 1.2

        phase  = ((time - t0) % period)
        phase[phase > period / 2] -= period
        oot    = (np.abs(phase) > half_w) & np.isfinite(flux)

        if oot.sum() < 50:
            return float("nan"), True   # not enough data

        flux_oot = flux[oot]
        time_oot = time[oot]
        cadence  = float(np.nanmedian(np.diff(time_oot)))

        # White-noise estimate: point-to-point RMS / √2
        sigma_white = float(np.nanstd(np.diff(flux_oot)) / np.sqrt(2.0))

        # Bin at the transit timescale
        bin_size = max(result.duration_days, cadence * 3)
        n_in_bin = max(2, int(bin_size / cadence))

        n_bins = len(flux_oot) // n_in_bin
        if n_bins < 5:
            return float("nan"), True

        bins = flux_oot[:n_bins * n_in_bin].reshape(n_bins, n_in_bin)
        bin_means = np.nanmean(bins, axis=1)
        sigma_red_obs = float(np.nanstd(bin_means))
        sigma_red_exp = sigma_white / np.sqrt(n_in_bin)

        beta = sigma_red_obs / max(sigma_red_exp, 1e-12)
        passes = bool(beta <= beta_threshold)

        return float(beta), passes

    except Exception:
        return float("nan"), True


# ---------------------------------------------------------------------------
# Gaia contamination check
# ---------------------------------------------------------------------------

def check_gaia_contamination(
    ra_deg:    float,
    dec_deg:   float,
    tmag:      float,
    aperture_arcsec: float = 42.0,
    max_contam_threshold: float = 0.05,
) -> tuple[int, float, str, bool]:
    """
    Query Gaia DR3 for sources within the TESS aperture and check for
    potential background eclipsing binary contamination.

    TESS pixels are 21 arcsec/px; a 2-pixel aperture radius is ~42 arcsec.

    Parameters
    ----------
    ra_deg, dec_deg : float
        Sky coordinates of the target [degrees].
    tmag : float
        TESS magnitude of the target (used to compute flux ratios via
        G-band proxy).
    aperture_arcsec : float
        Aperture radius in arcsec.
    max_contam_threshold : float
        Maximum tolerable flux ratio from any single nearby source.
        Exceeding this flags a potential contamination FP.

    Returns
    -------
    (n_neighbors, max_contam, note_str, passes) : tuple
    """
    try:
        from astroquery.gaia import Gaia
        import astropy.units as u
        import astropy.coordinates as coord

        Gaia.MAIN_GAIA_TABLE = "gaiadr3.gaia_source"
        Gaia.ROW_LIMIT = 30

        c     = coord.SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg)
        r_deg = aperture_arcsec / 3600.0

        job     = Gaia.cone_search_async(c, radius=r_deg * u.deg)
        results = job.get_results()

        if results is None or len(results) == 0:
            return 0, 0.0, "OK   — Gaia: no nearby sources in aperture.", True

        # Exclude the target itself (closest source)
        if len(results) > 1:
            results = results[1:]   # skip brightest (= target)

        # Compute G-band flux ratios relative to target
        # TESS mag ≈ Gaia G for FGK stars (within ~0.2 mag)
        g_target    = tmag  # approximate
        max_contam  = 0.0
        n_neighbors = len(results)

        for row in results:
            try:
                g_neighbor = float(row["phot_g_mean_mag"])
                if np.isnan(g_neighbor):
                    continue
                ratio = 10.0 ** (-0.4 * (g_neighbor - g_target))
                max_contam = max(max_contam, ratio)
            except Exception:
                continue

        passes = max_contam <= max_contam_threshold
        pct    = max_contam * 100.0

        if not passes:
            note = (
                f"WARN — Gaia: {n_neighbors} source(s) in {aperture_arcsec:.0f}\" aperture; "
                f"max contamination {pct:.1f}%.  Background EB possible."
            )
        else:
            note = (
                f"OK   — Gaia: {n_neighbors} source(s) in aperture; "
                f"max contamination {pct:.1f}%."
            )

        return int(n_neighbors), float(max_contam), note, bool(passes)

    except Exception as exc:
        return 0, 0.0, f"Gaia contamination check failed: {exc}", True


def print_vetting_report(report: VettingReport) -> None:
    """Print a formatted vetting summary to stdout."""
    disp_icons = {"PC": "[PC]", "APC": "[APC]", "FP": "[FP]"}
    icon = disp_icons.get(report.disposition, "[ ? ]")

    beta_s  = f"{report.beta_red_noise:.2f}" if np.isfinite(report.beta_red_noise) else " n/a"
    contam_s = f"{report.max_contamination*100:.1f}%" if report.max_contamination > 0 else "  0%"

    print(f"""
+--------------------------------------------------------------+
|              Automated False-Positive Vetting                |
+--------------------------------------------------------------+
|  Odd/even test     : {"PASS" if report.passes_odd_even else "FAIL":4s}  d={report.odd_even_delta_ppm:.0f} ppm  {report.odd_even_sigma:.1f}sigma
|  Secondary eclipse : {"PASS" if report.passes_secondary else "FAIL":4s}  depth={report.secondary_depth_ppm:.0f} ppm  SNR={report.secondary_snr:.1f}
|  Duration test     : {"PASS" if report.passes_duration else "FAIL":4s}  ratio={report.duration_ratio:.2f}
|  Red noise (beta)  : {"PASS" if report.passes_red_noise else "FAIL":4s}  beta={beta_s}
|  Gaia contam.      : {"PASS" if report.passes_gaia else "WARN":4s}  max={contam_s}  N_neighbors={report.n_gaia_neighbors}
+--------------------------------------------------------------+
|  Score             : {report.vetting_score*100:.0f}%
|  Disposition       : {icon} {report.disposition}
+--------------------------------------------------------------+""")
    for note in (report.notes or []):
        print(f"|  {note}")
    print("+--------------------------------------------------------------+")
