"""
scoring.py
----------
Candidate scoring and prioritisation for exoplanet discovery.

Design philosophy
-----------------
A candidate is valuable for *publication* if it is:
  (a) Statistically significant (high SNR, low FAP)
  (b) Novel (not already in the TOI or confirmed planet catalogs)
  (c) Around a scientifically interesting host (small star, accessible for RV)
  (d) A physically plausible planet (realistic Rp, non-grazing geometry)
  (e) Robustly vetted (passes all false-positive tests)

The total score is a weighted sum of five sub-scores, each in [0, 1]:

  score = w_sig  × significance_score
        + w_nov  × novelty_score
        + w_star × stellar_score
        + w_rad  × radius_score
        + w_vet  × vetting_score

Weights are tuned to reward K/M dwarf hosts, novel detections, and
high-SNR signals without over-penalising single-transit events.

Score interpretation
--------------------
  > 0.80   Tier-1: High-priority, publish-worthy candidate
  0.60–0.80 Tier-2: Strong candidate, warrants follow-up
  0.40–0.60 Tier-3: Interesting but needs more data
  < 0.40   Low priority
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Score weights  (must sum to 1.0)
# ---------------------------------------------------------------------------
_W_SIG  = 0.30   # detection significance (SNR / FAP)
_W_NOV  = 0.25   # novelty (not in TOI or confirmed planet catalog)
_W_STAR = 0.20   # stellar type (prefer K, M)
_W_RAD  = 0.10   # planet radius (prefer sub-Neptune over hot Jupiter)
_W_VET  = 0.15   # vetting score (PC > APC > FP)

_TIER_THRESHOLDS = [0.80, 0.60, 0.40]


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class CandidateScore:
    """
    Scored and ranked exoplanet candidate.

    Attributes
    ----------
    tic_id              TIC host star identifier
    period_days         Detected orbital period [days]
    planet_number       Planet index in multi-planet system (1-indexed)
    score               Total priority score [0–1]
    tier                Discovery tier (1, 2, 3, or 4)
    significance_score  Sub-score from SNR/FAP
    novelty_score       Sub-score from catalog cross-match
    stellar_score       Sub-score from host star type
    radius_score        Sub-score from estimated planet radius
    vetting_score_val   Sub-score from vetting outcome
    snr                 BLS/detection SNR
    fap                 False alarm probability
    planet_radius_earth Estimated planet radius [R⊕]
    spectral_class      Host star spectral type
    novelty_status      'NOVEL', 'KNOWN_TOI', 'CONFIRMED_PLANET'
    vetting_disposition 'PC', 'APC', 'FP', or 'UNKNOWN'
    transit_type        'multi', 'single', or 'multi-planet'
    rank                Rank in the output list (1 = best)
    """
    tic_id:               int
    period_days:          float
    planet_number:        int   = 1
    score:                float = 0.0
    tier:                 int   = 4

    significance_score:   float = 0.0
    novelty_score:        float = 0.0
    stellar_score:        float = 0.0
    radius_score:         float = 0.0
    vetting_score_val:    float = 0.0

    snr:                  float = float("nan")
    fap:                  float = float("nan")
    planet_radius_earth:  float = float("nan")
    spectral_class:       str   = "?"
    novelty_status:       str   = "UNKNOWN"
    vetting_disposition:  str   = "UNKNOWN"
    transit_type:         str   = "multi"
    rank:                 int   = 0


@dataclass
class ScoringInput:
    """
    Flat set of inputs needed to compute a candidate score.
    All fields have sensible defaults so callers only need to pass
    what they have.
    """
    tic_id:               int
    period_days:          float
    planet_number:        int   = 1

    # Detection statistics
    snr:                  float = 0.0
    fap:                  float = 1.0
    n_transits:           int   = 1

    # Planet properties
    planet_radius_earth:  float = float("nan")

    # Host star properties
    spectral_class:       str   = "?"
    star_radius_solar:    float = 1.0
    tmag:                 float = 10.0

    # Novelty
    novelty_status:       str   = "UNKNOWN"   # 'NOVEL', 'KNOWN_TOI', 'CONFIRMED_PLANET'

    # Vetting
    vetting_disposition:  str   = "UNKNOWN"   # 'PC', 'APC', 'FP'
    vetting_score:        float = 1.0         # fraction of tests passed [0–1]

    # Transit type
    transit_type:         str   = "multi"     # 'multi', 'single', 'multi-planet'


# ---------------------------------------------------------------------------
# Main scoring function
# ---------------------------------------------------------------------------

def score_candidate(inp: ScoringInput) -> CandidateScore:
    """
    Compute the priority score for a single candidate.

    Parameters
    ----------
    inp : ScoringInput

    Returns
    -------
    CandidateScore
    """
    # ── 1. Significance score ────────────────────────────────────────────────
    # SNR component: logistic curve centred at SNR=15, saturates at SNR~40
    snr_s = _logistic(inp.snr, midpoint=15.0, scale=6.0)

    # FAP component: 0 for FAP=1, 1 for FAP=0
    if np.isnan(inp.fap) or inp.fap < 0:
        fap_s = 0.5   # unknown
    else:
        fap_s = 1.0 - min(1.0, inp.fap)

    # Multi-transit bonus: log-scale weight on number of observed transits
    if inp.n_transits >= 3:
        n_s = 1.0
    elif inp.n_transits == 2:
        n_s = 0.7
    else:
        n_s = 0.4   # single transit: significant uncertainty, but not zero

    sig_score = float(0.5 * snr_s + 0.3 * fap_s + 0.2 * n_s)

    # ── 2. Novelty score ─────────────────────────────────────────────────────
    _NOV_MAP = {
        "NOVEL":             1.0,
        "UNKNOWN":           0.6,   # can't check → partial credit
        "KNOWN_TOI":         0.2,   # known but unconfirmed — still publishable
        "CONFIRMED_PLANET":  0.0,   # reject
    }
    nov_score = float(_NOV_MAP.get(inp.novelty_status, 0.6))

    # Hard-reject confirmed planets
    if inp.novelty_status == "CONFIRMED_PLANET":
        return CandidateScore(
            tic_id=inp.tic_id, period_days=inp.period_days,
            planet_number=inp.planet_number, score=0.0, tier=4,
            novelty_status=inp.novelty_status,
            transit_type=inp.transit_type,
        )

    # ── 3. Stellar score ─────────────────────────────────────────────────────
    _TYPE_MAP = {"M": 1.0, "K": 0.85, "G": 0.6, "F": 0.4, "A": 0.2, "?": 0.4}
    type_s = _TYPE_MAP.get(inp.spectral_class, 0.4)

    # Prefer stars bright enough for RV but not saturating
    tmag_s = _logistic(-inp.tmag, midpoint=-11.0, scale=2.0)  # peak at Tmag~9

    star_score = float(0.6 * type_s + 0.4 * tmag_s)

    # ── 4. Radius score ──────────────────────────────────────────────────────
    # Prefer super-Earths / Neptunes (2–8 R⊕) over hot Jupiters (>11 R⊕)
    # and sub-Earth (< 1.5 R⊕, too hard to confirm)
    if np.isnan(inp.planet_radius_earth) or inp.planet_radius_earth <= 0:
        rad_score = 0.5   # unknown — neutral
    else:
        rp = inp.planet_radius_earth
        if rp < 1.5:
            rad_score = 0.5    # sub-Earth: likely below confirmed-planet noise floor
        elif rp < 4.0:
            rad_score = 1.0    # super-Earth / sub-Neptune: highest value
        elif rp < 8.0:
            rad_score = 0.8    # Neptune-class
        elif rp < 12.0:
            rad_score = 0.6    # Saturn-class
        else:
            rad_score = 0.4    # hot Jupiter: common, less novel

    # ── 5. Vetting score ─────────────────────────────────────────────────────
    _VET_MAP = {"PC": 1.0, "APC": 0.6, "FP": 0.0, "UNKNOWN": 0.5}
    vet_base  = _VET_MAP.get(inp.vetting_disposition, 0.5)
    vet_score = float(0.7 * vet_base + 0.3 * inp.vetting_score)

    # ── Total ────────────────────────────────────────────────────────────────
    total = float(
        _W_SIG  * sig_score  +
        _W_NOV  * nov_score  +
        _W_STAR * star_score +
        _W_RAD  * rad_score  +
        _W_VET  * vet_score
    )
    total = np.clip(total, 0.0, 1.0)
    tier  = _assign_tier(total)

    return CandidateScore(
        tic_id              = inp.tic_id,
        period_days         = inp.period_days,
        planet_number       = inp.planet_number,
        score               = total,
        tier                = tier,
        significance_score  = sig_score,
        novelty_score       = nov_score,
        stellar_score       = star_score,
        radius_score        = rad_score,
        vetting_score_val   = vet_score,
        snr                 = inp.snr,
        fap                 = inp.fap,
        planet_radius_earth = inp.planet_radius_earth,
        spectral_class      = inp.spectral_class,
        novelty_status      = inp.novelty_status,
        vetting_disposition = inp.vetting_disposition,
        transit_type        = inp.transit_type,
    )


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------

def rank_candidates(scores: list[CandidateScore]) -> list[CandidateScore]:
    """Sort candidates by total score (descending) and assign rank numbers."""
    sorted_scores = sorted(scores, key=lambda s: s.score, reverse=True)
    for i, s in enumerate(sorted_scores):
        s.rank = i + 1
    return sorted_scores


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

def print_ranked_summary(candidates: list[CandidateScore]) -> None:
    """Print a colour-coded ranked summary table."""
    _TIER_LABELS = {1: "★★★ TIER-1", 2: "★★  TIER-2", 3: "★   TIER-3", 4: "    TIER-4"}

    print("\n" + "=" * 90)
    print(f"  CANDIDATE RANKING  ({len(candidates)} candidates)")
    print("=" * 90)
    print(f"  {'Rank':<5} {'TIC':<13} {'P (d)':<9} {'Rp R⊕':<8} {'SNR':<7} "
          f"{'Score':<7} {'Tier':<12} {'Novelty':<18} {'Disp':<5} {'Type'}")
    print("  " + "-" * 88)

    for c in candidates:
        rp_s = f"{c.planet_radius_earth:.1f}" if np.isfinite(c.planet_radius_earth) else "  —"
        fap_s = "0.000" if c.fap == 0.0 else (f"{c.fap:.3f}" if np.isfinite(c.fap) else "  —")
        tier_lbl = _TIER_LABELS.get(c.tier, "")
        print(
            f"  {c.rank:<5} {c.tic_id:<13} {c.period_days:<9.4f} {rp_s:<8} "
            f"{c.snr:<7.1f} {c.score:<7.3f} {tier_lbl:<12} {c.novelty_status:<18} "
            f"{c.vetting_disposition:<5} {c.transit_type}"
        )
    print("=" * 90)


def tier_label(score: float) -> str:
    """Return a human-readable tier label for a given total score."""
    if score >= _TIER_THRESHOLDS[0]: return "TIER-1 (publish)"
    if score >= _TIER_THRESHOLDS[1]: return "TIER-2 (follow-up)"
    if score >= _TIER_THRESHOLDS[2]: return "TIER-3 (monitor)"
    return "TIER-4 (low priority)"


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _logistic(x: float, midpoint: float = 0.0, scale: float = 1.0) -> float:
    """Standard logistic function: output in (0, 1)."""
    return float(1.0 / (1.0 + np.exp(-(x - midpoint) / scale)))


def _assign_tier(score: float) -> int:
    for i, thresh in enumerate(_TIER_THRESHOLDS):
        if score >= thresh:
            return i + 1
    return 4
