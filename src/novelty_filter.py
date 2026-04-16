"""
novelty_filter.py
-----------------
Cross-match pipeline detections against known exoplanet catalogs to
ensure we only flag *new* candidates for follow-up.

Catalogs checked
----------------
1.  NASA Exoplanet Archive TOI table  (toi)
    - All TESS Objects of Interest with any disposition
2.  NASA Exoplanet Archive Planetary Systems table  (ps)
    - All confirmed exoplanets with TIC IDs

A detection is considered *known* if:
  • The TIC ID matches any entry in either catalog, AND
  • The detected period matches a known period within ±1 %.

A detection on a TIC ID with *no* prior signals at any period is
considered novel and returned with NOVEL status.

Usage
-----
    nf = NoveltyFilter()          # downloads catalogs once
    status = nf.check(tic_id, period_days)
    # status: 'NOVEL' | 'KNOWN_TOI' | 'CONFIRMED_PLANET'
"""

from __future__ import annotations

import warnings
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

import requests

warnings.filterwarnings("ignore")

_TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
_TIMEOUT  = 30   # seconds


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

@dataclass
class NoveltyResult:
    """
    Result of a single novelty check.

    Attributes
    ----------
    tic_id          TIC identifier
    period_days     Queried period
    status          'NOVEL', 'KNOWN_TOI', or 'CONFIRMED_PLANET'
    match_name      Matching TOI / planet name (if known)
    match_period    Matched catalog period (if known)
    match_disp      TFOP disposition of matching TOI (if applicable)
    """
    tic_id:         int
    period_days:    float
    status:         str        # 'NOVEL' | 'KNOWN_TOI' | 'CONFIRMED_PLANET'
    match_name:     str  = ""
    match_period:   float = float("nan")
    match_disp:     str  = ""


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class NoveltyFilter:
    """
    Downloads and caches the TOI and confirmed planet catalogs on first
    use, then provides fast in-memory cross-matching.

    Parameters
    ----------
    period_tol : float
        Fractional period tolerance for a match.  Default 0.01 (= 1 %).
    """

    def __init__(self, period_tol: float = 0.01):
        self.period_tol  = period_tol
        self._toi_data:  dict[int, list[dict]] = {}  # tic_id → [{toi, period, disp}, ...]
        self._kp_data:   dict[int, list[dict]] = {}  # tic_id → [{pl_name, period}, ...]
        self._loaded     = False

    def load(self, force: bool = False) -> None:
        """
        Download the TOI and confirmed-planet catalogs from NASA Exoplanet
        Archive and store them in memory.  Safe to call multiple times.
        """
        if self._loaded and not force:
            return

        print("  [NoveltyFilter] Downloading TOI catalog ...", end="", flush=True)
        self._toi_data  = self._fetch_toi_catalog()
        print(f" {sum(len(v) for v in self._toi_data.values())} entries")

        print("  [NoveltyFilter] Downloading confirmed planet catalog ...", end="", flush=True)
        self._kp_data   = self._fetch_confirmed_catalog()
        print(f" {sum(len(v) for v in self._kp_data.values())} entries")

        self._loaded = True

    def check(self, tic_id: int, period_days: float) -> NoveltyResult:
        """
        Check whether a given (TIC ID, period) combination is already known.

        Returns
        -------
        NoveltyResult
        """
        if not self._loaded:
            self.load()

        # 1. Check confirmed planets first (highest priority)
        for entry in self._kp_data.get(int(tic_id), []):
            if _period_match(period_days, entry["period"], self.period_tol):
                return NoveltyResult(
                    tic_id=tic_id, period_days=period_days,
                    status="CONFIRMED_PLANET",
                    match_name=entry["name"],
                    match_period=entry["period"],
                )

        # 2. Check TOI catalog
        for entry in self._toi_data.get(int(tic_id), []):
            if _period_match(period_days, entry["period"], self.period_tol):
                return NoveltyResult(
                    tic_id=tic_id, period_days=period_days,
                    status="KNOWN_TOI",
                    match_name=f"TOI-{entry['toi']}",
                    match_period=entry["period"],
                    match_disp=entry.get("disp", ""),
                )

        # 3. Novel
        return NoveltyResult(
            tic_id=tic_id, period_days=period_days,
            status="NOVEL",
        )

    def check_tic(self, tic_id: int) -> list[dict]:
        """
        Return all known signals for a given TIC ID (TOI + confirmed),
        regardless of period.
        """
        if not self._loaded:
            self.load()

        results = []
        for entry in self._kp_data.get(int(tic_id), []):
            results.append({"source": "confirmed", **entry})
        for entry in self._toi_data.get(int(tic_id), []):
            results.append({"source": "toi", **entry})
        return results

    # ── Private catalog fetchers ─────────────────────────────────────────────

    def _fetch_toi_catalog(self) -> dict[int, list[dict]]:
        """Download the TOI table and index by TIC ID."""
        query = (
            "SELECT tid, toi, pl_orbper, tfopwg_disp "
            "FROM toi "
            "WHERE toi IS NOT NULL"
        )
        rows = _tap_query(query)
        index: dict[int, list[dict]] = {}
        for row in rows:
            try:
                tid    = int(float(row.get("tid", 0) or 0))
                period = float(row.get("pl_orbper") or 0)
                toi    = str(row.get("toi", ""))
                disp   = str(row.get("tfopwg_disp", "") or "")
                if tid == 0 or period <= 0:
                    continue
                index.setdefault(tid, []).append(
                    {"toi": toi, "period": period, "disp": disp}
                )
            except (ValueError, TypeError):
                continue
        return index

    def _fetch_confirmed_catalog(self) -> dict[int, list[dict]]:
        """Download the confirmed planets table and index by TIC ID."""
        query = (
            "SELECT tic_id, pl_name, pl_orbper "
            "FROM ps "
            "WHERE tic_id IS NOT NULL AND pl_orbper IS NOT NULL"
        )
        rows = _tap_query(query)
        index: dict[int, list[dict]] = {}
        for row in rows:
            try:
                tid    = int(float(row.get("tic_id", 0) or 0))
                period = float(row.get("pl_orbper") or 0)
                name   = str(row.get("pl_name", ""))
                if tid == 0 or period <= 0:
                    continue
                index.setdefault(tid, []).append({"name": name, "period": period})
            except (ValueError, TypeError):
                continue
        return index


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _tap_query(adql: str) -> list[dict]:
    """
    Execute an ADQL query against the NASA Exoplanet Archive TAP endpoint.
    Returns a list of row dicts.
    """
    params = {"query": adql, "format": "csv"}
    try:
        resp = requests.get(_TAP_URL, params=params, timeout=_TIMEOUT)
        resp.raise_for_status()
        lines = resp.text.strip().split("\n")
        if len(lines) < 2:
            return []
        header = [h.strip() for h in lines[0].split(",")]
        rows   = []
        for line in lines[1:]:
            vals = line.split(",")
            rows.append({h: (v.strip() or None) for h, v in zip(header, vals)})
        return rows
    except Exception as exc:
        print(f"\n  [NoveltyFilter] TAP query failed: {exc}")
        return []


def _period_match(p1: float, p2: float, tol: float) -> bool:
    """True if |p1 − p2| / p2 < tol (fractional tolerance)."""
    if p2 <= 0 or np.isnan(p2) or np.isnan(p1):
        return False
    return abs(p1 - p2) / p2 < tol


def print_novelty_result(result: NoveltyResult) -> None:
    icons = {"NOVEL": "🆕", "KNOWN_TOI": "📋", "CONFIRMED_PLANET": "✅"}
    icon  = icons.get(result.status, "?")
    if result.status == "NOVEL":
        print(f"  {icon} NOVEL — TIC {result.tic_id}, P={result.period_days:.4f} d  "
              f"(not in TOI or confirmed planet catalog)")
    else:
        print(f"  {icon} {result.status} — TIC {result.tic_id}: "
              f"matches {result.match_name}  P_catalog={result.match_period:.4f} d  "
              f"[{result.match_disp}]")
