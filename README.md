# Exoplanet Transit Detector

Detects exoplanet transits from TESS photometry using the Box Least Squares (BLS)
algorithm — the same method NASA uses in their official pipeline.

## Project structure

```
exoplanet_detector/
├── main.py               ← entry point, run this
├── requirements.txt
├── setup.sh              ← Mac/Linux setup
├── setup.bat             ← Windows setup
├── src/
│   ├── catalog.py        ← NASA TOI catalog fetcher
│   ├── lightcurve.py     ← TESS data download & cleaning
│   ├── detection.py      ← BLS transit detection + planet radius
│   └── plotting.py       ← all matplotlib visualisations
├── plots/                ← saved PNG figures (auto-created)
├── data/                 ← local cache (auto-created)
└── .vscode/
    ├── settings.json     ← Python interpreter + editor config
    └── launch.json       ← F5 run configurations
```

---

## Quick start

### 1. Open in VS Code

```bash
code exoplanet_detector/
```

### 2. Set up the environment

**Mac / Linux:**
```bash
bash setup.sh
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
.\setup.bat
.venv\Scripts\Activate.ps1
```

> VS Code will automatically detect the `.venv` interpreter once created.
> If prompted, click **"Yes"** to select it as your workspace interpreter.

### 3. Run the detector

**From the terminal:**
```bash
python main.py                          # default: TOI-144.01
python main.py --toi 270.01             # specific TOI
python main.py --list                   # show 20 easiest targets
python main.py --toi 144.01 --no-plot  # skip interactive windows
python main.py --toi 144.01 --star-radius 0.85  # custom star size
```

**From VS Code:**
Press `F5` and choose a launch configuration from the dropdown.

---

## What each step does

| Step | Module | What happens |
|------|--------|--------------|
| 1 | `catalog.py` | Downloads the NASA TOI catalog via TAP/astroquery |
| 2 | `catalog.py` | Picks your target TOI and reads its known parameters |
| 3 | `lightcurve.py` | Downloads raw TESS photometry from MAST (NASA archive) |
| 4 | `lightcurve.py` | Removes NaNs, clips outliers, flattens stellar variability |
| 5 | `detection.py` | Runs BLS over 10,000 trial periods to find the transit |
| 6 | `detection.py` | Estimates planet radius from transit depth |
| 7 | `plotting.py` | Generates 4 publication-quality figures saved to `./plots/` |

---

## Output plots

| File | Description |
|------|-------------|
| `01_lightcurve_*.png` | Raw flux, variability trend, and flattened light curve |
| `02_periodogram_*.png` | BLS power spectrum — the peak is the detected period |
| `03_transit_*.png` | Phase-folded transit at two zoom levels |
| `04_dashboard_*.png` | 4-panel summary dashboard |

---

## Good starter targets

These TOIs have deep, clean transits and good data coverage:

| TOI | Period (d) | Depth (ppm) | Notes |
|-----|-----------|-------------|-------|
| 144.01 | 0.998 | ~17,000 | Ultra-hot Jupiter, very deep |
| 270.01 | 3.360 | ~1,300 | Multi-planet system |
| 700.01 | 9.977 | ~1,100 | Habitable zone candidate |
| 1431.01 | 0.490 | ~6,800 | Short-period hot Jupiter |

Run `python main.py --list` to see the full ranked list from the current catalog.

---

## How BLS works (the "AI" step)

Box Least Squares sweeps a rectangular "box" dip across the phase-folded light
curve for every combination of (period, duration) in the search grid. For each
combination it computes how well the box fits the data (signal-to-noise ratio).
The combination with the highest SNR is the detected transit.

The planet radius is estimated from:

```
depth = (R_planet / R_star)²
→ R_planet = R_star × √depth
```

---

## Troubleshooting

**`No SPOC data found`** — some targets only have QLP data. The code falls back
automatically, but if it fails, edit `download_lightcurve()` in `lightcurve.py`
and set `prefer_spoc=False`.

**`flatten() crashes`** — open `lightcurve.py` and change the `window_length`
calculation line to a fixed odd integer like `window_points = 501`.

**`TOI not found`** — run `python main.py --list` to see valid TOI IDs.
Make sure to include the decimal (e.g. `144.01` not `144`).

**Plots don't appear** — install a display backend:
```bash
pip install PyQt5    # or: pip install tkinter
```
Or use `--no-plot` and open the PNGs from the `plots/` folder.
