"""Map 20-minute job-accessibility changes: best warm-start and no-warm GA vs baseline.

Place this file in Master_Thesis/accessibility/calculations and run from project root:

    python -m accessibility.calculations.compare_best_ga_hexagons

Requires: geopandas, pandas, numpy, matplotlib.

Inputs are ALREADY COMPUTED accessibility_by_hexagon.csv or .csv.gz files; this script does
not rerun routing, MATSim, or fitness. It creates two comparison figures:

    ga_best_accessibility_change_20min.png / .svg  (3 modes x 2 GA runs)
    ga_best_accessibility_absolute_20min.png / .svg (3 modes x 3 scenarios)

IMPORTANT: All three accessibility CSVs must come from the SAME STATENT data,
fixed baseline and 20-minute/5-minute-car-parking accessibility settings.
The script checks compatible sufficiency thresholds where summary files exist.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.cm import ScalarMappable
import numpy as np
import pandas as pd
import geopandas as gpd

# ======================= EDIT ONLY IF NEEDED =======================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = PROJECT_ROOT / "data/accessibility/base_mapping/new_threshold/results_baseline_00000"
BEST_ROOT = PROJECT_ROOT / "data/optimization/best_runs"
SCENARIO_DIRS = {
    "Warm-start GA": BEST_ROOT / "ga_warm_best/accessibility",
    "No-warm-start GA": BEST_ROOT / "ga_no_warm_best/accessibility",
}
HEXAGONS_GPKG = BASELINE_DIR / "accessibility_hexagons.gpkg"
HEXAGONS_LAYER = "accessibility_hexagons"
MINUTES = 20
COLOUR_PERCENTILE = 98  # display scale; plotted values are NEVER modified
SAVE_DIR = BEST_ROOT / "figures"
# Check high-sufficiency reference where those CSVs are present.
EXPECTED_HIGH_REFERENCE_JOBS = 13320.052863436124  # 20 min, 5 min parking, STATENT
# ============================================================== 

MODES = ("car", "bike", "pt")
MODE_NAMES = {"car": "Car", "bike": "Bicycle", "pt": "Public transport"}


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing input: {path}\nCheck the paths under SETTINGS at the top of the script.")
    return path


def find_csv(directory: Path, stem: str, *, prefer_gz: bool = False) -> Path:
    """Accept both uncompressed .csv and gzip-compressed .csv.gz files."""
    plain = directory / f"{stem}.csv"
    gz = directory / f"{stem}.csv.gz"
    options = (gz, plain) if prefer_gz else (plain, gz)
    for path in options:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Missing {stem}.csv or {stem}.csv.gz in {directory}"
    )


def attached_bool(series: pd.Series, location: str) -> pd.Series:
    # Strictly parse booleans. bool("False") is True, so never cast via .astype(bool).
    vals = series.astype(str).str.strip().str.lower()
    accepted = {"true": True, "false": False, "1": True, "0": False}
    unexpected = vals[~vals.isin(accepted)]
    if not unexpected.empty:
        raise ValueError(f"Invalid 'attached' values in {location}: {unexpected.unique()[:10].tolist()}")
    return vals.map(accepted).astype(bool)


def load_accessibility(directory: Path, label: str, column: str) -> pd.DataFrame:
    path = find_csv(directory, "accessibility_by_hexagon", prefer_gz=(label != "Baseline"))
    df = pd.read_csv(path, dtype={"hex_id": str, "mode": str})
    needed = {"hex_id", "mode", "attached", column}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}\nFound: {df.columns.tolist()}")
    df = df[["hex_id", "mode", "attached", column]].copy()
    df["mode"] = df["mode"].str.lower().str.strip()
    df = df[df["mode"].isin(MODES)].copy()
    if df.duplicated(["hex_id", "mode"]).any():
        raise ValueError(f"Duplicate mode/hex_id rows in {path}")
    df["attached"] = attached_bool(df["attached"], str(path))
    df[column] = pd.to_numeric(df[column], errors="coerce")
    if (df["attached"] & ~np.isfinite(df[column])).any():
        raise ValueError(f"Attached hexagons contain missing/nonfinite accessible jobs in {path}")
    if (df[column].dropna() < 0).any():
        raise ValueError(f"Negative accessible jobs in {path}")
    # An unattached mode has zero opportunities. Keep it as zero (including if
    # attached status changes between baseline and candidate).
    df.loc[~df["attached"], column] = 0.0
    df = df.rename(columns={column: "jobs"})
    print(f"Loaded {label}: {path}, {len(df)} origin/mode records", flush=True)
    return df


def load_hexagons() -> gpd.GeoDataFrame:
    path = require_file(HEXAGONS_GPKG)
    gdf = gpd.read_file(path, layer=HEXAGONS_LAYER)
    if "hex_id" not in gdf.columns:
        raise ValueError(f"Missing hex_id column in {path}")
    gdf = gdf[["hex_id", "geometry"]].copy()
    gdf["hex_id"] = gdf["hex_id"].astype(str)
    if not gdf["hex_id"].is_unique:
        raise ValueError("Duplicate hex_id geometries")
    if gdf.crs is None:
        raise ValueError(f"Hexagons have no CRS: {path}")
    print(f"Loaded hexagon geometries: {len(gdf)} ({gdf.crs})", flush=True)
    return gdf


def validate_summaries():
    # It is easy to mix the OLD (no-parking) baseline with the FINAL GA results.
    # Check threshold provenance when available; reject mismatches rather than
    # generating a misleading thesis figure.
    dirs = {"Baseline": BASELINE_DIR, **SCENARIO_DIRS}
    for label, directory in dirs.items():
        try:
            p = find_csv(directory, "sufficiency_summary", prefer_gz=(label != "Baseline"))
        except FileNotFoundError:
            print(f"Reference check: {label}: no sufficiency_summary.csv[.gz] (cannot verify reference)", flush=True)
            continue
        s = pd.read_csv(p)
        cols = {"time_min", "threshold_high_jobs"}
        if not cols.issubset(s.columns):
            print(f"Reference check: {label}: summary missing required threshold fields", flush=True)
            continue
        rows = s.loc[np.isclose(pd.to_numeric(s["time_min"], errors="coerce"), MINUTES)]
        values = pd.to_numeric(rows["threshold_high_jobs"], errors="coerce").dropna().unique()
        if len(values) != 1:
            raise ValueError(f"Cannot identify one {MINUTES}-min high reference in {p}: {values}")
        observed = float(values[0])
        print(f"Reference check: {label} high threshold = {observed:,.3f} jobs", flush=True)
        if not np.isclose(observed, EXPECTED_HIGH_REFERENCE_JOBS, atol=1.0, rtol=0):
            raise ValueError(
                f"Different sufficiency reference in {p}: {observed:,.3f} vs "
                f"expected {EXPECTED_HIGH_REFERENCE_JOBS:,.3f}.\n"
                "This might be a baseline produced without the 5-minute car parking "
                "allowance, or with another opportunity dataset. Use the baseline "
                "accessibility output from the FINAL GA fitness run instead."
            )


def prepare_maps(hexagons, baseline, candidates):
    """Produce comparable maps on the fixed set attached by ANY baseline mode."""
    base_ids = set(hexagons["hex_id"])
    expected = {(h, m) for h in base_ids for m in MODES}
    for label, df in {"Baseline": baseline, **candidates}.items():
        actual = set(zip(df["hex_id"], df["mode"]))
        if actual != expected:
            missing = expected - actual
            extra = actual - expected
            raise ValueError(
                f"Origin/mode grid differs from geometry for {label}: "
                f"{len(missing)} missing, {len(extra)} extra. "
                f"Example missing: {list(missing)[:3]} extra: {list(extra)[:3]}"
            )
    base_att = baseline.pivot(index="hex_id", columns="mode", values="attached")
    eligible = base_att.any(axis=1)
    print(f"Fixed baseline-any-mode-attached origins: {eligible.sum()}/{len(eligible)}", flush=True)
    if eligible.sum() != 494:
        print("WARNING: Expected 494 eligible origins in FINAL GA evaluation. "
              "Confirm baseline settings and fixed origin attachment mask.", flush=True)
    result = {}
    for mode in MODES:
        b = baseline.loc[baseline["mode"].eq(mode), ["hex_id", "jobs"]].rename(columns={"jobs": "baseline_jobs"})
        for name, cand in candidates.items():
            c = cand.loc[cand["mode"].eq(mode), ["hex_id", "jobs"]].rename(columns={"jobs": "candidate_jobs"})
            gdf = hexagons.merge(b, on="hex_id", how="left", validate="one_to_one").merge(
                c, on="hex_id", how="left", validate="one_to_one")
            gdf["eligible"] = gdf["hex_id"].map(eligible).astype(bool)
            gdf["delta_jobs"] = (gdf["candidate_jobs"] - gdf["baseline_jobs"]).where(gdf["eligible"])
            gdf["baseline_jobs"] = gdf["baseline_jobs"].where(gdf["eligible"])
            gdf["candidate_jobs"] = gdf["candidate_jobs"].where(gdf["eligible"])
            result[(mode, name)] = gdf
    return result


def _limit(values, percentile):
    vec = np.concatenate([np.asarray(x.dropna(), dtype=float) for x in values])
    if len(vec) == 0:
        return 1.0
    return max(1.0, float(np.percentile(np.abs(vec), percentile)))


def plot_delta(comparisons, candidate_names, out):
    fig, axes = plt.subplots(3, 2, figsize=(13.8, 15.0), constrained_layout=True)
    for row, mode in enumerate(MODES):
        lim = _limit([comparisons[(mode, name)]["delta_jobs"] for name in candidate_names], COLOUR_PERCENTILE)
        norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
        for col, name in enumerate(candidate_names):
            ax = axes[row, col]
            gdf = comparisons[(mode, name)]
            gdf.plot(column="delta_jobs", ax=ax, cmap="RdBu", norm=norm,
                     linewidth=0.07, edgecolor="#8c8c8c",
                     missing_kwds={"color": "#e4e4e4", "edgecolor": "#cccccc"})
            changes = gdf["delta_jobs"].dropna()
            pos = int((changes > 0).sum())
            neg = int((changes < 0).sum())
            same = int((changes == 0).sum())
            mean = changes.mean()
            ax.set_title(f"{MODE_NAMES[mode]} — {name}\n"
                         f"Mean {mean:+,.0f} jobs | Improved {pos} | Worsened {neg} | Unchanged {same}", fontsize=10)
            ax.set_axis_off()
            print(f"DELTA {mode:4s} {name:16s}: "
                  f"mean={mean:+.2f}, median={changes.median():+.2f}, "
                  f"improved={pos}, worsened={neg}, unchanged={same}", flush=True)
        sm = ScalarMappable(norm=norm, cmap="RdBu")
        sm.set_array([])
        fig.colorbar(sm, ax=axes[row, :].tolist(), fraction=0.028, pad=0.012,
                     label=f"{MODE_NAMES[mode]}: change in accessible jobs")
    fig.suptitle(f"GA accessibility changes relative to baseline — {MINUTES}-minute cutoff\n"
                 "Blue = improvement; red = deterioration; grey = excluded baseline origins",
                 fontsize=14, fontweight="bold")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight")
    fig.savefig(out.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out} and {out.with_suffix('.svg')}", flush=True)


def plot_absolute(comparisons, candidate_names, out):
    titles = ["Baseline", *candidate_names]
    fig, axes = plt.subplots(3, 3, figsize=(18.0, 14.8), constrained_layout=True)
    for row, mode in enumerate(MODES):
        left_gdf = comparisons[(mode, candidate_names[0])]
        v = [left_gdf["baseline_jobs"]]
        v.extend(comparisons[(mode, name)]["candidate_jobs"] for name in candidate_names)
        values = np.concatenate([s.dropna().to_numpy(dtype=float) for s in v])
        vmax = max(1.0, float(np.percentile(values, COLOUR_PERCENTILE)))
        norm = Normalize(vmin=0.0, vmax=vmax)
        for col, title in enumerate(titles):
            ax = axes[row, col]
            if title == "Baseline":
                gdf, field = left_gdf, "baseline_jobs"
            else:
                gdf, field = comparisons[(mode, title)], "candidate_jobs"
            gdf.plot(column=field, ax=ax, cmap="YlGnBu", norm=norm,
                     linewidth=0.07, edgecolor="#888888",
                     missing_kwds={"color": "#e4e4e4", "edgecolor": "#cccccc"})
            ax.set_title(f"{MODE_NAMES[mode]} — {title}", fontsize=11)
            ax.set_axis_off()
        sm = ScalarMappable(norm=norm, cmap="YlGnBu")
        sm.set_array([])
        fig.colorbar(sm, ax=axes[row, :].tolist(), fraction=0.024, pad=0.012,
                     label=f"{MODE_NAMES[mode]}: accessible jobs")
    fig.suptitle(f"Accessible jobs within {MINUTES} minutes — baseline and best GA candidates\n"
                 "Grey = origins excluded from final GA fitness; identical scale within each mode",
                 fontsize=14, fontweight="bold")
    fig.savefig(out, dpi=220, bbox_inches="tight")
    fig.savefig(out.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out} and {out.with_suffix('.svg')}", flush=True)


def main():
    column = f"jobs_{MINUTES:g}min"
    validate_summaries()
    hexagons = load_hexagons()
    baseline = load_accessibility(BASELINE_DIR, "Baseline", column)
    scenarios = {name: load_accessibility(directory, name, column)
                 for name, directory in SCENARIO_DIRS.items()}
    comparisons = prepare_maps(hexagons, baseline, scenarios)
    names = list(SCENARIO_DIRS)
    plot_delta(comparisons, names, SAVE_DIR / f"ga_best_accessibility_change_{MINUTES}min.png")
    plot_absolute(comparisons, names, SAVE_DIR / f"ga_best_accessibility_absolute_{MINUTES}min.png")
    print("\nDone. Figures are located at:", SAVE_DIR.resolve(), flush=True)


if __name__ == "__main__":
    main()
