#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

# -----------------------------
# Publication style parameters
# -----------------------------
TEX_PT_TO_IN = 1.0 / 72.27
COLUMN_WIDTH_PT = 252.0
TEXT_WIDTH_PT = 516.0

COLUMN_WIDTH_IN = COLUMN_WIDTH_PT * TEX_PT_TO_IN
TEXT_WIDTH_IN = TEXT_WIDTH_PT * TEX_PT_TO_IN

FONT_SIZE = 9.0
LABEL_SIZE = 9
TICK_SIZE = 8
LEGEND_SIZE = 8

LW_PRIMARY = 1.2
LW_SECONDARY = 1.2
LW_ZERO = 0.7
LW_GRID = 0.4
LW_SPINE = 0.6
LW_TICK = 0.6

# Colorblind-friendly Okabe-Ito inspired choices
COLORS = {
    123: {
        "primary": "#0072B2",   # blue
        "secondary": "#80B6D6", # light blue
    },
    321: {
        "primary": "#D55E00",   # vermillion
        "secondary": "#E9AD80", # light vermillion
    },
}

plt.rcParams.update({
    "font.size": FONT_SIZE,
    "axes.labelsize": LABEL_SIZE,
    "xtick.labelsize": TICK_SIZE,
    "ytick.labelsize": TICK_SIZE,
    "legend.fontsize": LEGEND_SIZE,
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "axes.linewidth": LW_SPINE,
    "xtick.major.width": LW_TICK,
    "ytick.major.width": LW_TICK,
    "xtick.minor.width": LW_TICK,
    "ytick.minor.width": LW_TICK,
})

# -----------------------------
# Defaults
# -----------------------------
ROOT = Path.home() / "locarno_ETH_Model"
DEFAULT_RUN123 = ROOT / "GA_surrogate" / "tt_v3_50km_seed123_parallel"
DEFAULT_RUN321 = ROOT / "GA_surrogate" / "tt_v3_50km_seed321_parallel"
DEFAULT_OUT = ROOT / "publication_plots" / "f2_two_runs"

DEFAULT_BASELINE_FITNESS = 0.895550672348684

# -----------------------------
# Helpers
# -----------------------------
PREDICTED_COL_CANDIDATES = [
    "predicted_fitness",
    "fitness_gnn",
    "fitness_predicted",
    "surrogate_fitness",
]

VERIFIED_COL_CANDIDATES = [
    "verified_fitness",
    "fitness_matsim",
    "fitness_actual",
    "actual_fitness",
]

GENERATION_COL_CANDIDATES = [
    "generation",
    "created_generation",
    "evaluated_generation",
]

ID_COL_CANDIDATES = [
    "config_hash",
    "scenario",
    "candidate_id",
    "fingerprint",
    "name",
]

STATUS_COL_CANDIDATES = [
    "status",
    "verification_status",
]

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create F2 figure for two surrogate GA runs."
    )
    parser.add_argument(
        "--run123",
        type=Path,
        default=DEFAULT_RUN123,
        help="Archive directory for seed123 run.",
    )
    parser.add_argument(
        "--run321",
        type=Path,
        default=DEFAULT_RUN321,
        help="Archive directory for seed321 run.",
    )
    parser.add_argument(
        "--baseline-fitness",
        type=float,
        default=DEFAULT_BASELINE_FITNESS,
        help="Baseline fitness f0 used to convert fitness to reduction in accessibility insufficiency.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="Output directory.",
    )
    parser.add_argument(
        "--wide",
        action="store_true",
        help="Create the figure at full text width instead of column width.",
    )
    return parser.parse_args()

def choose_existing_column(columns: Iterable[str], candidates: Iterable[str]) -> Optional[str]:
    cols = list(columns)
    lower_map = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None

def read_csv_head(path: Path, nrows: int = 5) -> Optional[pd.DataFrame]:
    try:
        return pd.read_csv(path, nrows=nrows)
    except Exception:
        return None

def list_csvs(root: Path) -> list[Path]:
    return sorted(root.rglob("*.csv"))

def preference_score(path: Path) -> Tuple[int, int]:
    name = str(path).lower()
    score = 0
    if "verification" in name:
        score += 40
    if "verified" in name:
        score += 25
    if "archive" in name:
        score += 20
    if "collect" in name:
        score += 10
    if "summary" in name:
        score -= 5
    if "history" in name:
        score -= 15
    if "timing" in name:
        score -= 15
    if "evaluation" in name:
        score -= 10
    return (score, -len(name))

def find_surrogate_eval_csv(run_dir: Path) -> Path:
    direct = run_dir / "surrogate_evaluations.csv"
    if direct.exists():
        return direct

    candidates = []
    for path in list_csvs(run_dir):
        if path.name == "surrogate_evaluations.csv":
            return path
        head = read_csv_head(path)
        if head is None:
            continue
        cols = head.columns
        pred = choose_existing_column(cols, PREDICTED_COL_CANDIDATES)
        gen = choose_existing_column(cols, GENERATION_COL_CANDIDATES)
        ident = choose_existing_column(cols, ID_COL_CANDIDATES)
        if pred and gen and ident:
            candidates.append(path)

    if not candidates:
        raise FileNotFoundError(
            f"Could not locate surrogate evaluation CSV in {run_dir}"
        )
    return sorted(candidates, key=preference_score, reverse=True)[0]

def find_verification_csv(run_dir: Path) -> Path:
    candidates = []
    for path in list_csvs(run_dir):
        head = read_csv_head(path)
        if head is None:
            continue
        cols = head.columns
        ver = choose_existing_column(cols, VERIFIED_COL_CANDIDATES)
        gen = choose_existing_column(cols, GENERATION_COL_CANDIDATES)
        ident = choose_existing_column(cols, ID_COL_CANDIDATES)
        if ver and gen and ident:
            candidates.append(path)

    if not candidates:
        raise FileNotFoundError(
            f"Could not locate verification CSV in {run_dir}"
        )
    return sorted(candidates, key=preference_score, reverse=True)[0]

def standardize_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    pred_col = choose_existing_column(df.columns, PREDICTED_COL_CANDIDATES)
    ver_col = choose_existing_column(df.columns, VERIFIED_COL_CANDIDATES)
    gen_col = choose_existing_column(df.columns, GENERATION_COL_CANDIDATES)
    id_col = choose_existing_column(df.columns, ID_COL_CANDIDATES)
    status_col = choose_existing_column(df.columns, STATUS_COL_CANDIDATES)

    rename = {}
    if pred_col:
        rename[pred_col] = "predicted_fitness"
    if ver_col:
        rename[ver_col] = "verified_fitness"
    if gen_col:
        rename[gen_col] = "generation"
    if id_col:
        rename[id_col] = "candidate_id"
    if status_col:
        rename[status_col] = "status"

    df = df.rename(columns=rename)

    keep = [c for c in [
        "candidate_id",
        "generation",
        "predicted_fitness",
        "verified_fitness",
        "status",
    ] if c in df.columns]

    return df[keep]

def merge_predicted_and_verified(pred: pd.DataFrame, ver: pd.DataFrame) -> pd.DataFrame:
    pred = standardize_frame(pred)
    ver = standardize_frame(ver)

    # If verification table already contains both predicted and verified fitness, use it.
    if {"candidate_id", "generation", "predicted_fitness", "verified_fitness"}.issubset(ver.columns):
        merged = ver.copy()
    else:
        if "candidate_id" not in pred.columns or "candidate_id" not in ver.columns:
            raise ValueError("Could not identify a common candidate identifier for merge.")

        pred = pred.drop_duplicates(subset=["candidate_id"], keep="first")
        ver = ver.drop_duplicates(subset=["candidate_id"], keep="first")

        merged = ver.merge(
            pred[["candidate_id", "generation", "predicted_fitness"]],
            on="candidate_id",
            how="left",
            suffixes=("", "_pred"),
        )

        if "generation_x" in merged.columns and "generation_y" in merged.columns:
            merged["generation"] = merged["generation_x"].fillna(merged["generation_y"])
            merged = merged.drop(columns=["generation_x", "generation_y"])
        elif "generation" not in merged.columns and "generation_pred" in merged.columns:
            merged["generation"] = merged["generation_pred"]

    if "status" in merged.columns:
        merged = merged[
            merged["status"].astype(str).str.lower().isin({"verified", "success", "ok", "completed"})
            | merged["status"].isna()
        ].copy()

    needed = ["candidate_id", "generation", "predicted_fitness", "verified_fitness"]
    missing = [c for c in needed if c not in merged.columns]
    if missing:
        raise ValueError(f"Merged data missing columns: {missing}")

    merged["generation"] = pd.to_numeric(merged["generation"], errors="coerce")
    merged["predicted_fitness"] = pd.to_numeric(merged["predicted_fitness"], errors="coerce")
    merged["verified_fitness"] = pd.to_numeric(merged["verified_fitness"], errors="coerce")

    merged = merged.dropna(subset=["candidate_id", "generation", "predicted_fitness", "verified_fitness"]).copy()
    merged["generation"] = merged["generation"].astype(int)

    # Keep the earliest evaluation if duplicates somehow exist.
    merged = merged.sort_values(["candidate_id", "generation"]).drop_duplicates(
        subset=["candidate_id"], keep="first"
    )

    return merged

def fitness_to_reduction(fitness: pd.Series | np.ndarray, baseline_fitness: float) -> pd.Series | np.ndarray:
    denom = 1.0 - baseline_fitness
    return 100.0 * (fitness - baseline_fitness) / denom

def summarize_run(df: pd.DataFrame, seed: int, baseline_fitness: float) -> pd.DataFrame:
    data = df.copy()

    data["predicted_reduction"] = fitness_to_reduction(data["predicted_fitness"], baseline_fitness)
    data["verified_reduction"] = fitness_to_reduction(data["verified_fitness"], baseline_fitness)
    data["signed_error_pp"] = data["predicted_reduction"] - data["verified_reduction"]

    rows = []
    for generation, group in data.groupby("generation", sort=True):
        g = group.sort_values("predicted_fitness", ascending=False).reset_index(drop=True)

        top1 = g.iloc[0]
        top10 = g.head(min(10, len(g)))

        rows.append({
            "seed": seed,
            "generation": generation,
            "n_candidates": int(len(g)),
            "predicted_best_reduction": float(top1["predicted_reduction"]),
            "verified_of_predicted_best_reduction": float(top1["verified_reduction"]),
            "best_candidate_signed_error_pp": float(top1["signed_error_pp"]),
            "all_candidates_mean_error_pp": float(g["signed_error_pp"].mean()),
            "top10_mean_error_pp": float(top10["signed_error_pp"].mean()),
            "all_candidates_mean_reduction_pred": float(g["predicted_reduction"].mean()),
            "all_candidates_mean_reduction_ver": float(g["verified_reduction"].mean()),
        })

    out = pd.DataFrame(rows).sort_values("generation").reset_index(drop=True)
    return out

def set_axis_style(ax: matplotlib.axes.Axes) -> None:
    ax.grid(axis="y", which="major", color="0.90", linewidth=LW_GRID)
    ax.grid(False, axis="x")
    for spine in ax.spines.values():
        spine.set_linewidth(LW_SPINE)
    ax.tick_params(axis="both", which="major", length=3.0, width=LW_TICK)
    ax.tick_params(axis="both", which="minor", length=2.0, width=LW_TICK)

def make_plot(
    stats123: pd.DataFrame,
    stats321: pd.DataFrame,
    out_pdf: Path,
    out_svg: Path,
    out_png: Path,
    wide: bool,
) -> None:
    width = TEXT_WIDTH_IN if wide else COLUMN_WIDTH_IN
    height = 3.55 if not wide else 3.9

    fig, axs = plt.subplots(
        2, 1,
        figsize=(width, height),
        sharex=True,
        constrained_layout=False
    )

    ax0, ax1 = axs

    # -------------------------
    # Panel (a): best per gen
    # -------------------------
    ax0.plot(
        stats123["generation"],
        stats123["predicted_best_reduction"],
        color=COLORS[123]["primary"],
        linewidth=LW_PRIMARY,
        solid_capstyle="round",
        label="Seed 123 predicted",
    )
    ax0.plot(
        stats123["generation"],
        stats123["verified_of_predicted_best_reduction"],
        color=COLORS[123]["secondary"],
        linewidth=LW_SECONDARY,
        solid_capstyle="round",
        label="Seed 123 verified",
    )
    ax0.plot(
        stats321["generation"],
        stats321["predicted_best_reduction"],
        color=COLORS[321]["primary"],
        linewidth=LW_PRIMARY,
        solid_capstyle="round",
        label="Seed 321 predicted",
    )
    ax0.plot(
        stats321["generation"],
        stats321["verified_of_predicted_best_reduction"],
        color=COLORS[321]["secondary"],
        linewidth=LW_SECONDARY,
        solid_capstyle="round",
        label="Seed 321 verified",
    )

    # zero reference
    ax0.axhline(0, color="0.80", linewidth=LW_ZERO, zorder=0)

    ax0.set_ylabel("Reduction [%]")
    set_axis_style(ax0)

    ymin0 = min(
        stats123["verified_of_predicted_best_reduction"].min(),
        stats321["verified_of_predicted_best_reduction"].min(),
        0.0,
    )
    ymax0 = max(
        stats123["predicted_best_reduction"].max(),
        stats321["predicted_best_reduction"].max(),
    )
    pad0 = 0.06 * (ymax0 - ymin0 if ymax0 > ymin0 else 1.0)
    ax0.set_ylim(ymin0 - pad0, ymax0 + pad0)

    ax0.text(
        0.0, 1.02, "(a)",
        transform=ax0.transAxes,
        ha="left", va="bottom",
        fontsize=LABEL_SIZE, fontweight="bold"
    )

    legend_a = [
        Line2D([0], [0], color=COLORS[123]["primary"], lw=LW_PRIMARY, label="Seed 123 predicted"),
        Line2D([0], [0], color=COLORS[123]["secondary"], lw=LW_SECONDARY, label="Seed 123 verified"),
        Line2D([0], [0], color=COLORS[321]["primary"], lw=LW_PRIMARY, label="Seed 321 predicted"),
        Line2D([0], [0], color=COLORS[321]["secondary"], lw=LW_SECONDARY, label="Seed 321 verified"),
    ]
    ax0.legend(
        handles=legend_a,
        loc="upper left",
        ncol=2,
        frameon=False,
        handlelength=2.3,
        columnspacing=1.2,
        handletextpad=0.5,
        borderaxespad=0.4,
    )

    # -------------------------
    # Panel (b): signed error
    # -------------------------
    ax1.plot(
        stats123["generation"],
        stats123["top10_mean_error_pp"],
        color=COLORS[123]["primary"],
        linewidth=LW_PRIMARY,
        solid_capstyle="round",
        label="Seed 123 top 10",
    )
    ax1.plot(
        stats123["generation"],
        stats123["all_candidates_mean_error_pp"],
        color=COLORS[123]["secondary"],
        linewidth=LW_SECONDARY,
        solid_capstyle="round",
        label="Seed 123 all",
    )
    ax1.plot(
        stats321["generation"],
        stats321["top10_mean_error_pp"],
        color=COLORS[321]["primary"],
        linewidth=LW_PRIMARY,
        solid_capstyle="round",
        label="Seed 321 top 10",
    )
    ax1.plot(
        stats321["generation"],
        stats321["all_candidates_mean_error_pp"],
        color=COLORS[321]["secondary"],
        linewidth=LW_SECONDARY,
        solid_capstyle="round",
        label="Seed 321 all",
    )

    ax1.axhline(0, color="0.25", linewidth=LW_ZERO, zorder=0)

    ax1.set_ylabel("Error [pp]")
    ax1.set_xlabel("Generation")
    set_axis_style(ax1)

    ymin1 = min(
        stats123["all_candidates_mean_error_pp"].min(),
        stats123["top10_mean_error_pp"].min(),
        stats321["all_candidates_mean_error_pp"].min(),
        stats321["top10_mean_error_pp"].min(),
        0.0,
    )
    ymax1 = max(
        stats123["all_candidates_mean_error_pp"].max(),
        stats123["top10_mean_error_pp"].max(),
        stats321["all_candidates_mean_error_pp"].max(),
        stats321["top10_mean_error_pp"].max(),
        0.0,
    )
    pad1 = 0.10 * (ymax1 - ymin1 if ymax1 > ymin1 else 1.0)
    ax1.set_ylim(ymin1 - pad1, ymax1 + pad1)

    ax1.text(
        0.0, 1.02, "(b)",
        transform=ax1.transAxes,
        ha="left", va="bottom",
        fontsize=LABEL_SIZE, fontweight="bold"
    )

    legend_b = [
        Line2D([0], [0], color=COLORS[123]["primary"], lw=LW_PRIMARY, label="Seed 123 top 10"),
        Line2D([0], [0], color=COLORS[123]["secondary"], lw=LW_SECONDARY, label="Seed 123 all"),
        Line2D([0], [0], color=COLORS[321]["primary"], lw=LW_PRIMARY, label="Seed 321 top 10"),
        Line2D([0], [0], color=COLORS[321]["secondary"], lw=LW_SECONDARY, label="Seed 321 all"),
    ]
    ax1.legend(
        handles=legend_b,
        loc="upper left",
        ncol=2,
        frameon=False,
        handlelength=2.3,
        columnspacing=1.2,
        handletextpad=0.5,
        borderaxespad=0.4,
    )

    # Shared x-axis ticks
    generations = np.union1d(
        stats123["generation"].to_numpy(),
        stats321["generation"].to_numpy(),
    )
    xmin = int(generations.min())
    xmax = int(generations.max())
    ax1.set_xlim(xmin, xmax)
    ax1.margins(x=0)

    # choose sensible generation ticks
    span = xmax - xmin
    if span <= 12:
        step = 2
    elif span <= 25:
        step = 5
    elif span <= 60:
        step = 10
    else:
        step = 20

    xticks = np.arange(xmin, xmax + 1, step)
    if xticks[-1] != xmax:
        xticks = np.append(xticks, xmax)
    ax1.set_xticks(xticks)

    # readable y tick formatting
    ax0.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax1.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax0.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax1.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))

    fig.subplots_adjust(
        left=0.14 if not wide else 0.08,
        right=0.985,
        top=0.97,
        bottom=0.11 if not wide else 0.09,
        hspace=0.28,
    )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_svg, bbox_inches="tight")
    fig.savefig(out_png, dpi=600, bbox_inches="tight")
    plt.close(fig)

def load_run(run_dir: Path) -> Tuple[pd.DataFrame, Dict[str, str]]:
    pred_csv = find_surrogate_eval_csv(run_dir)
    ver_csv = find_verification_csv(run_dir)

    pred_df = pd.read_csv(pred_csv)
    ver_df = pd.read_csv(ver_csv)

    merged = merge_predicted_and_verified(pred_df, ver_df)

    meta = {
        "run_dir": str(run_dir),
        "predicted_csv": str(pred_csv),
        "verification_csv": str(ver_csv),
        "n_verified_candidates": str(len(merged)),
    }
    return merged, meta

def main() -> None:
    args = parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    run123, meta123 = load_run(args.run123)
    run321, meta321 = load_run(args.run321)

    stats123 = summarize_run(run123, 123, args.baseline_fitness)
    stats321 = summarize_run(run321, 321, args.baseline_fitness)

    # Save generation statistics
    stats123.to_csv(out / "f2_seed123_statistics.csv", index=False)
    stats321.to_csv(out / "f2_seed321_statistics.csv", index=False)

    combined = pd.concat([stats123, stats321], ignore_index=True)
    combined.to_csv(out / "f2_generation_statistics.csv", index=False)

    summary = {
        "baseline_fitness": args.baseline_fitness,
        "run123": meta123,
        "run321": meta321,
        "seed123_generation_range": [
            int(stats123["generation"].min()),
            int(stats123["generation"].max()),
        ],
        "seed321_generation_range": [
            int(stats321["generation"].min()),
            int(stats321["generation"].max()),
        ],
        "seed123_best_verified_of_predicted_best_max": float(
            stats123["verified_of_predicted_best_reduction"].max()
        ),
        "seed321_best_verified_of_predicted_best_max": float(
            stats321["verified_of_predicted_best_reduction"].max()
        ),
        "seed123_top10_error_mean": float(stats123["top10_mean_error_pp"].mean()),
        "seed321_top10_error_mean": float(stats321["top10_mean_error_pp"].mean()),
    }
    (out / "f2_summary.json").write_text(json.dumps(summary, indent=2))

    pdf_name = "f2_ga_convergence_two_runs_wide.pdf" if args.wide else "f2_ga_convergence_two_runs.pdf"
    svg_name = "f2_ga_convergence_two_runs_wide.svg" if args.wide else "f2_ga_convergence_two_runs.svg"
    png_name = "f2_ga_convergence_two_runs_wide.png" if args.wide else "f2_ga_convergence_two_runs.png"

    make_plot(
        stats123=stats123,
        stats321=stats321,
        out_pdf=out / pdf_name,
        out_svg=out / svg_name,
        out_png=out / png_name,
        wide=args.wide,
    )

    print("Wrote:")
    print(out / pdf_name)
    print(out / svg_name)
    print(out / png_name)
    print(out / "f2_seed123_statistics.csv")
    print(out / "f2_seed321_statistics.csv")
    print(out / "f2_generation_statistics.csv")
    print(out / "f2_summary.json")


if __name__ == "__main__":
    main()