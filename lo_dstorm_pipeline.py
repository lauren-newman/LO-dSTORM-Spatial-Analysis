#!/usr/bin/env python3
"""
Reproducible Python pipeline for LO dSTORM spatial analysis.

The pipeline expects two CSV or Excel files:
1. Membrane clustering results for large oncosome (LO) membrane clusters.
2. Protein clustering results for channels 1 and 2.

Run:
    python lo_dstorm_pipeline.py --membrane membrane.csv --protein proteins.csv

Recommended review workflow:
    python lo_dstorm_pipeline.py --membrane membrane.csv --protein proteins.csv --stage assign
    # Edit outputs/csv/cluster_assignments.csv if needed.
    python lo_dstorm_pipeline.py --membrane membrane.csv --protein proteins.csv \
        --stage analyze --assignments outputs/csv/cluster_assignments.csv
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.stats import kruskal, mannwhitneyu, norm, pearsonr, rankdata, spearmanr
from sklearn.neighbors import NearestNeighbors
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.multitest import multipletests
from tqdm import tqdm

try:
    import plotly.express as px
except ImportError:  # pragma: no cover - optional dependency
    px = None

try:
    from shapely import affinity
    from shapely.geometry import Point
except ImportError as exc:  # pragma: no cover - requirements include shapely
    raise ImportError("Install shapely before running this pipeline.") from exc


# -----------------------------
# User-editable global defaults
# -----------------------------

MIN_LO_LENGTH_NM = 800
MAX_ASSIGNMENT_NORMALIZED_DISTANCE = 1.2
N_SIMULATIONS = 10000
RANDOM_SEED = 42

CHANNEL_MAP = {
    1: "CAV1",
    2: "VDAC1",
}

MORPHOLOGY_COLUMNS = ["skew", "circularity", "density", "area", "rg", "length"]
PROTEIN_MORPHOLOGY_COLUMNS = ["density", "n_localisations", "area", "length", "rg"]
NORMALIZED_DISTANCE_COLUMNS = [
    "distance_norm_length",
    "distance_norm_rg",
    "distance_norm_area",
]


MEMBRANE_ALIASES = {
    "dataset": ["dataset", "dataset_name", "fov", "field_of_view", "microscopy_dataset"],
    "dataset_id": ["dataset_id", "dataset_identifier"],
    "membrane_cluster_id": ["id", "cluster_id", "membrane_cluster_id", "lo_id"],
    "membrane_centroid_x": ["x_centroid", "centroid_x", "x", "x_nm", "x_center"],
    "membrane_centroid_y": ["y_centroid", "centroid_y", "y", "y_nm", "y_center"],
    "skew": ["skew", "skewness"],
    "circularity": ["circularity", "circle_score"],
    "density": ["density", "cluster_density", "density_nm_2", "density_nm2"],
    "area": ["area", "area_nm2", "area_um2"],
    "rg": ["rg", "radius_of_gyration", "radius_gyration", "radius_of_gyration_nm", "r_g"],
    "length": ["length", "length_nm", "major_axis", "major_axis_length"],
    "n_localisations": [
        "number_of_localisations",
        "number_of_localizations",
        "n_localisations",
        "n_localizations",
        "localisations",
        "localizations",
        "count",
    ],
}

PROTEIN_ALIASES = {
    "dataset": ["dataset", "dataset_name", "fov", "field_of_view", "microscopy_dataset"],
    "dataset_id": ["dataset_id", "dataset_identifier"],
    "protein_cluster_id": ["id", "cluster_id", "protein_cluster_id"],
    "protein_centroid_x": ["x_centroid", "centroid_x", "x", "x_nm", "x_center"],
    "protein_centroid_y": ["y_centroid", "centroid_y", "y", "y_nm", "y_center"],
    "channel": ["channel", "ch", "protein_channel", "channel_identifier", "raw_channel_identifier"],
    "density": ["density", "cluster_density", "density_nm_2", "density_nm2"],
    "area": ["area", "area_nm2", "area_um2"],
    "rg": ["rg", "radius_of_gyration", "radius_gyration", "radius_of_gyration_nm", "r_g"],
    "length": ["length", "length_nm", "major_axis", "major_axis_length"],
    "n_localisations": [
        "number_of_localisations",
        "number_of_localizations",
        "n_localisations",
        "n_localizations",
        "localisations",
        "localizations",
        "count",
    ],
}


@dataclass(frozen=True)
class OutputPaths:
    root: Path
    figures: Path
    csv: Path
    logs: Path


def clean_name(value: str) -> str:
    cleaned = value.strip().lower().replace("^", "")
    cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned)
    return re.sub(r"_+", "_", cleaned).strip("_")


def ensure_output_dirs(output_dir: Path) -> OutputPaths:
    figures = output_dir / "figures"
    csv = output_dir / "csv"
    logs = output_dir / "logs"
    for folder in (output_dir, figures, csv, logs):
        folder.mkdir(parents=True, exist_ok=True)
    return OutputPaths(root=output_dir, figures=figures, csv=csv, logs=logs)


def setup_logging(paths: OutputPaths) -> None:
    log_file = paths.logs / "lo_dstorm_pipeline.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)],
        force=True,
    )
    logging.info("Writing logs to %s", log_file)


def load_channel_map(path: Optional[Path]) -> Dict[int, str]:
    if path is None:
        return dict(CHANNEL_MAP)
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    return {int(k): str(v) for k, v in raw.items()}


def find_column(df: pd.DataFrame, aliases: Sequence[str]) -> Optional[str]:
    cleaned = {clean_name(col): col for col in df.columns}
    for alias in aliases:
        if clean_name(alias) in cleaned:
            return cleaned[clean_name(alias)]
    return None


def standardize_columns(
    df: pd.DataFrame,
    aliases: Dict[str, Sequence[str]],
    required: Sequence[str],
    kind: str,
) -> pd.DataFrame:
    rename = {}
    missing = []
    for canonical, choices in aliases.items():
        source = find_column(df, choices)
        if source is None:
            if canonical in required:
                missing.append(canonical)
            continue
        rename[source] = canonical
    if missing:
        raise ValueError(
            f"{kind} input is missing required columns: {missing}. "
            f"Available columns: {list(df.columns)}"
        )
    out = df.rename(columns=rename).copy()
    for col in set(aliases) & set(out.columns):
        if col not in ("dataset", "dataset_id", "membrane_cluster_id", "protein_cluster_id", "channel"):
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def read_table(path: Path) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xlsm", ".xls"):
        return pd.read_excel(path, sheet_name=0)
    if suffix in (".csv", ".txt"):
        return pd.read_csv(path)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    raise ValueError(f"Unsupported input file type: {path.suffix}. Use CSV, TSV, XLS, or XLSX.")


def parse_channel_series(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    needs_text_parse = numeric.isna()
    if needs_text_parse.any():
        extracted = series.astype(str).str.extract(r"(?i)channel\s*(\d+)")[0]
        numeric.loc[needs_text_parse] = pd.to_numeric(extracted.loc[needs_text_parse], errors="coerce")
    return numeric.astype("Int64")


def read_inputs(
    membrane_csv: Path,
    protein_csv: Path,
    channel_map: Dict[int, str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    membrane_raw = read_table(Path(membrane_csv))
    protein_raw = read_table(Path(protein_csv))

    membrane = standardize_columns(
        membrane_raw,
        MEMBRANE_ALIASES,
        required=["membrane_cluster_id", "membrane_centroid_x", "membrane_centroid_y", "area", "length"],
        kind="Membrane",
    )
    protein = standardize_columns(
        protein_raw,
        PROTEIN_ALIASES,
        required=["protein_cluster_id", "protein_centroid_x", "protein_centroid_y", "channel"],
        kind="Protein",
    )

    protein["channel"] = parse_channel_series(protein["channel"])
    protein["protein_identity"] = protein["channel"].map(channel_map).fillna(
        protein["channel"].astype(str).map(lambda value: f"channel_{value}")
    )
    if "dataset" in membrane.columns:
        membrane["dataset"] = membrane["dataset"].astype(str).str.strip()
    if "dataset" in protein.columns:
        protein["dataset"] = protein["dataset"].astype(str).str.strip()

    logging.info("Loaded %d membrane clusters and %d protein clusters", len(membrane), len(protein))
    return membrane, protein


def save_table(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)
    logging.info("Saved %s (%d rows)", path, len(df))


def save_figure(fig: plt.Figure, path_without_ext: Path) -> None:
    png = path_without_ext.with_suffix(".png")
    pdf = path_without_ext.with_suffix(".pdf")
    fig.tight_layout()
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    logging.info("Saved figure %s and %s", png, pdf)


def add_lo_geometry(membrane: pd.DataFrame) -> pd.DataFrame:
    out = membrane.copy()
    out["lo_major_radius"] = pd.to_numeric(out["length"], errors="coerce") / 2.0
    out["lo_minor_radius"] = out.apply(
        lambda row: infer_minor_radius(row.get("area"), row.get("lo_major_radius")),
        axis=1,
    )
    out["lo_boundary_wkt"] = out.apply(
        lambda row: ellipse_polygon_wkt(
            row.get("membrane_centroid_x"),
            row.get("membrane_centroid_y"),
            row.get("lo_major_radius"),
            row.get("lo_minor_radius"),
        ),
        axis=1,
    )
    return out


def lo_group_columns(df: pd.DataFrame) -> List[str]:
    keys = ["membrane_cluster_id"]
    if "dataset" in df.columns:
        keys.insert(0, "dataset")
    return keys


def lo_merge_columns(left: pd.DataFrame, right: pd.DataFrame) -> List[str]:
    keys = ["membrane_cluster_id"]
    if "dataset" in left.columns and "dataset" in right.columns:
        keys.insert(0, "dataset")
    return keys


def infer_minor_radius(area: float, major_radius: float) -> float:
    if not np.isfinite(area) or not np.isfinite(major_radius) or major_radius <= 0:
        return np.nan
    minor = float(area) / (math.pi * float(major_radius))
    if not np.isfinite(minor) or minor <= 0:
        return np.nan
    return minor


def ellipse_polygon_wkt(x: float, y: float, a: float, b: float) -> str:
    if not all(np.isfinite([x, y, a, b])) or a <= 0 or b <= 0:
        return ""
    circle = Point(float(x), float(y)).buffer(1.0, resolution=64)
    ellipse = affinity.scale(circle, xfact=float(a), yfact=float(b), origin=(float(x), float(y)))
    return ellipse.wkt


def stage1_filter_membrane(
    membrane: pd.DataFrame,
    min_lo_length_nm: float,
    paths: OutputPaths,
) -> pd.DataFrame:
    logging.info("Stage 1: filtering membrane clusters")
    filtered = membrane.loc[membrane["length"] >= min_lo_length_nm].copy()
    filtered = add_lo_geometry(filtered)
    save_table(filtered, paths.csv / "filtered_membrane_clusters.csv")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.histplot(membrane["length"].dropna(), bins=40, color="#4c78a8", ax=ax)
    ax.axvline(min_lo_length_nm, color="#d62728", linestyle="--", label=f"filter = {min_lo_length_nm:g} nm")
    ax.set_xlabel("LO length (nm)")
    ax.set_ylabel("Cluster count")
    ax.legend(frameon=False)
    save_figure(fig, paths.figures / "stage1_lo_length_histogram")

    morph = [col for col in MORPHOLOGY_COLUMNS if col in filtered.columns]
    if morph:
        long = filtered[morph].melt(var_name="parameter", value_name="value").dropna()
        fig, ax = plt.subplots(figsize=(max(8, len(morph) * 1.25), 4.8))
        sns.violinplot(data=long, x="parameter", y="value", color="#8ecae6", inner=None, ax=ax)
        sns.stripplot(data=long, x="parameter", y="value", color="black", size=2, alpha=0.45, ax=ax)
        ax.set_xlabel("")
        ax.set_ylabel("Value")
        ax.tick_params(axis="x", rotation=30)
        save_figure(fig, paths.figures / "stage1_lo_morphology_violin")

    logging.info("Retained %d of %d membrane clusters", len(filtered), len(membrane))
    return filtered


def ellipse_coordinates(x: float, y: float, a: float, b: float, n: int = 128) -> Tuple[np.ndarray, np.ndarray]:
    theta = np.linspace(0, 2 * math.pi, n)
    return x + a * np.cos(theta), y + b * np.sin(theta)


def score_assignment(protein_row: pd.Series, membrane_row: pd.Series) -> Dict[str, float]:
    dx = protein_row["protein_centroid_x"] - membrane_row["membrane_centroid_x"]
    dy = protein_row["protein_centroid_y"] - membrane_row["membrane_centroid_y"]
    a = membrane_row["lo_major_radius"]
    b = membrane_row["lo_minor_radius"]
    if not all(np.isfinite([dx, dy, a, b])) or a <= 0 or b <= 0:
        return {"distance": np.nan, "ellipse_distance": np.inf, "inside": False, "score": np.inf}

    distance = float(math.hypot(dx, dy))
    ellipse_distance = float(math.sqrt((dx / a) ** 2 + (dy / b) ** 2))
    inside = ellipse_distance <= 1.0

    protein_area = protein_row.get("area", np.nan)
    lo_area = membrane_row.get("area", np.nan)
    if np.isfinite(protein_area) and np.isfinite(lo_area) and protein_area > 0 and lo_area > 0:
        relative_size = protein_area / lo_area
        size_penalty = 0.15 * abs(math.log10(max(relative_size, 1e-12)))
    else:
        relative_size = np.nan
        size_penalty = 0.0

    score = ellipse_distance + size_penalty
    if inside:
        score -= 0.35
    return {
        "distance": distance,
        "ellipse_distance": ellipse_distance,
        "inside": bool(inside),
        "relative_size": relative_size,
        "score": float(score),
    }


def confidence_category(best: Dict[str, float], margin: float) -> str:
    ellipse_distance = best.get("ellipse_distance", np.inf)
    inside = bool(best.get("inside", False))
    score = best.get("score", np.inf)
    margin = float(margin) if np.isfinite(margin) else np.inf

    if inside and ellipse_distance <= 0.50 and margin >= 0.40:
        return "very high"
    if inside and ellipse_distance <= 0.85 and margin >= 0.20:
        return "high"
    if inside or (ellipse_distance <= 1.10 and score <= 1.20):
        return "medium"
    if ellipse_distance <= 1.50:
        return "low"
    return "very low"


def stage2_assign_proteins(
    membrane: pd.DataFrame,
    protein: pd.DataFrame,
    paths: OutputPaths,
    channel_map: Dict[int, str],
) -> pd.DataFrame:
    logging.info("Stage 2: assigning protein clusters to LO ellipses")
    if membrane.empty:
        raise ValueError("No membrane clusters passed the LO length filter; cannot assign protein clusters.")
    rows = []
    has_dataset_match = "dataset" in membrane.columns and "dataset" in protein.columns
    if has_dataset_match:
        membrane_by_dataset = {
            str(dataset): list(group.to_dict("records"))
            for dataset, group in membrane.groupby("dataset", dropna=False)
        }
        logging.info("Restricting protein assignment to membrane clusters with matching dataset names")
    else:
        membrane_records = list(membrane.to_dict("records"))
        membrane_by_dataset = {}
        logging.warning("Dataset column not found in both inputs; assignment will use all membrane clusters as candidates")
    skipped_no_dataset_match = 0
    for _, protein_row in tqdm(protein.iterrows(), total=len(protein), desc="Assigning proteins"):
        if has_dataset_match:
            protein_dataset = str(protein_row.get("dataset", ""))
            candidate_records = membrane_by_dataset.get(protein_dataset, [])
            if not candidate_records:
                skipped_no_dataset_match += 1
                continue
        else:
            candidate_records = membrane_records

        scored = []
        for membrane_record in candidate_records:
            membrane_row = pd.Series(membrane_record)
            score = score_assignment(protein_row, membrane_row)
            scored.append((score["score"], membrane_row, score))
        scored = sorted(scored, key=lambda item: item[0])
        best_score, best_membrane, best = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else np.inf
        margin = second_score - best_score
        confidence = confidence_category(best, margin)

        row = {
            "include_assignment": True,
            "dataset": protein_row.get("dataset", best_membrane.get("dataset", "")),
            "dataset_id": protein_row.get("dataset_id", best_membrane.get("dataset_id", "")),
            "membrane_cluster_id": best_membrane["membrane_cluster_id"],
            "membrane_centroid_x": best_membrane["membrane_centroid_x"],
            "membrane_centroid_y": best_membrane["membrane_centroid_y"],
            "membrane_skew": best_membrane.get("skew", np.nan),
            "membrane_circularity": best_membrane.get("circularity", np.nan),
            "membrane_density": best_membrane.get("density", np.nan),
            "membrane_area": best_membrane.get("area", np.nan),
            "membrane_rg": best_membrane.get("rg", np.nan),
            "membrane_length": best_membrane.get("length", np.nan),
            "lo_major_radius": best_membrane.get("lo_major_radius", np.nan),
            "lo_minor_radius": best_membrane.get("lo_minor_radius", np.nan),
            "lo_boundary_wkt": best_membrane.get("lo_boundary_wkt", ""),
            "protein_cluster_id": protein_row["protein_cluster_id"],
            "protein_identity": protein_row["protein_identity"],
            "protein_channel": protein_row["channel"],
            "protein_centroid_x": protein_row["protein_centroid_x"],
            "protein_centroid_y": protein_row["protein_centroid_y"],
            "protein_density": protein_row.get("density", np.nan),
            "protein_area": protein_row.get("area", np.nan),
            "protein_rg": protein_row.get("rg", np.nan),
            "protein_length": protein_row.get("length", np.nan),
            "protein_n_localisations": protein_row.get("n_localisations", np.nan),
            "centroid_distance": best["distance"],
            "normalized_centroid_distance": best["ellipse_distance"],
            "inside_estimated_ellipse": best["inside"],
            "relative_lo_size": best.get("relative_size", np.nan),
            "assignment_score": best["score"],
            "assignment_margin": margin,
            "assignment_confidence": confidence,
        }
        rows.append(row)

    if skipped_no_dataset_match:
        logging.warning(
            "Skipped %d protein clusters because no membrane clusters had the same dataset value",
            skipped_no_dataset_match,
        )
    assignments = pd.DataFrame(rows)
    save_table(assignments, paths.csv / "cluster_assignments.csv")
    plot_assignments(membrane, assignments, paths, channel_map)
    maybe_plot_interactive(assignments, paths)
    return assignments


def plot_assignments(
    membrane: pd.DataFrame,
    assignments: pd.DataFrame,
    paths: OutputPaths,
    channel_map: Dict[int, str],
) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    for _, row in membrane.iterrows():
        if not all(np.isfinite([row["membrane_centroid_x"], row["membrane_centroid_y"], row["lo_major_radius"], row["lo_minor_radius"]])):
            continue
        xs, ys = ellipse_coordinates(
            row["membrane_centroid_x"],
            row["membrane_centroid_y"],
            row["lo_major_radius"],
            row["lo_minor_radius"],
        )
        ax.plot(xs, ys, color="#6c757d", linewidth=0.8, alpha=0.35)

    if not assignments.empty:
        sns.scatterplot(
            data=assignments,
            x="protein_centroid_x",
            y="protein_centroid_y",
            hue="protein_identity",
            style="assignment_confidence",
            s=38,
            edgecolor="black",
            linewidth=0.25,
            ax=ax,
        )
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Membrane ellipses with assigned protein clusters")
    ax.set_xlabel("x centroid (nm)")
    ax.set_ylabel("y centroid (nm)")
    ax.legend(loc="best", frameon=True, fontsize=8)
    save_figure(fig, paths.figures / "stage2_assignment_overlay")


def maybe_plot_interactive(assignments: pd.DataFrame, paths: OutputPaths) -> None:
    if px is None or assignments.empty:
        return
    fig = px.scatter(
        assignments,
        x="protein_centroid_x",
        y="protein_centroid_y",
        color="protein_identity",
        symbol="assignment_confidence",
        hover_data=[
            "protein_cluster_id",
            "membrane_cluster_id",
            "assignment_confidence",
            "normalized_centroid_distance",
            "inside_estimated_ellipse",
        ],
        title="Protein-to-LO assignment review",
    )
    html = paths.figures / "stage2_assignment_review_interactive.html"
    fig.write_html(html)
    logging.info("Saved optional interactive assignment review %s", html)


def pause_for_review(assignments_path: Path) -> None:
    message = (
        "\nManual assignment review checkpoint\n"
        f"Edit this file if desired: {assignments_path}\n"
        "You may delete incorrect assignment rows, set include_assignment to false, "
        "or reassign membrane_cluster_id values.\n"
        "Press Enter to reload the CSV and continue..."
    )
    if sys.stdin.isatty():
        input(message)
    else:
        logging.warning("Non-interactive session: continuing without manual assignment pause.")


def filter_assignments_by_membrane_list(assignments: pd.DataFrame, membrane_filter: pd.DataFrame) -> pd.DataFrame:
    if "membrane_cluster_id" not in membrane_filter.columns:
        raise ValueError(
            "The reviewed CSV is not an assignment table and does not contain membrane_cluster_id, "
            "so it cannot be used to filter cluster assignments."
        )

    if "dataset" in assignments.columns and "dataset" in membrane_filter.columns:
        filter_keys = set(
            zip(
                membrane_filter["dataset"].astype(str).str.strip(),
                membrane_filter["membrane_cluster_id"].astype(str),
            )
        )
        keep = pd.Series(
            [
                (str(dataset).strip(), str(mem_id)) in filter_keys
                for dataset, mem_id in zip(assignments["dataset"], assignments["membrane_cluster_id"])
            ],
            index=assignments.index,
        )
    else:
        filter_ids = pd.to_numeric(membrane_filter["membrane_cluster_id"], errors="coerce")
        assignment_ids = pd.to_numeric(assignments["membrane_cluster_id"], errors="coerce")
        keep = assignment_ids.isin(set(filter_ids.dropna()))

        # Fall back to string matching for non-numeric IDs.
        if not keep.any():
            filter_ids_text = set(membrane_filter["membrane_cluster_id"].astype(str))
            keep = assignments["membrane_cluster_id"].astype(str).isin(filter_ids_text)

    filtered = assignments.loc[keep].copy()
    logging.info(
        "Filtered assignment table from %d to %d rows using %d refined membrane IDs",
        len(assignments),
        len(filtered),
        len(filter_keys) if "dataset" in assignments.columns and "dataset" in membrane_filter.columns else membrane_filter["membrane_cluster_id"].nunique(),
    )
    return filtered


def refresh_assignment_geometry(assignments: pd.DataFrame) -> pd.DataFrame:
    required = [
        "protein_centroid_x",
        "protein_centroid_y",
        "membrane_centroid_x",
        "membrane_centroid_y",
        "lo_major_radius",
        "lo_minor_radius",
    ]
    if any(col not in assignments.columns for col in required):
        return assignments

    out = assignments.copy()
    dx = out["protein_centroid_x"] - out["membrane_centroid_x"]
    dy = out["protein_centroid_y"] - out["membrane_centroid_y"]
    out["centroid_distance"] = np.sqrt(dx**2 + dy**2)
    valid = (out["lo_major_radius"] > 0) & (out["lo_minor_radius"] > 0)
    out["normalized_centroid_distance"] = np.nan
    out.loc[valid, "normalized_centroid_distance"] = np.sqrt(
        (dx.loc[valid] / out.loc[valid, "lo_major_radius"]) ** 2
        + (dy.loc[valid] / out.loc[valid, "lo_minor_radius"]) ** 2
    )
    out["inside_estimated_ellipse"] = out["normalized_centroid_distance"] <= 1.0
    return out


def filter_assignments_by_normalized_distance(
    assignments: pd.DataFrame,
    max_normalized_centroid_distance: Optional[float],
) -> pd.DataFrame:
    if max_normalized_centroid_distance is None:
        return assignments
    if "normalized_centroid_distance" not in assignments.columns:
        logging.warning(
            "normalized_centroid_distance is missing; cannot filter assignments by normalized centroid distance"
        )
        return assignments

    before = len(assignments)
    distances = pd.to_numeric(assignments["normalized_centroid_distance"], errors="coerce")
    filtered = assignments.loc[distances <= max_normalized_centroid_distance].copy()
    logging.info(
        "Filtered assignments by normalized_centroid_distance <= %.3g: %d -> %d rows",
        max_normalized_centroid_distance,
        before,
        len(filtered),
    )
    return filtered


def load_refined_assignments(
    path: Path,
    membrane: pd.DataFrame,
    max_normalized_centroid_distance: Optional[float] = MAX_ASSIGNMENT_NORMALIZED_DISTANCE,
) -> pd.DataFrame:
    path = Path(path)
    assignments = pd.read_csv(path)

    if "protein_identity" not in assignments.columns:
        sibling_assignments = path.parent / "cluster_assignments.csv"
        if sibling_assignments.exists():
            logging.info(
                "%s does not contain protein_identity; treating it as a refined membrane list "
                "and filtering %s",
                path,
                sibling_assignments,
            )
            membrane_filter = assignments.copy()
            assignments = pd.read_csv(sibling_assignments)
            assignments = filter_assignments_by_membrane_list(assignments, membrane_filter)
        else:
            raise ValueError(
                f"{path} does not look like a reviewed assignment table because it is missing "
                "'protein_identity'. If this is a refined membrane-cluster list, keep it in the "
                "same folder as cluster_assignments.csv or pass cluster_assignments.csv directly."
            )

    # Empty dataset labels in single-FOV CSVs are read as NaN; groupby drops NaN.
    if "dataset" in assignments.columns:
        assignments["dataset"] = assignments["dataset"].fillna("").astype(str).str.strip()

    if "include_assignment" in assignments.columns:
        include = assignments["include_assignment"].astype(str).str.lower().isin(["true", "1", "yes", "y"])
        assignments = assignments.loc[include].copy()

    # Refresh LO morphology after manual membrane_cluster_id reassignment.
    mem_cols = [
        "membrane_cluster_id",
        "membrane_centroid_x",
        "membrane_centroid_y",
        "skew",
        "circularity",
        "density",
        "area",
        "rg",
        "length",
        "lo_major_radius",
        "lo_minor_radius",
        "lo_boundary_wkt",
    ]
    for optional_col in ("dataset",):
        if optional_col in membrane.columns and optional_col not in mem_cols:
            mem_cols.insert(0, optional_col)
    # Optional morphology fields remain missing rather than preventing analysis.
    mem_lookup = membrane.reindex(columns=mem_cols).copy()
    mem_lookup = mem_lookup.rename(
        columns={
            "skew": "membrane_skew_refreshed",
            "circularity": "membrane_circularity_refreshed",
            "density": "membrane_density_refreshed",
            "area": "membrane_area_refreshed",
            "rg": "membrane_rg_refreshed",
            "length": "membrane_length_refreshed",
        }
    )
    assignments = assignments.drop(
        columns=[
            col
            for col in [
                "membrane_centroid_x",
                "membrane_centroid_y",
                "lo_major_radius",
                "lo_minor_radius",
                "lo_boundary_wkt",
            ]
            if col in assignments.columns
        ],
        errors="ignore",
    )
    merge_cols = lo_merge_columns(assignments, mem_lookup)
    assignments = assignments.merge(mem_lookup, on=merge_cols, how="left")
    refresh_map = {
        "membrane_skew_refreshed": "membrane_skew",
        "membrane_circularity_refreshed": "membrane_circularity",
        "membrane_density_refreshed": "membrane_density",
        "membrane_area_refreshed": "membrane_area",
        "membrane_rg_refreshed": "membrane_rg",
        "membrane_length_refreshed": "membrane_length",
    }
    for source, target in refresh_map.items():
        if source in assignments.columns:
            assignments[target] = assignments[source]
            assignments = assignments.drop(columns=[source])

    assignments = refresh_assignment_geometry(assignments)
    assignments = filter_assignments_by_normalized_distance(
        assignments,
        max_normalized_centroid_distance,
    )

    logging.info("Loaded %d reviewed assignments from %s", len(assignments), path)
    return assignments


def stage3_filter_los(assignments: pd.DataFrame, paths: OutputPaths) -> Tuple[pd.DataFrame, pd.DataFrame]:
    logging.info("Stage 3: filtering LOs for spatial analysis")
    required_cols = {"membrane_cluster_id", "protein_identity"}
    missing = sorted(required_cols - set(assignments.columns))
    if missing:
        raise ValueError(
            f"Stage 3 requires a protein assignment table, but these columns are missing: {missing}. "
            "Use cluster_assignments.csv or a refined assignment CSV that still contains protein-level rows."
        )
    group_cols = lo_group_columns(assignments)
    summary = (
        assignments.groupby(group_cols + ["protein_identity"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    protein_cols = [col for col in summary.columns if col not in group_cols]
    summary["total_protein_cluster_count"] = summary[protein_cols].sum(axis=1)
    summary = summary.rename(columns={col: f"{col}_cluster_count" for col in protein_cols})

    lo_morph_cols = [
        "membrane_cluster_id",
        "membrane_centroid_x",
        "membrane_centroid_y",
        "membrane_skew",
        "membrane_circularity",
        "membrane_density",
        "membrane_area",
        "membrane_rg",
        "membrane_length",
        "lo_major_radius",
        "lo_minor_radius",
    ]
    if "dataset" in assignments.columns:
        lo_morph_cols.insert(0, "dataset")
    lo_morph = assignments.drop_duplicates(group_cols)[lo_morph_cols]
    summary = summary.merge(lo_morph, on=group_cols, how="left")
    save_table(summary, paths.csv / "LO_cluster_count_summary.csv")

    retained_keys = summary.loc[summary["total_protein_cluster_count"] >= 2, group_cols]
    retained = assignments.merge(retained_keys, on=group_cols, how="inner")
    logging.info("Retained %d LOs for spatial analysis", retained[group_cols].drop_duplicates().shape[0])
    return retained, summary


def get_channel_names(channel_map: Dict[int, str]) -> Tuple[str, str]:
    keys = sorted(channel_map)
    if len(keys) < 2:
        raise ValueError("CHANNEL_MAP must define at least two channels.")
    return channel_map[keys[0]], channel_map[keys[1]]


def pair_type_label(protein_a: str, protein_b: str, ch1_name: str, ch2_name: str) -> str:
    if protein_a == ch1_name and protein_b == ch1_name:
        return "ch1-ch1"
    if protein_a == ch2_name and protein_b == ch2_name:
        return "ch2-ch2"
    return "ch1-ch2"


def stage4_pairwise_distances(
    assignments: pd.DataFrame,
    paths: OutputPaths,
    channel_map: Dict[int, str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    logging.info("Stage 4: pairwise and nearest-neighbor distances")
    ch1_name, ch2_name = get_channel_names(channel_map)
    pair_rows = []
    nn_rows = []
    group_cols = lo_group_columns(assignments)

    for _, group in assignments.groupby(group_cols):
        points = group[["protein_cluster_id", "protein_identity", "protein_centroid_x", "protein_centroid_y"]].dropna()
        lo_info = group.iloc[0].to_dict()
        lo_id = lo_info["membrane_cluster_id"]
        for idx_a, idx_b in itertools.combinations(points.index, 2):
            a = points.loc[idx_a]
            b = points.loc[idx_b]
            identities = sorted([a["protein_identity"], b["protein_identity"]])
            if set(identities) == {ch1_name, ch2_name}:
                pair_type = "ch1-ch2"
            else:
                pair_type = pair_type_label(identities[0], identities[1], ch1_name, ch2_name)
            distance = math.hypot(
                a["protein_centroid_x"] - b["protein_centroid_x"],
                a["protein_centroid_y"] - b["protein_centroid_y"],
            )
            pair_rows.append(distance_record(lo_id, pair_type, a, b, distance, lo_info))

        nn_rows.extend(nearest_neighbor_records(lo_id, points, lo_info, ch1_name, ch2_name))

    pairwise = pd.DataFrame(pair_rows)
    nearest = pd.DataFrame(nn_rows)
    save_table(pairwise, paths.csv / "pairwise_distances.csv")
    save_table(nearest, paths.csv / "nearest_neighbor_distances.csv")
    return pairwise, nearest


def distance_record(
    lo_id: object,
    pair_type: str,
    a: pd.Series,
    b: pd.Series,
    distance: float,
    lo_info: Dict[str, object],
) -> Dict[str, object]:
    return {
        "dataset": lo_info.get("dataset", ""),
        "membrane_cluster_id": lo_id,
        "pair_type": pair_type,
        "cluster_id_1": a["protein_cluster_id"],
        "cluster_id_2": b["protein_cluster_id"],
        "protein_identity_1": a["protein_identity"],
        "protein_identity_2": b["protein_identity"],
        "raw_distance": distance,
        "membrane_skew": lo_info.get("membrane_skew", np.nan),
        "membrane_circularity": lo_info.get("membrane_circularity", np.nan),
        "membrane_density": lo_info.get("membrane_density", np.nan),
        "membrane_area": lo_info.get("membrane_area", np.nan),
        "membrane_rg": lo_info.get("membrane_rg", np.nan),
        "membrane_length": lo_info.get("membrane_length", np.nan),
    }


def nearest_neighbor_records(
    lo_id: object,
    points: pd.DataFrame,
    lo_info: Dict[str, object],
    ch1_name: str,
    ch2_name: str,
) -> List[Dict[str, object]]:
    rows = []
    for pair_type, identity_a, identity_b in [
        ("ch1-ch1", ch1_name, ch1_name),
        ("ch2-ch2", ch2_name, ch2_name),
        ("ch1-ch2", ch1_name, ch2_name),
    ]:
        source = points.loc[points["protein_identity"] == identity_a].copy()
        target = points.loc[points["protein_identity"] == identity_b].copy()
        if source.empty or target.empty:
            continue
        if identity_a == identity_b and len(source) < 2:
            continue

        source_xy = source[["protein_centroid_x", "protein_centroid_y"]].to_numpy(float)
        target_xy = target[["protein_centroid_x", "protein_centroid_y"]].to_numpy(float)
        if identity_a == identity_b:
            neighbors = NearestNeighbors(n_neighbors=2).fit(target_xy)
            distances, indices = neighbors.kneighbors(source_xy)
            nn_distances = distances[:, 1]
            nn_indices = indices[:, 1]
        else:
            neighbors = NearestNeighbors(n_neighbors=1).fit(target_xy)
            distances, indices = neighbors.kneighbors(source_xy)
            nn_distances = distances[:, 0]
            nn_indices = indices[:, 0]

        target_ids = target["protein_cluster_id"].to_numpy()
        for source_id, distance, target_index in zip(source["protein_cluster_id"], nn_distances, nn_indices):
            rows.append(
                {
                    "dataset": lo_info.get("dataset", ""),
                    "membrane_cluster_id": lo_id,
                    "pair_type": pair_type,
                    "source_cluster_id": source_id,
                    "nearest_cluster_id": target_ids[target_index],
                    "nearest_neighbor_distance": float(distance),
                    "membrane_skew": lo_info.get("membrane_skew", np.nan),
                    "membrane_circularity": lo_info.get("membrane_circularity", np.nan),
                    "membrane_density": lo_info.get("membrane_density", np.nan),
                    "membrane_area": lo_info.get("membrane_area", np.nan),
                    "membrane_rg": lo_info.get("membrane_rg", np.nan),
                    "membrane_length": lo_info.get("membrane_length", np.nan),
                }
            )
    return rows


def normalize_distances(distances: pd.DataFrame, distance_col: str, paths: OutputPaths, filename: str) -> pd.DataFrame:
    out = distances.copy()
    if out.empty:
        save_table(out, paths.csv / filename)
        return out
    out["distance_norm_length"] = out[distance_col] / out["membrane_length"]
    out["distance_norm_rg"] = out[distance_col] / out["membrane_rg"]
    out["distance_norm_area"] = out[distance_col] / np.sqrt(out["membrane_area"])
    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    save_table(out, paths.csv / filename)
    return out


def stage5_normalize_distances(
    pairwise: pd.DataFrame,
    nearest: pd.DataFrame,
    paths: OutputPaths,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    logging.info("Stage 5: distance normalization")
    pairwise_norm = normalize_distances(pairwise, "raw_distance", paths, "pairwise_distances_normalized.csv")
    nearest_norm = normalize_distances(nearest, "nearest_neighbor_distance", paths, "nearest_neighbor_distances_normalized.csv")
    return pairwise_norm, nearest_norm


def stage6_visualize_and_test(pairwise: pd.DataFrame, paths: OutputPaths) -> None:
    logging.info("Stage 6: distance visualization and statistics")
    if pairwise.empty:
        save_table(pd.DataFrame(), paths.csv / "descriptive_statistics.csv")
        save_table(pd.DataFrame(), paths.csv / "statistical_tests.csv")
        return

    metrics = ["raw_distance"] + NORMALIZED_DISTANCE_COLUMNS
    available = [metric for metric in metrics if metric in pairwise.columns]
    stats_rows = []
    for metric in available:
        desc = pairwise.groupby("pair_type")[metric].describe().reset_index()
        desc.insert(0, "metric", metric)
        stats_rows.append(desc)
        plot_violin_with_median(pairwise, "pair_type", metric, paths.figures / f"stage6_{metric}_violin")
    descriptive = pd.concat(stats_rows, ignore_index=True) if stats_rows else pd.DataFrame()
    save_table(descriptive, paths.csv / "descriptive_statistics.csv")

    tests = []
    for metric in available:
        tests.extend(kruskal_and_dunn(pairwise, group_col="pair_type", value_col=metric))
    save_table(pd.DataFrame(tests), paths.csv / "statistical_tests.csv")
    plot_stacked_histogram(pairwise, paths)


def plot_violin_with_median(data: pd.DataFrame, group_col: str, value_col: str, path: Path) -> None:
    plot_data = data[[group_col, value_col]].dropna()
    if plot_data.empty:
        return
    order = sorted(plot_data[group_col].unique())
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    sns.violinplot(data=plot_data, x=group_col, y=value_col, order=order, inner=None, color="#b7d7e8", ax=ax)
    sns.stripplot(data=plot_data, x=group_col, y=value_col, order=order, color="black", size=2.2, alpha=0.45, ax=ax)
    medians = plot_data.groupby(group_col)[value_col].median()
    for i, group in enumerate(order):
        if group in medians:
            ax.hlines(medians[group], i - 0.28, i + 0.28, colors="red", linestyles="--", linewidth=1.5)
    ax.set_xlabel("")
    ax.set_ylabel(value_col.replace("_", " "))
    save_figure(fig, path)


def kruskal_and_dunn(data: pd.DataFrame, group_col: str, value_col: str) -> List[Dict[str, object]]:
    clean = data[[group_col, value_col]].dropna()
    groups = [(name, grp[value_col].to_numpy(float)) for name, grp in clean.groupby(group_col) if len(grp) > 0]
    rows = []
    if len(groups) < 2:
        return rows

    stat, pvalue = kruskal(*[values for _, values in groups])
    rows.append(
        {
            "metric": value_col,
            "test": "Kruskal-Wallis",
            "group_1": "all",
            "group_2": "",
            "statistic": stat,
            "p_value": pvalue,
            "p_value_adjusted": pvalue,
            "correction": "",
            "n": len(clean),
        }
    )
    rows.extend(dunn_posthoc(clean, group_col, value_col))
    return rows


def dunn_posthoc(data: pd.DataFrame, group_col: str, value_col: str) -> List[Dict[str, object]]:
    clean = data[[group_col, value_col]].dropna().copy()
    clean["rank"] = rankdata(clean[value_col].to_numpy(float))
    n_total = len(clean)
    tie_counts = clean[value_col].value_counts()
    tie_correction = 1.0 - ((tie_counts**3 - tie_counts).sum() / (n_total**3 - n_total)) if n_total > 1 else 1.0
    if tie_correction <= 0:
        tie_correction = 1.0

    group_stats = clean.groupby(group_col).agg(mean_rank=("rank", "mean"), n=("rank", "size"))
    comparisons = []
    pvalues = []
    for g1, g2 in itertools.combinations(group_stats.index, 2):
        r1, n1 = group_stats.loc[g1, ["mean_rank", "n"]]
        r2, n2 = group_stats.loc[g2, ["mean_rank", "n"]]
        se = math.sqrt((n_total * (n_total + 1) / 12.0) * tie_correction * (1.0 / n1 + 1.0 / n2))
        z = (r1 - r2) / se if se > 0 else np.nan
        p = 2 * norm.sf(abs(z)) if np.isfinite(z) else np.nan
        comparisons.append((g1, g2, z, p, int(n1 + n2)))
        pvalues.append(p)

    valid_pvalues = [p for p in pvalues if np.isfinite(p)]
    adjusted = [np.nan] * len(pvalues)
    if valid_pvalues:
        _, corrected, _, _ = multipletests(valid_pvalues, method="holm")
        correction_iter = iter(corrected)
        adjusted = [next(correction_iter) if np.isfinite(p) else np.nan for p in pvalues]

    rows = []
    for (g1, g2, z, p, n), p_adj in zip(comparisons, adjusted):
        rows.append(
            {
                "metric": value_col,
                "test": "Dunn post-hoc",
                "group_1": g1,
                "group_2": g2,
                "statistic": z,
                "p_value": p,
                "p_value_adjusted": p_adj,
                "correction": "Holm",
                "n": n,
            }
        )
    return rows


def plot_stacked_histogram(pairwise: pd.DataFrame, paths: OutputPaths) -> None:
    data = pairwise[["pair_type", "raw_distance"]].dropna()
    if data.empty:
        return
    max_distance = max(100, math.ceil(data["raw_distance"].max() / 100.0) * 100)
    bins = np.arange(0, max_distance + 100, 100)
    colors = {"ch1-ch1": "#d62728", "ch2-ch2": "#f2c94c", "ch1-ch2": "#7b2cbf"}
    fig, ax = plt.subplots(figsize=(8, 4.8))
    hist_data = [data.loc[data["pair_type"] == pair, "raw_distance"] for pair in colors]
    weights = [np.ones(len(values)) * 100.0 / len(data) for values in hist_data]
    ax.hist(hist_data, bins=bins, stacked=True, label=list(colors), color=list(colors.values()), weights=weights)
    ax.set_xlabel("Raw distance (nm)")
    ax.set_ylabel("Relative frequency (%)")
    ax.legend(frameon=False)
    save_figure(fig, paths.figures / "stage6_stacked_histogram_100nm_bins")


def stage7_correlations(pairwise: pd.DataFrame, paths: OutputPaths) -> None:
    logging.info("Stage 7: normalized distance correlations with LO morphology")
    if pairwise.empty:
        save_table(pd.DataFrame(), paths.csv / "correlation_results.csv")
        return
    rows = []
    morphology = [f"membrane_{col}" for col in MORPHOLOGY_COLUMNS if f"membrane_{col}" in pairwise.columns]
    metrics = [col for col in NORMALIZED_DISTANCE_COLUMNS if col in pairwise.columns]
    for pair_type, subset in pairwise.groupby("pair_type"):
        for metric in metrics:
            for morph in morphology:
                rows.extend(correlation_rows(subset, metric, morph, pair_type=pair_type))
        plot_correlation_heatmap(subset, metrics + morphology, paths.figures / f"stage7_{pair_type}_upper_triangle_heatmap")
    save_table(pd.DataFrame(rows), paths.csv / "correlation_results.csv")


def correlation_rows(
    data: pd.DataFrame,
    x_col: str,
    y_col: str,
    pair_type: str = "",
    channel: str = "",
) -> List[Dict[str, object]]:
    clean = data[[x_col, y_col]].dropna()
    rows = []
    for method, func in [("Pearson", pearsonr), ("Spearman", spearmanr)]:
        if len(clean) < 3 or clean[x_col].nunique() < 2 or clean[y_col].nunique() < 2:
            r, p = np.nan, np.nan
        else:
            r, p = func(clean[x_col], clean[y_col])
        rows.append(
            {
                "pair_type": pair_type,
                "channel": channel,
                "x": x_col,
                "y": y_col,
                "method": method,
                "r": r,
                "p_value": p,
                "n": len(clean),
            }
        )
    return rows


def plot_correlation_heatmap(data: pd.DataFrame, columns: Sequence[str], path: Path) -> None:
    available = [col for col in columns if col in data.columns]
    clean = data[available].dropna(how="all")
    if len(available) < 2 or clean.empty:
        return
    corr = clean.corr(method="spearman", numeric_only=True)
    mask = np.tril(np.ones_like(corr, dtype=bool), k=-1)
    fig, ax = plt.subplots(figsize=(max(6, len(corr) * 0.7), max(5, len(corr) * 0.6)))
    sns.heatmap(corr, mask=mask, cmap="vlag", vmin=-1, vmax=1, center=0, annot=True, fmt=".2f", ax=ax)
    ax.set_title("Spearman correlation")
    save_figure(fig, path)


def stage8_protein_morphology(assignments: pd.DataFrame, paths: OutputPaths) -> None:
    logging.info("Stage 8: protein cluster morphology analysis")
    if assignments.empty:
        save_table(pd.DataFrame(), paths.csv / "protein_cluster_statistics.csv")
        save_table(pd.DataFrame(), paths.csv / "protein_lo_morphology_correlations.csv")
        return
    protein_cols = [f"protein_{col}" for col in PROTEIN_MORPHOLOGY_COLUMNS if f"protein_{col}" in assignments.columns]
    stats_rows = []
    if protein_cols:
        for metric in protein_cols:
            plot_violin_with_median(assignments, "protein_identity", metric, paths.figures / f"stage8_{metric}_by_channel")
            stats_rows.extend(mann_whitney_by_channel(assignments, metric))
    save_table(pd.DataFrame(stats_rows), paths.csv / "protein_cluster_statistics.csv")

    morphology = [f"membrane_{col}" for col in MORPHOLOGY_COLUMNS if f"membrane_{col}" in assignments.columns]
    corr_rows = []
    for channel, subset in assignments.groupby("protein_identity"):
        for protein_metric in protein_cols:
            for lo_metric in morphology:
                corr_rows.extend(correlation_rows(subset, protein_metric, lo_metric, channel=channel))
        plot_correlation_heatmap(
            subset,
            protein_cols + morphology,
            paths.figures / f"stage8_{safe_filename(channel)}_protein_lo_heatmap",
        )
        plot_protein_lo_scatter_grid(subset, protein_cols, morphology, channel, paths)
    save_table(pd.DataFrame(corr_rows), paths.csv / "protein_lo_morphology_correlations.csv")


def mann_whitney_by_channel(data: pd.DataFrame, value_col: str) -> List[Dict[str, object]]:
    clean = data[["protein_identity", value_col]].dropna()
    groups = [(name, grp[value_col].to_numpy(float)) for name, grp in clean.groupby("protein_identity")]
    rows = []
    if len(groups) < 2:
        return rows
    for (g1, v1), (g2, v2) in itertools.combinations(groups, 2):
        if len(v1) == 0 or len(v2) == 0:
            continue
        stat, p = mannwhitneyu(v1, v2, alternative="two-sided")
        rows.append(
            {
                "metric": value_col,
                "test": "Mann-Whitney U",
                "group_1": g1,
                "group_2": g2,
                "statistic": stat,
                "p_value": p,
                "n_1": len(v1),
                "n_2": len(v2),
            }
        )
    return rows


def safe_filename(value: object) -> str:
    return clean_name(str(value)).replace("__", "_")


def plot_protein_lo_scatter_grid(
    subset: pd.DataFrame,
    protein_cols: Sequence[str],
    morphology: Sequence[str],
    channel: str,
    paths: OutputPaths,
) -> None:
    if not protein_cols or not morphology:
        return
    selected_y = list(protein_cols[: min(3, len(protein_cols))])
    selected_x = [col for col in ["membrane_length", "membrane_area", "membrane_rg"] if col in morphology]
    if not selected_x:
        selected_x = list(morphology[: min(3, len(morphology))])

    fig, axes = plt.subplots(len(selected_y), len(selected_x), figsize=(4 * len(selected_x), 3.3 * len(selected_y)), squeeze=False)
    for row_i, y_col in enumerate(selected_y):
        for col_i, x_col in enumerate(selected_x):
            ax = axes[row_i][col_i]
            clean = subset[[x_col, y_col]].dropna()
            sns.scatterplot(data=clean, x=x_col, y=y_col, s=24, alpha=0.65, ax=ax)
            if len(clean) >= 5 and clean[x_col].nunique() > 1:
                smoothed = lowess(clean[y_col], clean[x_col], frac=0.6, return_sorted=True)
                ax.plot(smoothed[:, 0], smoothed[:, 1], color="red", linewidth=1.3)
            ax.set_xlabel(x_col.replace("_", " "))
            ax.set_ylabel(y_col.replace("_", " "))
    fig.suptitle(f"{channel}: protein morphology vs LO morphology", y=1.02)
    save_figure(fig, paths.figures / f"stage8_{safe_filename(channel)}_scatter_grid")


def stage9_counts_vs_morphology(summary: pd.DataFrame, paths: OutputPaths) -> None:
    logging.info("Stage 9: protein cluster counts vs LO morphology")
    out = summary.copy()
    if out.empty:
        save_table(out, paths.csv / "LO_cluster_density_summary.csv")
        save_table(pd.DataFrame(), paths.csv / "LO_cluster_count_correlations.csv")
        return
    out["protein_cluster_density"] = out["total_protein_cluster_count"] / out["membrane_area"]
    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    save_table(out, paths.csv / "LO_cluster_density_summary.csv")

    rows = []
    comparisons = [
        ("membrane_length", "total_protein_cluster_count"),
        ("membrane_area", "total_protein_cluster_count"),
        ("membrane_rg", "total_protein_cluster_count"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    rng = np.random.default_rng(RANDOM_SEED)
    for ax, (x_col, y_col) in zip(axes, comparisons):
        clean = out[[x_col, y_col]].dropna()
        if clean.empty:
            ax.set_axis_off()
            continue
        y_jitter = clean[y_col] + rng.normal(0, 0.05, len(clean))
        ax.scatter(clean[x_col], y_jitter, s=28, alpha=0.65, color="#2a9d8f")
        if len(clean) >= 5 and clean[x_col].nunique() > 1:
            smoothed = lowess(clean[y_col], clean[x_col], frac=0.65, return_sorted=True)
            ax.plot(smoothed[:, 0], smoothed[:, 1], color="#d62728", linewidth=1.6)
        ax.set_xlabel(x_col.replace("_", " "))
        ax.set_ylabel("total protein clusters")
        if len(clean) >= 3 and clean[x_col].nunique() > 1 and clean[y_col].nunique() > 1:
            r, p = spearmanr(clean[x_col], clean[y_col])
        else:
            r, p = np.nan, np.nan
        rows.append({"x": x_col, "y": y_col, "method": "Spearman", "r": r, "p_value": p, "n": len(clean)})
    save_figure(fig, paths.figures / "stage9_counts_vs_lo_morphology")
    save_table(pd.DataFrame(rows), paths.csv / "LO_cluster_count_correlations.csv")


def random_points_in_ellipse(
    rng: np.random.Generator,
    n: int,
    center_x: float,
    center_y: float,
    a: float,
    b: float,
) -> np.ndarray:
    theta = rng.uniform(0, 2 * math.pi, n)
    radius = np.sqrt(rng.uniform(0, 1, n))
    x = center_x + a * radius * np.cos(theta)
    y = center_y + b * radius * np.sin(theta)
    return np.column_stack([x, y])


def distances_for_pair(points_a: np.ndarray, points_b: np.ndarray, same: bool) -> np.ndarray:
    if same:
        if len(points_a) < 2:
            return np.array([])
        return pdist(points_a)
    if len(points_a) == 0 or len(points_b) == 0:
        return np.array([])
    return cdist(points_a, points_b).ravel()


def mean_nearest_neighbor(points_a: np.ndarray, points_b: np.ndarray, same: bool) -> float:
    if same:
        if len(points_a) < 2:
            return np.nan
        dmat = squareform(pdist(points_a))
        np.fill_diagonal(dmat, np.nan)
        return float(np.nanmean(np.nanmin(dmat, axis=1)))
    if len(points_a) == 0 or len(points_b) == 0:
        return np.nan
    dmat = cdist(points_a, points_b)
    return float(np.mean(np.min(dmat, axis=1)))


def stage10_randomization(
    assignments: pd.DataFrame,
    paths: OutputPaths,
    channel_map: Dict[int, str],
    n_simulations: int,
    random_seed: int,
    save_null_distributions: bool,
) -> None:
    logging.info("Stage 10: randomization testing with %d simulations per LO", n_simulations)
    if assignments.empty:
        save_table(pd.DataFrame(), paths.csv / "randomization_results.csv")
        save_table(pd.DataFrame(), paths.csv / "randomization_summary.csv")
        return
    ch1_name, ch2_name = get_channel_names(channel_map)
    rng = np.random.default_rng(random_seed)
    result_rows = []
    null_rows = []
    group_cols = lo_group_columns(assignments)

    iterator = tqdm(assignments.groupby(group_cols), desc="Randomizing LOs")
    for _, group in iterator:
        lo = group.iloc[0]
        lo_id = lo["membrane_cluster_id"]
        center_x = lo["membrane_centroid_x"]
        center_y = lo["membrane_centroid_y"]
        a = lo["lo_major_radius"]
        b = lo["lo_minor_radius"]
        if not all(np.isfinite([center_x, center_y, a, b])) or a <= 0 or b <= 0:
            continue

        observed_points = {
            ch1_name: group.loc[group["protein_identity"] == ch1_name, ["protein_centroid_x", "protein_centroid_y"]].to_numpy(float),
            ch2_name: group.loc[group["protein_identity"] == ch2_name, ["protein_centroid_x", "protein_centroid_y"]].to_numpy(float),
        }
        pairs = [
            ("ch1-ch1", ch1_name, ch1_name, True),
            ("ch2-ch2", ch2_name, ch2_name, True),
            ("ch1-ch2", ch1_name, ch2_name, False),
        ]
        observed = {}
        for pair_type, name_a, name_b, same in pairs:
            distances = distances_for_pair(observed_points[name_a], observed_points[name_b], same=same)
            nn = mean_nearest_neighbor(observed_points[name_a], observed_points[name_b], same=same)
            observed[pair_type] = {
                "mean_distance": float(np.mean(distances)) if len(distances) else np.nan,
                "median_distance": float(np.median(distances)) if len(distances) else np.nan,
                "nearest_neighbor_distance": nn,
            }

        simulations = {
            pair_type: {"mean_distance": [], "median_distance": [], "nearest_neighbor_distance": []}
            for pair_type, *_ in pairs
        }
        counts = {name: len(points) for name, points in observed_points.items()}
        for sim_index in range(n_simulations):
            sim_points = {
                name: random_points_in_ellipse(rng, count, center_x, center_y, a, b)
                for name, count in counts.items()
            }
            for pair_type, name_a, name_b, same in pairs:
                distances = distances_for_pair(sim_points[name_a], sim_points[name_b], same=same)
                nn = mean_nearest_neighbor(sim_points[name_a], sim_points[name_b], same=same)
                sim_mean = float(np.mean(distances)) if len(distances) else np.nan
                sim_median = float(np.median(distances)) if len(distances) else np.nan
                simulations[pair_type]["mean_distance"].append(sim_mean)
                simulations[pair_type]["median_distance"].append(sim_median)
                simulations[pair_type]["nearest_neighbor_distance"].append(nn)

        for pair_type in simulations:
            for metric, sim_values in simulations[pair_type].items():
                sim_array = np.asarray(sim_values, dtype=float)
                sim_array = sim_array[np.isfinite(sim_array)]
                obs = observed[pair_type][metric]
                if not np.isfinite(obs) or len(sim_array) == 0:
                    continue
                pvalue = (1 + np.sum(sim_array <= obs)) / (1 + len(sim_array))
                result_rows.append(
                    {
                        "dataset": lo.get("dataset", ""),
                        "membrane_cluster_id": lo_id,
                        "pair_type": pair_type,
                        "metric": metric,
                        "observed_distance": obs,
                        "simulated_mean_distance": float(np.mean(sim_array)),
                        "simulated_median_distance": float(np.median(sim_array)),
                        "simulated_q025": float(np.quantile(sim_array, 0.025)),
                        "simulated_q975": float(np.quantile(sim_array, 0.975)),
                        "enrichment_ratio": obs / float(np.mean(sim_array)) if np.mean(sim_array) != 0 else np.nan,
                        "p_value": pvalue,
                        "n_simulations": len(sim_array),
                    }
                )
                if save_null_distributions:
                    null_rows.extend(
                        {
                            "membrane_cluster_id": lo_id,
                            "dataset": lo.get("dataset", ""),
                            "pair_type": pair_type,
                            "metric": metric,
                            "simulation_index": idx,
                            "simulated_distance": value,
                        }
                        for idx, value in enumerate(sim_array)
                    )

    results = pd.DataFrame(result_rows)
    save_table(results, paths.csv / "randomization_results.csv")
    if null_rows:
        save_table(pd.DataFrame(null_rows), paths.csv / "randomization_null_distributions.csv")
    summary = summarize_randomization(results)
    save_table(summary, paths.csv / "randomization_summary.csv")
    plot_randomization(results, paths)


def summarize_randomization(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return pd.DataFrame()
    out = results.copy()
    if "dataset" in out.columns:
        out["lo_key"] = out["dataset"].astype(str) + "::" + out["membrane_cluster_id"].astype(str)
    else:
        out["lo_key"] = out["membrane_cluster_id"].astype(str)
    return (
        out.assign(significant=out["p_value"] < 0.05)
        .groupby(["pair_type", "metric"])
        .agg(
            n_los=("lo_key", "nunique"),
            mean_enrichment_ratio=("enrichment_ratio", "mean"),
            median_enrichment_ratio=("enrichment_ratio", "median"),
            percentage_los_p_lt_0_05=("significant", lambda x: 100 * np.mean(x)),
        )
        .reset_index()
    )


def plot_randomization(results: pd.DataFrame, paths: OutputPaths) -> None:
    if results.empty:
        return
    for metric, subset in results.groupby("metric"):
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
        plot_df = subset.melt(
            id_vars=["membrane_cluster_id", "pair_type"],
            value_vars=["observed_distance", "simulated_mean_distance"],
            var_name="distribution",
            value_name="distance",
        )
        sns.violinplot(data=plot_df, x="pair_type", y="distance", hue="distribution", split=False, ax=axes[0])
        axes[0].set_title(f"Observed vs simulated: {metric}")
        axes[0].set_xlabel("")

        sns.histplot(data=subset, x="enrichment_ratio", hue="pair_type", element="step", stat="density", common_norm=False, ax=axes[1])
        axes[1].axvline(1.0, color="black", linestyle="--", linewidth=1)
        axes[1].set_title("Enrichment ratios")

        for pair_type, group in subset.groupby("pair_type"):
            observed_sorted = np.sort(group["observed_distance"].dropna().to_numpy(float))
            simulated_sorted = np.sort(group["simulated_mean_distance"].dropna().to_numpy(float))
            n = min(len(observed_sorted), len(simulated_sorted))
            if n:
                axes[2].scatter(simulated_sorted[:n], observed_sorted[:n], s=20, alpha=0.7, label=pair_type)
        axes[2].set_xlabel("Simulated quantiles")
        axes[2].set_ylabel("Observed quantiles")
        axes[2].set_title("QQ-style comparison")
        axes[2].legend(frameon=False)
        save_figure(fig, paths.figures / f"stage10_randomization_{safe_filename(metric)}")


def run_pipeline(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    paths = ensure_output_dirs(output_dir)
    setup_logging(paths)

    channel_map = load_channel_map(Path(args.channel_map) if args.channel_map else None)
    membrane, protein = read_inputs(Path(args.membrane), Path(args.protein), channel_map)
    filtered_membrane = stage1_filter_membrane(membrane, args.min_lo_length_nm, paths)

    assignments_path = Path(args.assignments) if args.assignments else paths.csv / "cluster_assignments.csv"

    if args.stage in ("assign", "all"):
        stage2_assign_proteins(filtered_membrane, protein, paths, channel_map)
        if args.stage == "assign":
            logging.info("Assignment stage complete. Review %s before downstream analysis.", paths.csv / "cluster_assignments.csv")
            return
        if not args.skip_review_pause:
            pause_for_review(paths.csv / "cluster_assignments.csv")

    if args.stage in ("analyze", "all"):
        if not assignments_path.exists():
            raise FileNotFoundError(
                f"Assignment CSV not found: {assignments_path}. Run --stage assign first or provide --assignments."
            )
        assignments = load_refined_assignments(
            assignments_path,
            filtered_membrane,
            max_normalized_centroid_distance=args.max_assignment_normalized_distance,
        )
        retained_assignments, lo_summary = stage3_filter_los(assignments, paths)
        pairwise, nearest = stage4_pairwise_distances(retained_assignments, paths, channel_map)
        pairwise_norm, nearest_norm = stage5_normalize_distances(pairwise, nearest, paths)
        stage6_visualize_and_test(pairwise_norm, paths)
        stage7_correlations(pairwise_norm, paths)
        stage8_protein_morphology(retained_assignments, paths)
        stage9_counts_vs_morphology(lo_summary, paths)
        stage10_randomization(
            retained_assignments,
            paths,
            channel_map,
            n_simulations=args.n_simulations,
            random_seed=args.random_seed,
            save_null_distributions=args.save_null_distributions,
        )

    logging.info("Pipeline complete. Outputs are in %s", paths.root)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LO dSTORM spatial analysis pipeline")
    parser.add_argument("--membrane", required=True, help="Membrane clustering CSV/XLSX for Channel 4 / LO clusters.")
    parser.add_argument("--protein", required=True, help="Protein clustering CSV/XLSX for Channels 1 and 2.")
    parser.add_argument("--output-dir", default="outputs", help="Output directory. Default: outputs")
    parser.add_argument("--stage", choices=["assign", "analyze", "all"], default="all", help="Pipeline stage to run.")
    parser.add_argument("--assignments", help="Reviewed cluster_assignments.csv for --stage analyze or all.")
    parser.add_argument("--channel-map", help='JSON file mapping channels to proteins, e.g. {"1": "CAV1", "2": "VDAC1"}.')
    parser.add_argument("--min-lo-length-nm", type=float, default=MIN_LO_LENGTH_NM)
    parser.add_argument(
        "--max-assignment-normalized-distance",
        type=float,
        default=MAX_ASSIGNMENT_NORMALIZED_DISTANCE,
        help=(
            "Maximum normalized protein-to-LO centroid distance retained for downstream analysis. "
            "Use 1.2 by default; pass a negative value to disable this filter."
        ),
    )
    parser.add_argument("--n-simulations", type=int, default=N_SIMULATIONS)
    parser.add_argument("--random-seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--save-null-distributions",
        action="store_true",
        help="Also save every simulated randomization value. This can create very large CSV files.",
    )
    parser.add_argument(
        "--skip-review-pause",
        action="store_true",
        help="Continue after assignment without waiting for manual CSV review.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_assignment_normalized_distance is not None and args.max_assignment_normalized_distance < 0:
        args.max_assignment_normalized_distance = None
    run_pipeline(args)


if __name__ == "__main__":
    main()
