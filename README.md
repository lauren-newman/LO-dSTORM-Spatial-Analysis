# LO dSTORM Spatial Analysis Pipeline

This folder contains a reproducible Python pipeline for large oncosome (LO) dSTORM spatial analysis, using membrane and protein cluster centroids.

## Files

- `lo_dstorm_pipeline.py`: command-line pipeline.
- `requirements.txt`: Python dependencies.
- `lo_dstorm_analysis_notebook.ipynb`: starter notebook wrapper around the same pipeline.

## Install

Use Python 3.10 or later. Create and activate an environment, then install dependencies:

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Input Files

The pipeline expects:

1. A membrane clustering CSV/XLSX file for LO membrane clusters.
2. A protein clustering CSV/XLSX file for channels 1 and 2.

Column names are detected flexibly. For example, `x centroid`, `centroid_x`, and `x` are all recognized. Required membrane fields are cluster ID, x/y centroid, area, and length. Required protein fields are cluster ID, x/y centroid, and channel.

For batched files containing multiple microscopy datasets/FOVs, include a `dataset` column in both input files. When both files contain `dataset`, protein clusters are only assigned to membrane clusters with the same dataset name. Downstream LO grouping also uses `dataset + membrane_cluster_id` so similarly named or overlapping FOV coordinates are not mixed.

Downstream analysis keeps only protein assignments with:

```text
normalized_centroid_distance <= 1.2
```

Assignment ranks candidate LOs by normalized elliptical distance, an optional protein/LO area penalty, and an inside-ellipse bonus. The downstream cutoff excludes assignments with normalized elliptical distance above 1.2. To change this cutoff, use `--max-assignment-normalized-distance`. To disable it, pass a negative value.

Default channel names are:

```python
CHANNEL_MAP = {
    1: "CAV1",
    2: "VDAC1",
}
```

To use different protein names, pass a JSON file:

```json
{
  "1": "ProteinA",
  "2": "ProteinB"
}
```

Then run with `--channel-map channel_map.json`.

## Recommended Workflow

Run the assignment stage first:

```bash
python lo_dstorm_pipeline.py \
  --membrane examples/membrane_clusters.csv \
  --protein examples/protein_clusters.csv \
  --output-dir outputs \
  --stage assign
```

Review:

- `outputs/csv/cluster_assignments.csv`
- `outputs/figures/stage2_assignment_overlay.png`
- `outputs/figures/stage2_assignment_review_interactive.html`, if Plotly is installed

You may delete incorrect assignment rows, set `include_assignment` to `false`, or edit `membrane_cluster_id` to reassign a protein cluster.

Then run downstream analysis:

```bash
python lo_dstorm_pipeline.py \
  --membrane examples/membrane_clusters.csv \
  --protein examples/protein_clusters.csv \
  --output-dir outputs \
  --stage analyze \
  --assignments outputs/csv/cluster_assignments.csv \
  --max-assignment-normalized-distance 1.2
```

To run everything in one command and pause after assignment review:

```bash
python lo_dstorm_pipeline.py \
  --membrane examples/membrane_clusters.csv \
  --protein examples/protein_clusters.csv \
  --output-dir outputs
```

For non-interactive batch runs:

```bash
python lo_dstorm_pipeline.py \
  --membrane examples/membrane_clusters.csv \
  --protein examples/protein_clusters.csv \
  --output-dir outputs \
  --skip-review-pause
```

## Outputs

The pipeline creates:

```text
outputs/
  csv/
  figures/
  logs/
```

Key CSV outputs include:

- `filtered_membrane_clusters.csv`
- `cluster_assignments.csv`
- `LO_cluster_count_summary.csv`
- `pairwise_distances.csv`
- `nearest_neighbor_distances.csv`
- `pairwise_distances_normalized.csv`
- `descriptive_statistics.csv`
- `statistical_tests.csv`
- `correlation_results.csv`
- `protein_cluster_statistics.csv`
- `protein_lo_morphology_correlations.csv`
- `LO_cluster_density_summary.csv`
- `randomization_results.csv`
- `randomization_summary.csv`

All static figures are saved as both 300 dpi PNG and PDF.

## Randomization Notes

By default, randomization results are saved as compact per-LO summaries containing observed values, simulated means/medians, 95% null quantiles, enrichment ratios, and p-values.

To also save every simulated null value, add:

```bash
--save-null-distributions
```

This can generate very large CSV files when `N_SIMULATIONS` is high.

## Statistics

The pipeline uses:

- Kruskal-Wallis tests for pairwise distance group comparisons.
- Dunn post-hoc tests with Holm correction.
- Mann-Whitney U tests for protein morphology comparisons.
- Pearson and Spearman correlations for distance and morphology analyses.
- Spearman correlations plus LOWESS trendlines for cluster counts versus LO morphology.

One-way ANOVA is intentionally not used.


## Notebook use

From the repository directory:

```bash
python -m pip install -r requirements-notebook.txt
python -m jupyterlab lo_dstorm_analysis_notebook.ipynb
```

Run the configuration and assignment cells, review the assignment CSV, then run
the downstream cell. Do not rerun the assignment cell after manual edits: it
rewrites the assignment CSV. The command-line `--stage all` also rewrites it.
Use a separate output directory for each analysis. No experimental data are
included; the files in `examples/` are synthetic and test software operation only.
For a quick CLI demonstration, add `--n-simulations 20 --skip-review-pause`.
The default 10,000 simulations are retained for normal use.

## Input units and schema

Use nanometres for x/y, length and radius of gyration (`rg`), and nm² for area.
The reader recognizes aliases but does **not** convert units: an `area_um2`
column must be converted numerically to nm² and renamed before use.
CSV, TSV and the first worksheet of XLSX/XLSM are supported. Legacy XLS input
requires the additional `xlrd` package; converting it to XLSX is an alternative.

| Input | Required canonical fields | Optional fields |
| --- | --- | --- |
| Membrane | `membrane_cluster_id`, `membrane_centroid_x`, `membrane_centroid_y`, `area`, `length` | `dataset`, `dataset_id`, `rg`, `skew`, `circularity`, `density`, `n_localisations` |
| Protein | `protein_cluster_id`, `protein_centroid_x`, `protein_centroid_y`, `channel` | `dataset`, `dataset_id`, `rg`, `area`, `length`, `density`, `n_localisations` |

The synthetic files demonstrate accepted short aliases. Missing morphology
measurements remain missing; unavailable analyses are skipped or contain NaN.
Use finite coordinates, positive area/length and unique membrane IDs within each
dataset. Batched data must have matching, nonblank `dataset` values in both files.
Use exactly two protein channels matching the channel map. The supplied mapping is channel 1 = CAV1 and channel 2 = VDAC1.
For other experiments, change both notebook configuration and
CLI channel-map configuration as appropriate. Regenerate assignments if labels
change; downstream analysis reloads the labels stored in the assignment table.

## Analysis definitions and interpretation

- Membrane clusters with length >= 800 nm are retained by default.
- The estimated LO region is an axis-aligned ellipse, with x-radius = length/2
  and y-radius = area/(pi × x-radius). It is not a traced membrane boundary and
  does not use measured ellipse orientation.
- LOs with at least two total assigned protein clusters enter spatial analysis.
  Two clusters per protein are not required; unavailable pair types are omitted.
- Distances are 2D Euclidean distances between cluster centroids, not distances
  between individual localizations or 3D membrane-surface distances.
- Normalized distances divide by LO length, rg, or square root of area.
- Cross-channel nearest-neighbor distance is directional: channel 1 to channel 2
  (channels ordered by numeric map key), not a bidirectional average.
- Randomization preserves each LO's per-protein cluster counts and draws points
  uniformly over the estimated ellipse interior. It does not simulate points
  exclusively on a membrane perimeter or preserve protein-cluster footprints.
- The Monte Carlo p-value is lower-tailed: (1 + number of null values <= observed)
  / (1 + number of valid simulations), testing shorter-than-null distances.
- `enrichment_ratio` is observed distance / mean null distance; values below one
  indicate shorter observed distances. Randomization p-values and the reported
  percentage below 0.05 are not corrected for multiple testing.
- Pooled pairwise distances share clusters and LOs, so they are not independent
  biological replicates. The existing pooled tests and correlations should be
  interpreted with that dependence in mind; this packaging does not establish
  their suitability for a particular study design.

## Releasing and reproducing an analysis

The code is distributed under the MIT License (see LICENSE). Add a release
version when available. An associated manuscript citation can be added later. Record the input provenance, exact channel mapping,
reviewed assignments, parameters, Python version and package versions for a study.
The requirements specify minimum versions, not a fully locked environment.

Private inputs under `data/` and generated `outputs/` are ignored by Git. This does
not remove files already tracked in a repository. Inspect files and notebook
outputs before committing. The supplied notebook has no saved outputs.

See VALIDATION.md for checks performed on this prepared copy and CHANGELOG.md
for differences from the uploaded source.


## Author

**Lauren Newman** — sole author

- ORCID: [0000-0003-3303-1666](https://orcid.org/0000-0003-3303-1666)
- Email: [newmanlauren6@gmail.com](mailto:newmanlauren6@gmail.com)

## Citation

No associated manuscript is currently available. If you use this code, please
acknowledge Lauren Newman and this repository. A manuscript citation will be
added when available.

## License

Copyright (c) 2026 Lauren Newman.

This code is distributed under the MIT License. See [LICENSE](LICENSE) for details.
