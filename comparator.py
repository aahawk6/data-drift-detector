# detector/comparator.py
# The statistical engine of the drift detector.
# Computes drift scores by comparing production feature distributions
# against saved baselines using three tests:
#
#   Numeric features:
#     - KS test  (Kolmogorov-Smirnov): detects any shape change in distribution
#     - PSI      (Population Stability Index): measures magnitude of bucket shifts
#
#   Categorical features:
#     - JSD      (Jensen-Shannon Divergence): measures divergence between
#                category frequency distributions
#
# Each feature gets a single combined drift_score (0.0–1.0) plus the
# raw scores from each test for transparency in reports.

import numpy as np
from dataclasses import dataclass
from scipy import stats
from scipy.spatial.distance import jensenshannon
from baseline import load_baseline
from extractor import ProductionSnapshot


@dataclass
class FeatureDriftResult:
    """
    Holds the drift analysis result for a single feature.
    """
    feature_name: str
    feature_type: str           # "numeric" or "categorical"
    drift_score: float          # combined 0.0–1.0 score
    ks_statistic: float | None  # KS test result (numeric only)
    ks_pvalue: float | None     # KS p-value (numeric only)
    psi_score: float | None     # PSI score (numeric only)
    jsd_score: float | None     # Jensen-Shannon (categorical only)
    baseline_mean: float | None # baseline mean (numeric only)
    production_mean: float | None  # production mean (numeric only)
    baseline_dist: dict | None  # baseline category frequencies
    production_dist: dict | None  # production category frequencies
    n_production: int = 0
    n_baseline: int = 0
    error: str | None = None    # set if comparison failed


def _compute_psi(baseline_counts: list, production_values: list, bin_edges: list) -> float:
    """
    Population Stability Index.
    Measures how much the production distribution has shifted
    relative to the baseline buckets.

    PSI < 0.1   → no significant change
    PSI 0.1–0.2 → moderate change, monitor
    PSI > 0.2   → significant change, investigate
    """
    bin_edges = np.array(bin_edges)
    baseline_counts = np.array(baseline_counts, dtype=float)

    # Bucket the production values using the same bin edges as baseline
    prod_counts, _ = np.histogram(production_values, bins=bin_edges)
    prod_counts = prod_counts.astype(float)

    # Normalise to proportions, replacing zeros with small epsilon
    eps = 1e-8
    baseline_pct = baseline_counts / (baseline_counts.sum() + eps)
    prod_pct     = prod_counts / (prod_counts.sum() + eps)
    baseline_pct = np.where(baseline_pct == 0, eps, baseline_pct)
    prod_pct     = np.where(prod_pct == 0, eps, prod_pct)

    psi = np.sum((prod_pct - baseline_pct) * np.log(prod_pct / baseline_pct))
    # Normalise PSI to 0–1 range (raw PSI can exceed 1.0 in extreme cases)
    return float(min(psi, 1.0))


def _compare_numeric(
    feature_name: str,
    production_values: list,
    baseline: dict,
) -> FeatureDriftResult:
    """
    Runs KS test + PSI on a numeric feature.
    Combines them into a single drift_score.
    """
    prod_arr     = np.array(production_values, dtype=float)
    baseline_arr = np.array(baseline["sample"], dtype=float)

    # KS test — compares the full shape of both distributions
    ks_stat, ks_pvalue = stats.ks_2samp(baseline_arr, prod_arr)

    # PSI — compares bucket-level proportions
    psi = _compute_psi(
        baseline_counts=baseline["histogram"]["counts"],
        production_values=prod_arr,
        bin_edges=baseline["histogram"]["bin_edges"],
    )

    # Combined drift score: weight KS slightly higher than PSI
    # KS is more sensitive to shape changes; PSI captures magnitude
    drift_score = round((ks_stat * 0.6) + (psi * 0.4), 4)

    return FeatureDriftResult(
        feature_name=feature_name,
        feature_type="numeric",
        drift_score=min(drift_score, 1.0),
        ks_statistic=round(float(ks_stat), 4),
        ks_pvalue=round(float(ks_pvalue), 4),
        psi_score=round(psi, 4),
        jsd_score=None,
        baseline_mean=round(float(np.mean(baseline_arr)), 4),
        production_mean=round(float(np.mean(prod_arr)), 4),
        baseline_dist=None,
        production_dist=None,
        n_production=len(prod_arr),
        n_baseline=len(baseline_arr),
    )


def _compare_categorical(
    feature_name: str,
    production_values: list,
    baseline: dict,
) -> FeatureDriftResult:
    """
    Runs Jensen-Shannon divergence on a categorical feature.
    Handles unseen categories gracefully.
    """
    from collections import Counter

    baseline_dist = baseline["distribution"]

    # Build production frequency distribution
    prod_counts = Counter(production_values)
    total = sum(prod_counts.values())
    prod_dist = {k: v / total for k, v in prod_counts.items()}

    # Align both distributions over the union of all categories
    all_categories = sorted(set(baseline_dist.keys()) | set(prod_dist.keys()))
    eps = 1e-8
    baseline_vec = np.array([baseline_dist.get(c, eps) for c in all_categories])
    prod_vec     = np.array([prod_dist.get(c, eps) for c in all_categories])

    # Normalise (in case new categories shift proportions)
    baseline_vec /= baseline_vec.sum()
    prod_vec     /= prod_vec.sum()

    # JSD returns 0.0 (identical) to 1.0 (completely different)
    jsd = float(jensenshannon(baseline_vec, prod_vec))

    return FeatureDriftResult(
        feature_name=feature_name,
        feature_type="categorical",
        drift_score=round(jsd, 4),
        ks_statistic=None,
        ks_pvalue=None,
        psi_score=None,
        jsd_score=round(jsd, 4),
        baseline_mean=None,
        production_mean=None,
        baseline_dist={c: round(baseline_dist.get(c, 0.0), 4) for c in all_categories},
        production_dist={c: round(prod_dist.get(c, 0.0), 4) for c in all_categories},
        n_production=total,
        n_baseline=baseline["total_samples"],
    )


def compare_all(
    snapshot: ProductionSnapshot,
    feature_configs: list[dict],
) -> list[FeatureDriftResult]:
    """
    Main entry point. Runs drift comparison for every feature
    in feature_configs that has a saved baseline and production data.

    Args:
        snapshot:        ProductionSnapshot from extractor.py
        feature_configs: list of feature dicts from features.yaml

    Returns:
        List of FeatureDriftResult — one per feature compared.
    """
    results = []

    for feat in feature_configs:
        name  = feat["name"]
        ftype = feat["type"]

        # Skip if no production data for this feature
        if name not in snapshot.feature_values:
            print(f"[comparator] Skipping '{name}' — not in production snapshot")
            continue

        # Skip if no baseline saved yet
        baseline = load_baseline(name)
        if baseline is None:
            print(f"[comparator] Skipping '{name}' — no baseline saved yet")
            continue

        production_values = snapshot.feature_values[name]

        try:
            if ftype == "numeric":
                result = _compare_numeric(name, production_values, baseline)
            elif ftype == "categorical":
                result = _compare_categorical(name, production_values, baseline)
            else:
                print(f"[comparator] Unknown type '{ftype}' for feature '{name}' — skipping")
                continue

            print(
                f"[comparator] {name:25s} "
                f"drift_score={result.drift_score:.4f}  "
                f"type={ftype}"
            )
            results.append(result)

        except Exception as e:
            print(f"[comparator] ERROR on '{name}': {e}")
            results.append(FeatureDriftResult(
                feature_name=name,
                feature_type=ftype,
                drift_score=0.0,
                ks_statistic=None, ks_pvalue=None,
                psi_score=None, jsd_score=None,
                baseline_mean=None, production_mean=None,
                baseline_dist=None, production_dist=None,
                error=str(e),
            ))

    return results
