# detector/threshold_engine.py
# Takes raw drift scores from the comparator and classifies them
# into severity levels using the thresholds defined in features.yaml.
#
# Three severity levels:
#   healthy  — drift_score below warning threshold, no action needed
#   warning  — drift_score between warning and critical thresholds
#   critical — drift_score above critical threshold, retrain recommended
#
# Also produces an overall run status summarising the worst
# severity seen across all features in a single run.

from dataclasses import dataclass
from comparator import FeatureDriftResult


@dataclass
class DriftViolation:
    """
    A single feature that has breached a threshold.
    Produced by the threshold engine and consumed by the LLM analyzer
    and reporter.
    """
    feature_name: str
    feature_type: str
    severity: str               # "warning" or "critical"
    drift_score: float
    warning_threshold: float
    critical_threshold: float
    detail: str                 # human-readable summary of the violation
    # Raw test scores for the report
    ks_statistic: float | None
    ks_pvalue: float | None
    psi_score: float | None
    jsd_score: float | None
    # Distribution shift context
    baseline_mean: float | None
    production_mean: float | None
    baseline_dist: dict | None
    production_dist: dict | None


@dataclass
class RunStatus:
    """
    Summary of a full drift detection run across all features.
    """
    overall_severity: str       # "healthy", "warning", or "critical"
    n_features_checked: int
    n_healthy: int
    n_warnings: int
    n_critical: int
    violations: list[DriftViolation]
    skipped: list[str]          # features with no baseline or no production data


def _build_detail(result: FeatureDriftResult, severity: str, feat_config: dict) -> str:
    """
    Builds a plain-English detail string for a violation.
    Used in Slack alerts and markdown reports.
    """
    if result.feature_type == "numeric":
        direction = ""
        if result.baseline_mean is not None and result.production_mean is not None:
            delta = result.production_mean - result.baseline_mean
            direction = f"mean shifted {'up' if delta > 0 else 'down'} by {abs(delta):.3f} "
            direction += f"(baseline: {result.baseline_mean:.3f} → production: {result.production_mean:.3f})"

        return (
            f"drift_score={result.drift_score:.4f} exceeds "
            f"{'critical' if severity == 'critical' else 'warning'} threshold "
            f"({feat_config['critical_threshold'] if severity == 'critical' else feat_config['warning_threshold']}). "
            f"{direction}. "
            f"KS={result.ks_statistic:.4f} (p={result.ks_pvalue:.4f}), "
            f"PSI={result.psi_score:.4f}."
        )

    elif result.feature_type == "categorical":
        # Find the category that shifted most
        biggest_shift = ""
        if result.baseline_dist and result.production_dist:
            shifts = {
                cat: abs(result.production_dist.get(cat, 0) - result.baseline_dist.get(cat, 0))
                for cat in set(result.baseline_dist) | set(result.production_dist)
            }
            top_cat = max(shifts, key=shifts.get)
            base_pct = result.baseline_dist.get(top_cat, 0) * 100
            prod_pct = result.production_dist.get(top_cat, 0) * 100
            biggest_shift = (
                f"Largest shift: '{top_cat}' "
                f"{base_pct:.1f}% → {prod_pct:.1f}%."
            )

        return (
            f"JSD={result.jsd_score:.4f} exceeds "
            f"{'critical' if severity == 'critical' else 'warning'} threshold "
            f"({feat_config['critical_threshold'] if severity == 'critical' else feat_config['warning_threshold']}). "
            f"{biggest_shift}"
        )

    return f"drift_score={result.drift_score:.4f}"


def evaluate(
    results: list[FeatureDriftResult],
    feature_configs: list[dict],
) -> RunStatus:
    """
    Main entry point. Evaluates every FeatureDriftResult against its
    configured thresholds and returns a RunStatus.

    Args:
        results:         list of FeatureDriftResult from comparator.py
        feature_configs: list of feature dicts from features.yaml

    Returns:
        RunStatus with all violations and overall severity.
    """
    # Build a quick lookup: feature_name → config
    config_map = {f["name"]: f for f in feature_configs}

    violations = []
    n_healthy  = 0
    skipped    = []

    for result in results:
        # Skip features that errored during comparison
        if result.error:
            skipped.append(f"{result.feature_name} (error: {result.error})")
            continue

        feat_config = config_map.get(result.feature_name)
        if feat_config is None:
            skipped.append(f"{result.feature_name} (no config found)")
            continue

        warn_threshold = feat_config["warning_threshold"]
        crit_threshold = feat_config["critical_threshold"]
        score = result.drift_score

        if score >= crit_threshold:
            severity = "critical"
        elif score >= warn_threshold:
            severity = "warning"
        else:
            n_healthy += 1
            continue   # No violation — move on

        violations.append(DriftViolation(
            feature_name=result.feature_name,
            feature_type=result.feature_type,
            severity=severity,
            drift_score=result.drift_score,
            warning_threshold=warn_threshold,
            critical_threshold=crit_threshold,
            detail=_build_detail(result, severity, feat_config),
            ks_statistic=result.ks_statistic,
            ks_pvalue=result.ks_pvalue,
            psi_score=result.psi_score,
            jsd_score=result.jsd_score,
            baseline_mean=result.baseline_mean,
            production_mean=result.production_mean,
            baseline_dist=result.baseline_dist,
            production_dist=result.production_dist,
        ))

    n_critical = sum(1 for v in violations if v.severity == "critical")
    n_warnings = sum(1 for v in violations if v.severity == "warning")

    # Overall severity = worst single feature seen
    if n_critical > 0:
        overall = "critical"
    elif n_warnings > 0:
        overall = "warning"
    else:
        overall = "healthy"

    # Print a clean summary to terminal
    print(f"\n[threshold] Run summary:")
    print(f"  overall_severity : {overall.upper()}")
    print(f"  features checked : {len(results)}")
    print(f"  healthy          : {n_healthy}")
    print(f"  warnings         : {n_warnings}")
    print(f"  critical         : {n_critical}")
    if skipped:
        print(f"  skipped          : {', '.join(skipped)}")
    print()

    return RunStatus(
        overall_severity=overall,
        n_features_checked=len(results),
        n_healthy=n_healthy,
        n_warnings=n_warnings,
        n_critical=n_critical,
        violations=violations,
        skipped=skipped,
    )
