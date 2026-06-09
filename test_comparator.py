# tests/test_comparator.py
# Unit tests for the comparator and threshold engine.
# Uses synthetic data — no warehouse or API key needed.

import numpy as np
import pytest
from unittest.mock import patch, MagicMock

from extractor import ProductionSnapshot
from comparator import compare_all, FeatureDriftResult
from threshold_engine import evaluate, RunStatus
from baseline import save_baseline


# ── Fixtures ────────────────────────────────────────────────────────

FEATURE_CONFIGS = [
    {
        "name": "image_brightness",
        "type": "numeric",
        "warning_threshold": 0.1,
        "critical_threshold": 0.25,
        "description": "Mean pixel brightness",
    },
    {
        "name": "label_class",
        "type": "categorical",
        "warning_threshold": 0.08,
        "critical_threshold": 0.20,
        "description": "Distribution of predicted classes",
    },
]


@pytest.fixture(autouse=True)
def save_test_baselines(tmp_path, monkeypatch):
    """
    Saves synthetic baselines to a temp directory before each test.
    Patches BASELINE_DIR so tests never touch the real config/baselines/.
    """
    import detector.baseline as baseline_module
    monkeypatch.setattr(baseline_module, "BASELINE_DIR", tmp_path)

    rng = np.random.default_rng(42)

    # Numeric baseline: normal around 0.5
    numeric_values = np.clip(rng.normal(0.5, 0.1, 1000), 0, 1)
    save_baseline("image_brightness", numeric_values, "numeric")

    # Categorical baseline
    cat_values = rng.choice(
        ["car", "person", "bike", "truck"],
        size=1000,
        p=[0.45, 0.30, 0.15, 0.10],
    ).tolist()
    save_baseline("label_class", cat_values, "categorical")


def make_snapshot(numeric_mean=0.5, numeric_std=0.1,
                  cat_probs=None, n=500) -> ProductionSnapshot:
    """Helper to build a ProductionSnapshot with controlled distributions."""
    rng = np.random.default_rng(99)
    if cat_probs is None:
        cat_probs = [0.45, 0.30, 0.15, 0.10]

    return ProductionSnapshot(
        feature_values={
            "image_brightness": np.clip(
                rng.normal(numeric_mean, numeric_std, n), 0, 1
            ).tolist(),
            "label_class": rng.choice(
                ["car", "person", "bike", "truck"],
                size=n,
                p=cat_probs,
            ).tolist(),
        },
        n_samples=n,
        source="test",
    )


# ── Comparator tests ─────────────────────────────────────────────────

class TestComparator:

    def test_no_drift_returns_low_scores(self):
        snapshot = make_snapshot(numeric_mean=0.5)
        results = compare_all(snapshot, FEATURE_CONFIGS)
        assert len(results) == 2
        brightness = next(r for r in results if r.feature_name == "image_brightness")
        assert brightness.drift_score < 0.15, "Identical distributions should have low drift score"

    def test_large_numeric_drift_returns_high_score(self):
        # Shift mean from 0.5 to 0.85 — large drift
        snapshot = make_snapshot(numeric_mean=0.85, numeric_std=0.05)
        results = compare_all(snapshot, FEATURE_CONFIGS)
        brightness = next(r for r in results if r.feature_name == "image_brightness")
        assert brightness.drift_score > 0.25, "Large mean shift should produce high drift score"

    def test_categorical_drift_detected(self):
        # Trucks jump from 10% to 80% — large drift
        snapshot = make_snapshot(cat_probs=[0.05, 0.05, 0.10, 0.80])
        results = compare_all(snapshot, FEATURE_CONFIGS)
        label = next(r for r in results if r.feature_name == "label_class")
        assert label.jsd_score is not None
        assert label.drift_score > 0.20, "Large category shift should produce high JSD"

    def test_result_fields_populated_numeric(self):
        snapshot = make_snapshot()
        results = compare_all(snapshot, FEATURE_CONFIGS)
        brightness = next(r for r in results if r.feature_name == "image_brightness")
        assert brightness.ks_statistic is not None
        assert brightness.ks_pvalue is not None
        assert brightness.psi_score is not None
        assert brightness.baseline_mean is not None
        assert brightness.production_mean is not None

    def test_result_fields_populated_categorical(self):
        snapshot = make_snapshot()
        results = compare_all(snapshot, FEATURE_CONFIGS)
        label = next(r for r in results if r.feature_name == "label_class")
        assert label.jsd_score is not None
        assert label.baseline_dist is not None
        assert label.production_dist is not None

    def test_missing_feature_skipped_gracefully(self):
        # Snapshot missing label_class entirely
        snapshot = ProductionSnapshot(
            feature_values={"image_brightness": [0.5] * 100},
            n_samples=100,
            source="test",
        )
        results = compare_all(snapshot, FEATURE_CONFIGS)
        names = [r.feature_name for r in results]
        assert "image_brightness" in names
        assert "label_class" not in names


# ── Threshold engine tests ────────────────────────────────────────────

class TestThresholdEngine:

    def test_healthy_run_no_violations(self):
        results = [
            FeatureDriftResult(
                feature_name="image_brightness", feature_type="numeric",
                drift_score=0.05,
                ks_statistic=0.04, ks_pvalue=0.8, psi_score=0.03,
                jsd_score=None, baseline_mean=0.5, production_mean=0.51,
                baseline_dist=None, production_dist=None,
            )
        ]
        status = evaluate(results, FEATURE_CONFIGS)
        assert status.overall_severity == "healthy"
        assert status.n_healthy == 1
        assert len(status.violations) == 0

    def test_warning_threshold_breach(self):
        results = [
            FeatureDriftResult(
                feature_name="image_brightness", feature_type="numeric",
                drift_score=0.15,   # above warning (0.1), below critical (0.25)
                ks_statistic=0.15, ks_pvalue=0.01, psi_score=0.12,
                jsd_score=None, baseline_mean=0.5, production_mean=0.62,
                baseline_dist=None, production_dist=None,
            )
        ]
        status = evaluate(results, FEATURE_CONFIGS)
        assert status.overall_severity == "warning"
        assert status.n_warnings == 1
        assert status.violations[0].severity == "warning"

    def test_critical_threshold_breach(self):
        results = [
            FeatureDriftResult(
                feature_name="image_brightness", feature_type="numeric",
                drift_score=0.40,   # above critical (0.25)
                ks_statistic=0.40, ks_pvalue=0.0001, psi_score=0.35,
                jsd_score=None, baseline_mean=0.5, production_mean=0.82,
                baseline_dist=None, production_dist=None,
            )
        ]
        status = evaluate(results, FEATURE_CONFIGS)
        assert status.overall_severity == "critical"
        assert status.n_critical == 1
        assert status.violations[0].severity == "critical"

    def test_overall_severity_is_worst_feature(self):
        results = [
            FeatureDriftResult(
                feature_name="image_brightness", feature_type="numeric",
                drift_score=0.05,  # healthy
                ks_statistic=0.05, ks_pvalue=0.5, psi_score=0.03,
                jsd_score=None, baseline_mean=0.5, production_mean=0.51,
                baseline_dist=None, production_dist=None,
            ),
            FeatureDriftResult(
                feature_name="label_class", feature_type="categorical",
                drift_score=0.35,  # critical
                ks_statistic=None, ks_pvalue=None, psi_score=None,
                jsd_score=0.35,
                baseline_mean=None, production_mean=None,
                baseline_dist={"car": 0.45}, production_dist={"car": 0.10},
            ),
        ]
        status = evaluate(results, FEATURE_CONFIGS)
        assert status.overall_severity == "critical"
        assert status.n_healthy == 1
        assert status.n_critical == 1
