# run_local.py
# Runs the full drift detection pipeline locally against synthetic data.
# No Airflow, no warehouse, no Slack needed.
#
# Usage:
#   # Clean run — no drift
#   python run_local.py
#
#   # Drifted run — see violations and LLM analysis
#   python run_local.py --drift
#
#   # Save baselines from synthetic training data
#   python run_local.py --save-baselines

import sys
import yaml
import numpy as np
from pathlib import Path

from baseline import save_baseline, baseline_summary
from extractor import generate_test_snapshot
from comparator import compare_all
from threshold_engine import evaluate
from llm_analyzer import analyze
from reporter import write_markdown_report


CONFIG_PATH = Path(__file__).parent / "features.yaml"


def load_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text())


def save_baselines(config: dict):
    """
    Generates synthetic training data and saves baselines for all features.
    Run this once before your first drift check.
    """
    print("=== Saving baselines from synthetic training data ===\n")
    rng = np.random.default_rng(seed=42)
    n = config.get("min_baseline_size", 500) * 2   # use 2x minimum

    for feat in config["features"]:
        name  = feat["name"]
        ftype = feat["type"]

        if ftype == "numeric":
            values = np.clip(rng.normal(loc=0.5, scale=0.1, size=n), 0, 1).tolist()
        elif ftype == "categorical":
            if name == "image_source":
                values = rng.choice(["camera_A", "camera_B", "camera_C"],
                                    size=n, p=[0.4, 0.35, 0.25]).tolist()
            elif name == "label_class":
                values = rng.choice(["car", "person", "bike", "truck"],
                                    size=n, p=[0.45, 0.30, 0.15, 0.10]).tolist()
            else:
                values = rng.choice(["class_a", "class_b", "class_c"],
                                    size=n, p=[0.5, 0.3, 0.2]).tolist()
        else:
            continue

        save_baseline(name, values, ftype)

    print("\n=== Baseline summary ===")
    for row in baseline_summary():
        print(f"  {row['feature']:30s} {row['type']:12s} n={row['n_samples']:,}  saved={row['saved_at'][:10]}")
    print()


def run(drift: bool, config: dict):
    """
    Runs the full detection pipeline and prints results to terminal.
    """
    mode = "DRIFTED" if drift else "CLEAN"
    print(f"\n=== Data Drift Detector — Local Run ({mode}) ===\n")

    # 1. Generate synthetic production snapshot
    print("[1/5] Generating synthetic production snapshot...")
    snapshot = generate_test_snapshot(
        config["features"],
        drift=drift,
        n_samples=config.get("sample_size", 500),
    )
    print(f"      {snapshot.n_samples} samples from source: '{snapshot.source}'\n")

    # 2. Compare against baselines
    print("[2/5] Running statistical comparisons...")
    results = compare_all(snapshot, config["features"])
    print()

    # 3. Evaluate thresholds
    print("[3/5] Evaluating thresholds...")
    run_status = evaluate(results, config["features"])

    # 4. LLM analysis
    print("[4/5] Calling Claude for root cause analysis...")
    analysis = analyze(run_status, config["features"])
    print()

    # 5. Write report (no Slack or retraining in local mode)
    print("[5/5] Writing markdown report...")
    report_path = write_markdown_report(run_status, analysis)

    # ── Print summary to terminal ──────────────────────────────────
    print("\n" + "═" * 55)
    print(f"  OVERALL SEVERITY : {run_status.overall_severity.upper()}")
    print(f"  Features checked : {run_status.n_features_checked}")
    print(f"  Healthy          : {run_status.n_healthy}")
    print(f"  Warnings         : {run_status.n_warnings}")
    print(f"  Critical         : {run_status.n_critical}")
    print("═" * 55)

    if run_status.violations:
        print("\nViolations:")
        for v in run_status.violations:
            icon = "🔴" if v.severity == "critical" else "🟡"
            print(f"  {icon} [{v.severity.upper():8s}] {v.feature_name:25s} score={v.drift_score:.4f}")

    print(f"\nExecutive summary:\n  {analysis.get('executive_summary', '')}")
    print(f"\nRetrain recommended: {'Yes 🔁' if analysis.get('retrain_recommended') else 'No ⏸'}")
    print(f"  → {analysis.get('retrain_reason', '')}")

    if run_status.violations:
        print("\nPer-violation analysis:")
        for v in analysis.get("violations", []):
            print(f"\n  Feature    : {v['feature']}")
            print(f"  Root cause : {v['root_cause']}")
            print(f"  Remediation: {v['remediation']}")
            print(f"  Model impact: {'Yes ⚠️' if v['impacts_model'] else 'No ✅'} — {v['impacts_model_reason']}")

    print(f"\nFull report saved to: {report_path}\n")


if __name__ == "__main__":
    config = load_config()

    if "--save-baselines" in sys.argv:
        save_baselines(config)
    else:
        drift_mode = "--drift" in sys.argv

        # Auto-save baselines if none exist yet
        from baseline import baseline_exists
        any_missing = any(
            not baseline_exists(f["name"]) for f in config["features"]
        )
        if any_missing:
            print("[run_local] No baselines found — saving from synthetic training data first...\n")
            save_baselines(config)

        run(drift=drift_mode, config=config)
