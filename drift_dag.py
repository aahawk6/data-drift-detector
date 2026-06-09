# dags/drift_dag.py
# Airflow DAG that runs the full drift detection pipeline on a schedule.
# Runs daily at 8am UTC by default.
#
# Tasks:
#   1. check_baselines  — verifies baselines exist before running
#   2. run_drift_check  — extracts features, compares, evaluates, reports

import os
import yaml
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator

from baseline import baseline_exists, save_baseline
from extractor import extract_from_parquet, extract_from_dataframe, generate_test_snapshot
from comparator import compare_all
from threshold_engine import evaluate
from llm_analyzer import analyze
from reporter import dispatch


CONFIG_PATH = Path(__file__).parent.parent / "config" / "features.yaml"


def load_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text())


def check_baselines(**context):
    """
    Task 1: Verify that baselines exist for all configured features.
    Logs a warning for any feature missing a baseline — does not fail
    the DAG, since the comparator handles missing baselines gracefully.
    """
    config = load_config()
    missing = []

    for feat in config["features"]:
        if not baseline_exists(feat["name"]):
            missing.append(feat["name"])

    if missing:
        print(f"[dag] WARNING — No baseline saved for: {', '.join(missing)}")
        print("[dag] Run save_baselines.py against your training data to create them.")
    else:
        print(f"[dag] All {len(config['features'])} baselines present ✓")

    # Push missing list to XCom so run_drift_check can log it
    context["ti"].xcom_push(key="missing_baselines", value=missing)


def run_drift_check(**context):
    """
    Task 2: Full drift detection pipeline.
    Reads production data, compares against baselines,
    evaluates thresholds, calls Claude, dispatches reports.
    """
    config = load_config()
    feature_configs = config["features"]
    sample_size = config.get("sample_size", 1000)

    # ── Get production data ──────────────────────────────────────────
    # Option A: Parquet file from your feature store (production default)
    parquet_path = os.environ.get("PRODUCTION_FEATURES_PATH")
    if parquet_path and Path(parquet_path).exists():
        feature_names = [f["name"] for f in feature_configs]
        snapshot = extract_from_parquet(parquet_path, feature_names, sample_size)

    # Option B: Synthetic data (local dev / CI fallback)
    else:
        print("[dag] PRODUCTION_FEATURES_PATH not set — using synthetic data")
        drift_mode = os.environ.get("INJECT_DRIFT", "false").lower() == "true"
        snapshot = generate_test_snapshot(feature_configs, drift=drift_mode, n_samples=sample_size)

    print(f"[dag] Production snapshot: {snapshot.n_samples} samples from '{snapshot.source}'")

    # ── Compare against baselines ────────────────────────────────────
    results = compare_all(snapshot, feature_configs)

    # ── Evaluate thresholds ──────────────────────────────────────────
    run_status = evaluate(results, feature_configs)

    # ── LLM analysis ─────────────────────────────────────────────────
    analysis = analyze(run_status, feature_configs)

    # ── Dispatch outputs ─────────────────────────────────────────────
    report_path = dispatch(run_status, analysis)

    print(f"[dag] Done. Overall severity: {run_status.overall_severity.upper()}")
    print(f"[dag] Report: {report_path}")

    # Fail the DAG task if severity is critical — triggers Airflow alerting
    if run_status.overall_severity == "critical":
        raise ValueError(
            f"CRITICAL drift detected in "
            f"{run_status.n_critical} feature(s). See report: {report_path}"
        )


with DAG(
    dag_id="data_drift_detector",
    description="Daily data drift detection for CV model features",
    schedule_interval="0 8 * * *",     # 8am UTC daily
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["dataops", "drift", "mlops"],
    default_args={
        "retries": 1,
        "retry_delay": timedelta(minutes=5),
        "owner": "dataops",
    },
) as dag:

    task_check_baselines = PythonOperator(
        task_id="check_baselines",
        python_callable=check_baselines,
    )

    task_run_drift_check = PythonOperator(
        task_id="run_drift_check",
        python_callable=run_drift_check,
    )

    # Check baselines first, then run the full detection
    task_check_baselines >> task_run_drift_check
