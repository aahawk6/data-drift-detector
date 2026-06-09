# detector/reporter.py
# Handles all outputs from a drift detection run:
#   1. Markdown report  — timestamped file written to /reports/
#   2. Slack alert      — digest posted to on-call channel via webhook
#   3. Retrain trigger  — kicks the Airflow retraining DAG via REST API
#
# Each output is independent — you can enable/disable any of them
# via environment variables without changing the code.

import os
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from threshold_engine import RunStatus, DriftViolation


# ─────────────────────────────────────────────
# 1. Markdown report
# ─────────────────────────────────────────────

def write_markdown_report(
    run_status: RunStatus,
    analysis: dict,
    output_dir: str = "reports",
) -> str:
    """
    Writes a timestamped markdown drift report to disk.
    Returns the file path.
    """
    Path(output_dir).mkdir(exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M")
    path = f"{output_dir}/drift_{timestamp}.md"

    with open(path, "w") as f:

        # Header
        f.write(
            f"# Data Drift Report\n"
            f"**Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}\n\n"
        )

        # Run summary table
        severity_icon = {"healthy": "✅", "warning": "🟡", "critical": "🔴"}
        icon = severity_icon.get(run_status.overall_severity, "⚪")
        f.write(
            f"## Run Summary\n\n"
            f"| Status | Features Checked | Healthy | Warnings | Critical |\n"
            f"|--------|-----------------|---------|----------|----------|\n"
            f"| {icon} {run_status.overall_severity.upper()} "
            f"| {run_status.n_features_checked} "
            f"| {run_status.n_healthy} "
            f"| {run_status.n_warnings} "
            f"| {run_status.n_critical} |\n\n"
        )

        # Executive summary from Claude
        f.write(f"## Analysis\n\n{analysis.get('executive_summary', '')}\n\n")

        # Retraining recommendation
        retrain = analysis.get("retrain_recommended", False)
        retrain_icon = "🔁" if retrain else "⏸"
        f.write(
            f"**Retrain recommended:** {retrain_icon} {'Yes' if retrain else 'No'}  \n"
            f"_{analysis.get('retrain_reason', '')}_\n\n"
        )

        # Violations detail
        if run_status.violations:
            f.write("---\n\n## Violations\n\n")

            # Build a lookup of Claude's per-violation analysis
            llm_by_feature = {
                v["feature"]: v
                for v in analysis.get("violations", [])
            }

            for v in run_status.violations:
                sev_icon = "🔴" if v.severity == "critical" else "🟡"
                llm = llm_by_feature.get(v.feature_name, {})

                f.write(f"### {sev_icon} `{v.feature_name}` — {v.severity.upper()}\n\n")
                f.write(f"**Drift score:** `{v.drift_score}` "
                        f"(warning ≥ `{v.warning_threshold}`, "
                        f"critical ≥ `{v.critical_threshold}`)\n\n")
                f.write(f"**Detail:** {v.detail}\n\n")

                if v.feature_type == "numeric" and v.baseline_mean is not None:
                    f.write(
                        f"| Metric | Baseline | Production |\n"
                        f"|--------|----------|------------|\n"
                        f"| Mean | `{v.baseline_mean}` | `{v.production_mean}` |\n"
                        f"| KS statistic | — | `{v.ks_statistic}` |\n"
                        f"| PSI | — | `{v.psi_score}` |\n\n"
                    )

                elif v.feature_type == "categorical" and v.baseline_dist:
                    f.write("**Distribution shift:**\n\n")
                    f.write("| Category | Baseline | Production |\n")
                    f.write("|----------|----------|------------|\n")
                    all_cats = sorted(
                        set(v.baseline_dist) | set(v.production_dist or {})
                    )
                    for cat in all_cats:
                        b = v.baseline_dist.get(cat, 0.0)
                        p = (v.production_dist or {}).get(cat, 0.0)
                        arrow = " ↑" if p > b else (" ↓" if p < b else "")
                        f.write(f"| `{cat}` | {b:.1%} | {p:.1%}{arrow} |\n")
                    f.write("\n")

                if llm:
                    f.write(f"**Root cause:** {llm.get('root_cause', '')}\n\n")
                    f.write(f"**Remediation:** {llm.get('remediation', '')}\n\n")
                    impacts = llm.get("impacts_model", False)
                    f.write(
                        f"**Model impact:** {'⚠️ Yes' if impacts else '✅ No'} — "
                        f"{llm.get('impacts_model_reason', '')}\n\n"
                    )

                f.write("---\n\n")

        else:
            f.write("---\n\n## Violations\n\n_No violations detected. All features within thresholds._\n")

        # Skipped features
        if run_status.skipped:
            f.write("\n## Skipped Features\n\n")
            for s in run_status.skipped:
                f.write(f"- `{s}`\n")

    print(f"[reporter] Report written → {path}")
    return path


# ─────────────────────────────────────────────
# 2. Slack alert
# ─────────────────────────────────────────────

def post_slack_alert(
    run_status: RunStatus,
    analysis: dict,
    webhook_url: str,
):
    """
    Posts a concise drift digest to Slack via an incoming webhook.
    Critical runs get a red header; warnings get yellow; healthy gets green.
    """
    from slack_sdk.webhook import WebhookClient
    client = WebhookClient(webhook_url)

    severity_header = {
        "critical": ":red_circle: *CRITICAL — Data drift detected*",
        "warning":  ":large_yellow_circle: *WARNING — Data drift detected*",
        "healthy":  ":white_check_mark: *All features healthy*",
    }

    header = severity_header.get(run_status.overall_severity, ":white_circle: Drift check complete")

    # Build violation lines
    violation_lines = []
    for v in run_status.violations:
        icon = "🔴" if v.severity == "critical" else "🟡"
        violation_lines.append(f"{icon} `{v.feature_name}` — score `{v.drift_score}` ({v.severity})")

    violations_text = "\n".join(violation_lines) if violation_lines else "_None_"

    summary = analysis.get("executive_summary", "")
    retrain = analysis.get("retrain_recommended", False)
    retrain_text = "🔁 *Retraining triggered*" if retrain else "⏸ Retraining not required"

    blocks = [
        {"type": "header", "text": {"type": "plain_text", "text": "Data Drift Daily Report"}},
        {"type": "section", "text": {"type": "mrkdwn", "text": header}},
        {"type": "divider"},
        {"type": "section", "text": {"type": "mrkdwn", "text": f"*Summary*\n{summary[:2800]}"}},
        {"type": "section", "text": {"type": "mrkdwn", "text": f"*Violations*\n{violations_text}"}},
        {"type": "section", "text": {"type": "mrkdwn", "text": retrain_text}},
    ]

    client.send(blocks=blocks)
    print(f"[reporter] Slack alert posted ({run_status.overall_severity})")


# ─────────────────────────────────────────────
# 3. Retrain trigger
# ─────────────────────────────────────────────

def trigger_retraining(
    dag_id: str = "model_retraining",
    airflow_url: str | None = None,
    airflow_user: str | None = None,
    airflow_password: str | None = None,
):
    """
    Triggers a retraining Airflow DAG via the Airflow REST API.
    Only called when analysis["retrain_recommended"] is True.

    Reads credentials from env vars if not passed directly:
        AIRFLOW_URL      e.g. http://localhost:8080
        AIRFLOW_USER     e.g. airflow
        AIRFLOW_PASSWORD e.g. airflow
    """
    url      = airflow_url      or os.environ.get("AIRFLOW_URL", "http://localhost:8080")
    user     = airflow_user     or os.environ.get("AIRFLOW_USER", "airflow")
    password = airflow_password or os.environ.get("AIRFLOW_PASSWORD", "airflow")

    endpoint = f"{url}/api/v1/dags/{dag_id}/dagRuns"
    payload  = json.dumps({
        "conf": {"triggered_by": "data_drift_detector"},
    }).encode()

    import base64
    credentials = base64.b64encode(f"{user}:{password}".encode()).decode()

    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Basic {credentials}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req) as resp:
            result = json.loads(resp.read())
            print(f"[reporter] Retraining DAG triggered → run_id: {result.get('dag_run_id')}")
    except urllib.error.HTTPError as e:
        print(f"[reporter] Failed to trigger retraining DAG: {e.code} {e.reason}")
    except urllib.error.URLError as e:
        print(f"[reporter] Could not reach Airflow at {url}: {e.reason}")


# ─────────────────────────────────────────────
# Convenience: run all outputs in one call
# ─────────────────────────────────────────────

def dispatch(
    run_status: RunStatus,
    analysis: dict,
    output_dir: str = "reports",
) -> str:
    """
    Runs all enabled outputs in sequence:
      1. Always writes the markdown report
      2. Posts Slack alert if SLACK_WEBHOOK is set
      3. Triggers retraining if retrain_recommended and AIRFLOW_URL is set

    Returns the report file path.
    """
    # 1. Markdown report — always
    report_path = write_markdown_report(run_status, analysis, output_dir)

    # 2. Slack — if webhook configured
    slack_webhook = os.environ.get("SLACK_WEBHOOK")
    if slack_webhook:
        post_slack_alert(run_status, analysis, slack_webhook)
    else:
        print("[reporter] SLACK_WEBHOOK not set — skipping Slack alert")

    # 3. Retraining — only if Claude recommends it and Airflow is configured
    if analysis.get("retrain_recommended") and os.environ.get("AIRFLOW_URL"):
        print("[reporter] Retraining recommended — triggering DAG...")
        trigger_retraining()
    elif analysis.get("retrain_recommended"):
        print("[reporter] Retraining recommended but AIRFLOW_URL not set — skipping trigger")

    return report_path
