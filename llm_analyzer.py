# detector/llm_analyzer.py
# Sends drift violations to Claude and gets back a plain-English
# root cause analysis with prioritised remediation steps.
#
# Claude receives:
#   - The full list of violations with drift scores and distribution shifts
#   - Context about what each feature measures
#   - The overall run severity
#
# Claude returns:
#   - Root cause hypothesis for each violation
#   - Prioritised remediation steps
#   - A flag if any violation is likely to impact CV model accuracy
#   - An executive summary (3 sentences max) for the Slack digest

import json
import anthropic
from dotenv import load_dotenv
from threshold_engine import RunStatus, DriftViolation

load_dotenv()

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env


def _format_violation(v: DriftViolation) -> dict:
    """
    Formats a DriftViolation into a clean dict for the Claude prompt.
    Keeps only the fields that are useful for root cause analysis.
    """
    base = {
        "feature": v.feature_name,
        "type": v.feature_type,
        "severity": v.severity,
        "drift_score": v.drift_score,
        "detail": v.detail,
    }

    if v.feature_type == "numeric":
        base["baseline_mean"]   = v.baseline_mean
        base["production_mean"] = v.production_mean
        base["ks_statistic"]    = v.ks_statistic
        base["ks_pvalue"]       = v.ks_pvalue
        base["psi_score"]       = v.psi_score

    elif v.feature_type == "categorical":
        base["baseline_distribution"]   = v.baseline_dist
        base["production_distribution"] = v.production_dist
        base["jsd_score"]               = v.jsd_score

    return base


def analyze(run_status: RunStatus, feature_configs: list[dict]) -> dict:
    """
    Sends violations to Claude and returns a structured analysis dict:
    {
        "executive_summary": str,       # 3-sentence Slack-ready summary
        "violations": [                 # one entry per violation
            {
                "feature": str,
                "root_cause": str,
                "remediation": str,
                "impacts_model": bool,
                "impacts_model_reason": str
            }
        ],
        "retrain_recommended": bool,    # True if any critical violation
        "retrain_reason": str           # why retraining is/isn't needed
    }
    """
    if not run_status.violations:
        return {
            "executive_summary": "All features are within normal drift thresholds. No action required.",
            "violations": [],
            "retrain_recommended": False,
            "retrain_reason": "No violations detected.",
        }

    # Build feature description lookup for richer context
    feature_descriptions = {
        f["name"]: f.get("description", f["name"])
        for f in feature_configs
    }

    violations_payload = [_format_violation(v) for v in run_status.violations]

    prompt = f"""You are a senior MLOps engineer at a large tech company reviewing an automated data drift report for a computer vision pipeline.

## Run summary
- Overall severity: {run_status.overall_severity.upper()}
- Features checked: {run_status.n_features_checked}
- Healthy: {run_status.n_healthy}
- Warnings: {run_status.n_warnings}
- Critical: {run_status.n_critical}

## Feature descriptions
{json.dumps(feature_descriptions, indent=2)}

## Violations detected
{json.dumps(violations_payload, indent=2)}

Respond ONLY with a valid JSON object matching this exact schema — no preamble, no markdown fences:
{{
    "executive_summary": "<3 sentences max, plain English, suitable for a Slack message to an on-call engineer>",
    "violations": [
        {{
            "feature": "<feature_name>",
            "root_cause": "<most likely root cause in 1-2 sentences>",
            "remediation": "<single most important action to take>",
            "impacts_model": <true or false>,
            "impacts_model_reason": "<why this does or does not affect model accuracy>"
        }}
    ],
    "retrain_recommended": <true or false>,
    "retrain_reason": "<1 sentence explaining the retraining recommendation>"
}}

Rules:
- Order violations by severity (critical first) then by drift_score descending
- Be specific — reference actual feature names, drift scores, and distribution values
- impacts_model should be true if the drift could degrade CV model accuracy
- retrain_recommended should be true only if at least one critical violation impacts the model"""

    message = client.messages.create(
        model="claude-opus-4-6",
        max_tokens=1500,
        messages=[{"role": "user", "content": prompt}],
    )

    raw = message.content[0].text.strip()

    # Strip markdown fences if Claude added them despite instructions
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    try:
        analysis = json.loads(raw)
    except json.JSONDecodeError as e:
        # Fallback: return a safe default if parsing fails
        print(f"[llm_analyzer] JSON parse error: {e}")
        analysis = {
            "executive_summary": f"{run_status.n_critical} critical and {run_status.n_warnings} warning violations detected. Manual review required.",
            "violations": [
                {
                    "feature": v.feature_name,
                    "root_cause": v.detail,
                    "remediation": "Manual investigation required.",
                    "impacts_model": v.severity == "critical",
                    "impacts_model_reason": "Severity level suggests potential model impact.",
                }
                for v in run_status.violations
            ],
            "retrain_recommended": run_status.n_critical > 0,
            "retrain_reason": "Critical violations detected." if run_status.n_critical > 0 else "No critical violations.",
        }

    return analysis
