# data-drift-detector

Autonomous agent that monitors production feature distributions for a computer vision pipeline and detects data drift before it degrades model accuracy. Uses statistical tests (KS, PSI, Jensen-Shannon) to score drift per feature, then calls Claude to generate plain-English root cause analysis and posts a daily Slack digest.

Built by a DataOps Manager at Meta to automate the feature health checks that typically require manual investigation after a model starts degrading.

---

## What it detects

| Check | Features | Test used |
|---|---|---|
| Distribution shift | Numeric (brightness, contrast, confidence) | KS test + PSI |
| Category imbalance | Categorical (label class, image source) | Jensen-Shannon divergence |
| Threshold breach | All features | Configurable warning / critical bands |

When drift is detected the agent:
1. Scores each feature with a combined drift score (0.0 – 1.0)
2. Sends violations to **Claude** for root cause analysis
3. Writes a timestamped markdown report to `/reports/`
4. Posts a Slack digest to your on-call channel
5. Triggers an Airflow retraining DAG on critical violations

---

## Architecture

![Data Drift Detector Architecture](docs/architecture.svg)

---

## Quickstart

```bash
# 1. Clone and install
git clone https://github.com/aahawk6/data-drift-detector
cd data-drift-detector
pip install -r requirements.txt

# 2. Set your API key
cp .env.example .env
# add ANTHROPIC_API_KEY to .env

# 3. Run clean (no drift)
python run_local.py

# 4. Run with injected drift to see violations + LLM analysis
python run_local.py --drift
```

No Airflow or warehouse needed for local development — `run_local.py` auto-generates synthetic training baselines and production snapshots.

---

## Sample output

```
=== Data Drift Detector — Local Run (DRIFTED) ===

[2/5] Running statistical comparisons...
[comparator] image_brightness      drift_score=0.4821  type=numeric
[comparator] label_class           drift_score=0.3847  type=categorical

═══════════════════════════════════════════════════════
  OVERALL SEVERITY : CRITICAL
  Features checked : 7
  Healthy          : 5
  Warnings         : 0
  Critical         : 2
═══════════════════════════════════════════════════════

Violations:
  🔴 [CRITICAL ] image_brightness          score=0.4821
  🔴 [CRITICAL ] label_class               score=0.3847

Executive summary:
  Two critical drift violations detected in the CV pipeline. Image brightness
  has shifted significantly upward, suggesting a change in capture environment
  or camera hardware. Label class distribution shows trucks dominating at 45%
  vs 10% at training time, which will likely degrade pedestrian and cyclist
  detection accuracy.

Retrain recommended: Yes 🔁
  → Critical drift detected in features directly used by the CV model.

Per-violation analysis:

  Feature    : image_brightness
  Root cause : Mean pixel brightness shifted from 0.50 to 0.71, likely caused
               by a lighting change in the capture environment or a camera
               firmware update affecting exposure settings.
  Remediation: Audit the image ingestion pipeline for hardware changes and
               re-normalise brightness in the preprocessing step.
  Model impact: Yes ⚠️ — Brightness shift will cause the model to receive
               out-of-distribution inputs, reducing detection confidence.

  Feature    : label_class
  Root cause : Truck class jumped from 10% to 45%, suggesting a new data
               source (highway camera feed) was added to the pipeline without
               rebalancing the training distribution.
  Remediation: Identify the new data source, rebalance the training dataset,
               and retrain with the updated class distribution.
  Model impact: Yes ⚠️ — Severe class imbalance will cause the model to
               over-predict trucks and under-detect pedestrians and cyclists.
```

---

## Configuration

Edit `config/features.yaml` to define which features to monitor:

```yaml
features:
  - name: image_brightness
    type: numeric
    warning_threshold: 0.1
    critical_threshold: 0.25
    description: Mean pixel brightness of incoming images
```

---

## Running tests

```bash
pytest tests/ -v
```

10 tests covering drift scoring, threshold evaluation, and edge cases.

---

## Stack

Python · Claude API · SciPy · NumPy · pandas · OpenCV · Apache Airflow · Slack SDK
