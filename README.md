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
git clone https://github.com/aahawk6/data-drift-detector
cd data-drift-detector
pip install -r requirements.txt

# Set your API key
cp .env.example .env
# add ANTHROPIC_API_KEY to .env

# Run clean (no drift)
python run_local.py

# Run with injected drift to see violations + LLM analysis
python run_local.py --drift
```

No Airflow or warehouse needed for local development — `run_local.py` auto-generates synthetic training baselines and production snapshots.

---

## Sample output

```
=== Data Drift Detector — Local Run (DRIFTED) ===

[2/5] Running statistical comparisons...
[comparator] image_brightness          drift_score=0.7318  type=numeric
[comparator] image_contrast            drift_score=0.7564  type=numeric
[comparator] bounding_box_area         drift_score=0.7432  type=numeric
[comparator] aspect_ratio              drift_score=0.7420  type=numeric
[comparator] confidence_score          drift_score=0.7522  type=numeric
[comparator] image_source              drift_score=0.3719  type=categorical
[comparator] label_class               drift_score=0.3130  type=categorical

═══════════════════════════════════════════════════════
  OVERALL SEVERITY : CRITICAL
  Features checked : 7
  Healthy          : 0
  Warnings         : 0
  Critical         : 7
═══════════════════════════════════════════════════════

Violations:
  🔴 [CRITICAL] image_brightness     score=0.7318
  🔴 [CRITICAL] image_contrast       score=0.7564
  🔴 [CRITICAL] bounding_box_area    score=0.7432
  🔴 [CRITICAL] aspect_ratio         score=0.7420
  🔴 [CRITICAL] confidence_score     score=0.7522
  🔴 [CRITICAL] image_source         score=0.3719
  🔴 [CRITICAL] label_class          score=0.3130

Executive summary:
  CRITICAL data drift across all 7 monitored features — production traffic
  is now dominated by camera_C (74.4%, up from 24.5%), which is likely
  producing brighter, higher-contrast images and a dramatically different
  object mix (trucks surged from 9% to 46.6%). All numeric features show
  severe distributional shift (KS > 0.55, PSI = 1.0, p = 0.0), and model
  confidence scores have shifted upward in a way that may mask degraded
  accuracy on underrepresented classes. Immediate investigation of the
  camera_C pipeline and a model retraining cycle are strongly recommended.

Retrain recommended: Yes 🔁
  → All seven features show critical drift indicating a fundamental shift
    in production data distribution — dominated by camera_C and truck-heavy
    scenes — requiring retraining with representative data to restore accuracy.

Per-violation analysis:

  Feature    : image_source
  Root cause : Camera_C share jumped from 24.5% to 74.4% while cameras A
               and B dropped sharply, suggesting cameras A/B are partially
               offline, throttled, or a routing change occurred.
  Remediation: Check the health and connectivity of cameras A and B
               immediately; review any recent infrastructure changes.
  Model impact: Yes ⚠️ — Source imbalance means the model is evaluated
               predominantly on one camera's characteristics it may not
               have been adequately trained on.

  Feature    : label_class
  Root cause : Camera_C likely covers a location with heavy truck traffic
               (e.g. a loading dock or highway), causing trucks to surge
               from 9% to 46.6% while car and person classes declined.
  Remediation: Enrich the training set with more truck examples from
               camera_C's distribution and evaluate per-class precision/recall.
  Model impact: Yes ⚠️ — The model was trained with trucks as only 9% of
               data; a 5× increase in truck prevalence will expose weakness
               in truck detection and skew aggregate metrics.

  Feature    : image_brightness
  Root cause : Camera_C's dominance combined with different exposure or
               lighting conditions is driving mean brightness from 0.497
               to 0.694.
  Remediation: Apply adaptive histogram equalization or exposure
               normalization in the preprocessing pipeline.
  Model impact: Yes ⚠️ — Significant brightness shifts degrade feature
               extraction in models not trained with sufficient brightness
               augmentation.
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
