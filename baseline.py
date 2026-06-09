# detector/baseline.py
# Saves and loads training feature distributions to disk.
# On first run, call save_baseline() with your training data.
# On every subsequent run, load_baseline() provides the reference
# distributions that production data is compared against.

import json
import numpy as np
from pathlib import Path
from datetime import datetime, timezone


BASELINE_DIR = Path("config/baselines")


def _path(feature_name: str) -> Path:
    """Returns the file path for a feature's baseline file."""
    return BASELINE_DIR / f"{feature_name}.json"


def save_baseline(feature_name: str, values: list | np.ndarray, feature_type: str):
    """
    Saves a feature's training distribution to disk as a JSON file.

    For numeric features: stores the raw values (used for KS test)
    and pre-computed histogram bins (used for PSI).

    For categorical features: stores the category frequency distribution
    (used for Jensen-Shannon divergence).

    Args:
        feature_name:  matches a name in config/features.yaml
        values:        list or array of training values for this feature
        feature_type:  "numeric" or "categorical"
    """
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    values = list(values) if isinstance(values, np.ndarray) else values

    if feature_type == "numeric":
        arr = np.array(values, dtype=float)
        # Store raw sample (capped at 5000 for file size) + histogram
        counts, bin_edges = np.histogram(arr, bins=20)
        payload = {
            "type": "numeric",
            "sample": arr[:5000].tolist(),
            "histogram": {
                "counts": counts.tolist(),
                "bin_edges": bin_edges.tolist(),
            },
            "stats": {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "p25": float(np.percentile(arr, 25)),
                "p50": float(np.percentile(arr, 50)),
                "p75": float(np.percentile(arr, 75)),
            },
        }

    elif feature_type == "categorical":
        # Store category → relative frequency mapping
        from collections import Counter
        counts = Counter(values)
        total = sum(counts.values())
        payload = {
            "type": "categorical",
            "distribution": {k: v / total for k, v in counts.items()},
            "total_samples": total,
        }
    else:
        raise ValueError(f"Unknown feature type: {feature_type}. Use 'numeric' or 'categorical'.")

    payload["saved_at"] = datetime.now(timezone.utc).isoformat()
    payload["n_samples"] = len(values)

    _path(feature_name).write_text(json.dumps(payload, indent=2))
    print(f"[baseline] Saved baseline for '{feature_name}' ({len(values)} samples)")


def load_baseline(feature_name: str) -> dict | None:
    """
    Loads a saved baseline for a feature.
    Returns None if no baseline exists yet (first run).
    """
    path = _path(feature_name)
    if not path.exists():
        return None
    return json.loads(path.read_text())


def baseline_exists(feature_name: str) -> bool:
    """Returns True if a baseline has been saved for this feature."""
    return _path(feature_name).exists()


def baseline_summary() -> list[dict]:
    """
    Returns a summary of all saved baselines — useful for
    health checks and README sample output.
    """
    if not BASELINE_DIR.exists():
        return []

    summaries = []
    for path in sorted(BASELINE_DIR.glob("*.json")):
        data = json.loads(path.read_text())
        summaries.append({
            "feature": path.stem,
            "type": data.get("type"),
            "n_samples": data.get("n_samples"),
            "saved_at": data.get("saved_at"),
        })
    return summaries
