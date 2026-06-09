# detector/extractor.py
# Pulls feature values from production data for drift comparison.
# Supports two input modes:
#   1. Image directory — reads raw image files and computes CV features
#   2. DataFrame — reads pre-computed features from a parquet/CSV file
#
# In a real Meta-scale setup, mode 2 is typical: your data pipeline
# writes feature vectors to a warehouse table, and this module reads them.
# Mode 1 is useful for local testing and smaller pipelines.

import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass, field


@dataclass
class ProductionSnapshot:
    """
    Holds the extracted feature values from a production sample.
    Each key in `features` maps to a list of values — one per sample.
    """
    feature_values: dict = field(default_factory=dict)   # {feature_name: [values]}
    n_samples: int = 0
    source: str = ""


# ─────────────────────────────────────────────
# Mode 1: Extract features directly from images
# ─────────────────────────────────────────────

def extract_from_images(
    image_dir: str,
    sample_size: int = 1000,
) -> ProductionSnapshot:
    """
    Walks an image directory, computes CV features for each image,
    and returns a ProductionSnapshot.

    Features computed:
      - image_brightness  (mean pixel value, normalised 0–1)
      - image_contrast    (std dev of pixel values, normalised 0–1)
      - aspect_ratio      (width / height)

    Args:
        image_dir:   path to folder of .jpg/.png images
        sample_size: max images to process (random sample if more exist)
    """
    try:
        import cv2
    except ImportError:
        raise ImportError("opencv-python is required for image mode. Run: pip install opencv-python")

    image_dir = Path(image_dir)
    all_paths = list(image_dir.glob("**/*.jpg")) + list(image_dir.glob("**/*.png"))

    if not all_paths:
        raise FileNotFoundError(f"No .jpg or .png images found in {image_dir}")

    # Random sample if we have more images than sample_size
    if len(all_paths) > sample_size:
        rng = np.random.default_rng(seed=42)
        all_paths = rng.choice(all_paths, size=sample_size, replace=False).tolist()

    brightness_vals = []
    contrast_vals   = []
    aspect_ratios   = []

    for path in all_paths:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        h, w = img.shape
        brightness_vals.append(float(img.mean()) / 255.0)
        contrast_vals.append(float(img.std()) / 255.0)
        aspect_ratios.append(float(w) / float(h) if h > 0 else 1.0)

    return ProductionSnapshot(
        feature_values={
            "image_brightness": brightness_vals,
            "image_contrast":   contrast_vals,
            "aspect_ratio":     aspect_ratios,
        },
        n_samples=len(brightness_vals),
        source=str(image_dir),
    )


# ──────────────────────────────────────────────────────────────
# Mode 2: Extract features from a pre-computed DataFrame
# (parquet file, CSV, or a table queried from your warehouse)
# ──────────────────────────────────────────────────────────────

def extract_from_dataframe(
    df: pd.DataFrame,
    feature_names: list[str],
    sample_size: int = 1000,
) -> ProductionSnapshot:
    """
    Reads feature columns from a DataFrame and returns a ProductionSnapshot.
    Use this when your pipeline already computes and stores feature vectors.

    Args:
        df:            DataFrame with one row per production sample
        feature_names: column names to extract (must match features.yaml)
        sample_size:   max rows to use (random sample if df is larger)
    """
    missing = [f for f in feature_names if f not in df.columns]
    if missing:
        raise ValueError(f"Columns not found in DataFrame: {missing}")

    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)

    feature_values = {}
    for name in feature_names:
        feature_values[name] = df[name].dropna().tolist()

    return ProductionSnapshot(
        feature_values=feature_values,
        n_samples=len(df),
        source="dataframe",
    )


def extract_from_parquet(
    parquet_path: str,
    feature_names: list[str],
    sample_size: int = 1000,
) -> ProductionSnapshot:
    """
    Convenience wrapper — loads a parquet file and calls extract_from_dataframe.
    Parquet is the standard format for feature stores at Meta-scale.
    """
    df = pd.read_parquet(parquet_path, columns=feature_names)
    snapshot = extract_from_dataframe(df, feature_names, sample_size)
    snapshot.source = parquet_path
    return snapshot


# ─────────────────────────────────────────────
# Synthetic data generator (for local testing)
# ─────────────────────────────────────────────

def generate_test_snapshot(
    feature_configs: list[dict],
    drift: bool = False,
    n_samples: int = 500,
) -> ProductionSnapshot:
    """
    Generates a synthetic ProductionSnapshot for local testing.
    When drift=True, shifts numeric distributions and skews
    categorical distributions to simulate real drift.

    Args:
        feature_configs: list of feature dicts from features.yaml
        drift:           if True, inject artificial drift
        n_samples:       number of synthetic samples to generate
    """
    rng = np.random.default_rng(seed=99 if not drift else 7)
    feature_values = {}

    for feat in feature_configs:
        name = feat["name"]
        ftype = feat["type"]

        if ftype == "numeric":
            # Baseline: normal distribution centred around 0.5
            base = rng.normal(loc=0.5, scale=0.1, size=n_samples)
            if drift:
                # Shift mean by 0.2 and widen spread to simulate drift
                base = rng.normal(loc=0.7, scale=0.18, size=n_samples)
            # Clip to [0, 1] range
            feature_values[name] = np.clip(base, 0, 1).tolist()

        elif ftype == "categorical":
            if name == "image_source":
                categories = ["camera_A", "camera_B", "camera_C"]
                # Baseline: roughly equal split
                probs = [0.4, 0.35, 0.25]
                if drift:
                    # camera_C suddenly dominates (new data source)
                    probs = [0.1, 0.15, 0.75]
            elif name == "label_class":
                categories = ["car", "person", "bike", "truck"]
                probs = [0.45, 0.30, 0.15, 0.10]
                if drift:
                    # Trucks become much more common — possible new use case
                    probs = [0.20, 0.25, 0.10, 0.45]
            else:
                categories = ["class_a", "class_b", "class_c"]
                probs = [0.5, 0.3, 0.2]
                if drift:
                    probs = [0.1, 0.1, 0.8]

            feature_values[name] = rng.choice(
                categories, size=n_samples, p=probs
            ).tolist()

    return ProductionSnapshot(
        feature_values=feature_values,
        n_samples=n_samples,
        source="synthetic_drift" if drift else "synthetic_clean",
    )
