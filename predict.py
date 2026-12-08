"""Classify one deadlift repetition from a cached pose table.

Usage:
    python predict.py sample_data/sample_pose.csv
    python predict.py path/to/pose.csv --model models/formfit_application.joblib

The input CSV is a frame table as written by notebook 02 (one row per frame
with knee_angle, hip_angle, trunk_angle and fps). The script prints the
predicted dataset category, the model score and the tracking coverage. It
runs on CPU and needs only pandas, numpy and scikit-learn.
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from formfit_features import extract_features  # noqa: E402


def analyze(sequence, bundle):
    """Return the prediction for one clip, or 'Unassessed' if tracking is poor."""
    features = extract_features(sequence)
    if len(features) != 1:
        raise ValueError("The pose table must contain exactly one video")
    item = features.iloc[0]
    result = {
        "video": str(item.video),
        "coverage": round(float(item.coverage), 3),
        "duration_s": round(float(item.duration_s), 2),
    }
    if not item.eligible:
        result.update(prediction="Unassessed", score=None)
        return result
    x = features[bundle["features"]]
    model = bundle["model"]
    result.update(
        prediction=str(model.predict(x)[0]),
        score=round(float(model.predict_proba(x).max()), 3),
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pose_csv", help="frame table for one repetition")
    parser.add_argument(
        "--model",
        default=str(ROOT / "models" / "formfit_application.joblib"),
        help="fitted model bundle saved by notebook 03",
    )
    args = parser.parse_args()
    sequence = pd.read_csv(args.pose_csv)
    for column in ["video", "frame", "knee_angle", "hip_angle", "trunk_angle"]:
        if column not in sequence:
            sys.exit(f"Missing column: {column}")
    for column in ["participant", "label", "split"]:
        if column not in sequence:
            sequence[column] = "unknown"
    bundle = joblib.load(args.model)
    print(json.dumps(analyze(sequence, bundle), indent=2))


if __name__ == "__main__":
    main()
