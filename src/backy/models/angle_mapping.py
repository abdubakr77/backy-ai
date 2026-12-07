"""Main method: turn the IMU tilt into "true" trunk degrees with one straight line per axis.

On PolyU the IMU at T4 sees only part of the whole-spine angle (about 2/3: it measures the
upper back, the markers measure the whole spine). The difference is systematic, not noise,
so we do not delete those rows and we do not change the sensor values. We learn the line:

    true_deg = a * imu_deg + b        one line for sagittal, one for lateral

That is 4 numbers in total: easy to explain, easy to put in the app. They are fitted on
PolyU only, and measured with subject-grouped cross-validation (models/evaluation.py).
"""
import json
import os

import numpy as np

# axis -> (IMU feature column, true marker angle column) in the window table
AXES = {
    "sagittal": ("sag_mean", "true_sagittal_deg"),
    "lateral": ("lat_mean", "true_lateral_deg"),
}

# "no mapping": use the IMU angle as it is
IDENTITY = {"sagittal": {"a": 1.0, "b": 0.0}, "lateral": {"a": 1.0, "b": 0.0}}


def fit_line(imu_deg, true_deg):
    """Least-squares line true = a * imu + b (rows with a missing value are skipped)."""
    x = np.asarray(imu_deg, dtype=float)
    y = np.asarray(true_deg, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    a, b = np.polyfit(x[ok], y[ok], 1)
    return {"a": float(a), "b": float(b)}


def fit_mapping(windows):
    """Fit both lines on a window table (columns sag_mean, lat_mean and the true angles)."""
    mapping = {}
    for axis, (imu_col, true_col) in AXES.items():
        mapping[axis] = fit_line(windows[imu_col], windows[true_col])
    return mapping


def apply_line(imu_deg, line):
    return line["a"] * np.asarray(imu_deg, dtype=float) + line["b"]


def map_angles(sagittal_imu_deg, lateral_imu_deg, mapping):
    """IMU angles -> estimated true angles (degrees)."""
    return apply_line(sagittal_imu_deg, mapping["sagittal"]), apply_line(lateral_imu_deg, mapping["lateral"])


def save_mapping(path, mapping, **info):
    """Save the 4 numbers (and any extra info, e.g. the CV scores) as JSON."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {"mapping": mapping}
    payload.update(info)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_mapping(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["mapping"]
