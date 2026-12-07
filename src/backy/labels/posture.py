"""Pseudo-labels from marker-derived trunk tilt.

These are *derived* labels (geometry + a threshold), not annotations from the dataset
authors and not sitting postures.  Three label views are produced:

* ``sagittal_class``  Backward / Neutral / Forward
* ``lateral_class``   Left / Neutral / Right
* ``posture_fine``    9 classes: Upright, Forward, Backward, Left, Right and the 4 combinations
* ``posture_core``    5 classes: combinations go to the axis with the larger |angle|

The two 3-class heads are the recommended training targets: each class is well
populated, while the combined classes are rare and subject-dependent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SAGITTAL_CLASSES = ("Backward", "Neutral", "Forward")
LATERAL_CLASSES = ("Left", "Neutral", "Right")
CORE_CLASSES = ("Upright", "Forward", "Backward", "Left", "Right")


def reference_offsets(df: pd.DataFrame, scope: str = "subject", lowest_percent: float = 10.0,
                      sag_col: str = "sagittal_raw_deg", lat_col: str = "lateral_raw_deg") -> pd.DataFrame:
    """Near-upright reference angle per subject (or session).

    Reference = median angle among the ``lowest_percent`` % frames with the smallest
    tilt radius.  Assumes each subject has upright moments (true for the PolyU protocol:
    trials start from standing).  Returns columns [group, sagittal_ref_deg, lateral_ref_deg].
    """
    key = {"subject": "subject_id", "session": "session_id"}[scope]
    rows = []
    for g, part in df.groupby(key, sort=False):
        v = part[[sag_col, lat_col]].dropna()
        if v.empty:
            rows.append({key: g, "sagittal_ref_deg": 0.0, "lateral_ref_deg": 0.0})
            continue
        radius = np.hypot(v[sag_col], v[lat_col])
        near = v[radius <= np.percentile(radius, lowest_percent)]
        rows.append({key: g, "sagittal_ref_deg": float(near[sag_col].median()),
                     "lateral_ref_deg": float(near[lat_col].median())})
    return pd.DataFrame(rows)


def three_way(angle: np.ndarray, thr: float, neg: str, pos: str) -> np.ndarray:
    angle = np.asarray(angle, dtype=float)
    out = np.full(angle.shape, "Neutral", dtype=object)
    out[angle >= thr] = pos
    out[angle <= -thr] = neg
    out[~np.isfinite(angle)] = None
    return out


def posture_labels(sagittal_deg: np.ndarray, lateral_deg: np.ndarray, thr: float) -> pd.DataFrame:
    sag = np.asarray(sagittal_deg, dtype=float)
    lat = np.asarray(lateral_deg, dtype=float)
    s = three_way(sag, thr, "Backward", "Forward")
    lcls = three_way(lat, thr, "Left", "Right")

    fine = np.full(sag.shape, None, dtype=object)
    core = np.full(sag.shape, None, dtype=object)
    for i, (a, b) in enumerate(zip(s, lcls)):
        if a is None or b is None:
            continue
        if a == "Neutral" and b == "Neutral":
            fine[i] = core[i] = "Upright"
        elif b == "Neutral":
            fine[i] = core[i] = a
        elif a == "Neutral":
            fine[i] = core[i] = b
        else:
            fine[i] = f"{a}+{b}"
            core[i] = a if abs(sag[i]) >= abs(lat[i]) else b
    return pd.DataFrame({"sagittal_class": s, "lateral_class": lcls,
                         "posture_fine": fine, "posture_core": core})


def majority(values: pd.Series) -> tuple[object, float]:
    """Majority label of a window and its purity (share of the majority)."""
    counts = values.dropna().value_counts()
    if counts.empty:
        return None, 0.0
    return counts.index[0], float(counts.iloc[0] / counts.sum())
