"""Posture labels from two angles and one threshold.

The same rule is used everywhere:
  * on the marker angles -> the "true" labels for evaluation (notebooks 02-03)
  * on the IMU angles    -> the device's answer (inference/engine.py)

Each axis gets 3 classes, then they are combined:

    sagittal_class   Backward / Neutral / Forward      (+ angle = forward)
    lateral_class    Left / Neutral / Right            (+ angle = right)
    posture          combined: Upright, Forward, Left, ..., "Forward + Left" (9 labels)
    posture_core     5 labels: a combination goes to the axis with the bigger angle

These labels come from marker geometry and a threshold. They are not annotations from
the dataset authors, and PolyU has standing trials only (no sitting).
"""
import numpy as np
import pandas as pd

SAGITTAL_CLASSES = ["Backward", "Neutral", "Forward"]
LATERAL_CLASSES = ["Left", "Neutral", "Right"]
CORE_CLASSES = ["Upright", "Forward", "Backward", "Left", "Right"]
POSTURE_CLASSES = ["Upright", "Forward", "Backward", "Left", "Right",
                   "Forward + Left", "Forward + Right", "Backward + Left", "Backward + Right"]


def subject_reference(frames, lowest_percent=10.0):
    """Each subject's own upright angle, from the marker angles.

    frames needs subject_id, sagittal_raw_deg, lateral_raw_deg. The reference is the
    median angle over the `lowest_percent` % of frames with the smallest total tilt.
    (Every PolyU subject spends time standing upright, so these frames exist.)
    """
    rows = []
    for subject, part in frames.groupby("subject_id"):
        angles = part[["sagittal_raw_deg", "lateral_raw_deg"]].dropna()
        total_tilt = np.hypot(angles["sagittal_raw_deg"], angles["lateral_raw_deg"])
        near_upright = angles[total_tilt <= np.percentile(total_tilt, lowest_percent)]
        rows.append({"subject_id": subject,
                     "sagittal_ref_deg": float(near_upright["sagittal_raw_deg"].median()),
                     "lateral_ref_deg": float(near_upright["lateral_raw_deg"].median())})
    return pd.DataFrame(rows)


def side_label(angle, threshold, negative_name, positive_name):
    """One axis: angle >= threshold -> positive_name, <= -threshold -> negative_name, else Neutral."""
    labels = []
    for a in np.asarray(angle, dtype=float):
        if not np.isfinite(a):
            labels.append(None)
        elif a >= threshold:
            labels.append(positive_name)
        elif a <= -threshold:
            labels.append(negative_name)
        else:
            labels.append("Neutral")
    return labels


def posture_labels(sagittal_deg, lateral_deg, threshold):
    """Angles (degrees) -> table with sagittal_class, lateral_class, posture, posture_core."""
    sag = np.asarray(sagittal_deg, dtype=float)
    lat = np.asarray(lateral_deg, dtype=float)
    sag_class = side_label(sag, threshold, "Backward", "Forward")
    lat_class = side_label(lat, threshold, "Left", "Right")

    posture = []
    core = []
    for i in range(len(sag)):
        s, l = sag_class[i], lat_class[i]
        if s is None or l is None:
            posture.append(None)
            core.append(None)
        elif s == "Neutral" and l == "Neutral":
            posture.append("Upright")
            core.append("Upright")
        elif l == "Neutral":
            posture.append(s)
            core.append(s)
        elif s == "Neutral":
            posture.append(l)
            core.append(l)
        else:
            posture.append(f"{s} + {l}")
            core.append(s if abs(sag[i]) >= abs(lat[i]) else l)

    return pd.DataFrame({"sagittal_class": sag_class, "lateral_class": lat_class,
                         "posture": posture, "posture_core": core})


def majority(values):
    """Most common label of a window and its share (purity)."""
    counts = values.dropna().value_counts()
    if counts.empty:
        return None, 0.0
    return counts.index[0], float(counts.iloc[0] / counts.sum())
