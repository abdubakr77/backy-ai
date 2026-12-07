"""Synthetic data generators for tests (and for trying the notebooks before the real data is in).

``write_fake_polyu`` writes files with the exact raw PolyU column layout: a subject leans
forward/back/left/right while one simulated IMU per marker-strip position rotates with
the trunk.  The geometry is consistent, so every stage of the pipeline can be checked
end to end.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backy.data.polyu import N_MARKERS, RAW_IMU_COLUMNS, RAW_MARKER_COLUMNS, TIME_COL

# Simulation frame: x right, y up, z forward (left-handed, for readability).
# Real data: the PolyU marker Z axis points BACKWARD (verified in the audit) and IMUs are
# right-handed, so both markers and the simulated sensor use x right, y up, z backward.
TO_SENSOR = np.diag([1.0, 1.0, -1.0])
TO_MARKERS = TO_SENSOR


def rotation(sag_deg: float, lat_deg: float) -> np.ndarray:
    """Body -> world rotation for a forward lean (sag) then a right lean (lat).

    World/body axes: x = right, y = up, z = forward (marker convention of the paper).
    """
    s, l = np.radians(sag_deg), np.radians(lat_deg)
    # forward lean: up axis tips toward +z (rotation about x)
    rx = np.array([[1, 0, 0], [0, np.cos(s), -np.sin(s)], [0, np.sin(s), np.cos(s)]])  # R @ e_y = [0, cos s, sin s]
    # right lean: up axis tips toward +x (rotation about z)
    rz = np.array([[np.cos(l), np.sin(l), 0], [-np.sin(l), np.cos(l), 0], [0, 0, 1]])  # R @ e_y = [sin l, cos l, 0]
    return rz @ rx


def lean_profile(duration_s: float, fs: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Upright, then a sequence of hold phases at different leans, back to upright."""
    t = np.arange(0, duration_s, 1 / fs)
    targets = [(0, 0), (25, 0), (0, 0), (-15, 0), (0, 0), (0, 20), (0, 0), (0, -20), (0, 0), (20, 15), (0, 0)]
    seg = duration_s / len(targets)
    sag = np.zeros_like(t)
    lat = np.zeros_like(t)
    for k, (a, b) in enumerate(targets):
        m = (t >= k * seg) & (t < (k + 1) * seg)
        sag[m], lat[m] = a, b
    kernel = np.ones(int(fs)) / int(fs)          # 1 s smooth transitions
    sag = np.convolve(sag, kernel, mode="same") + rng.normal(0, 0.3, len(t))
    lat = np.convolve(lat, kernel, mode="same") + rng.normal(0, 0.3, len(t))
    return t, sag, lat


def session_frame(duration_s: float = 60.0, fs: float = 100.0, seed: int = 0,
                  offset_sag: float = 3.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t, sag, lat = lean_profile(duration_s, fs, rng)
    sag = sag + offset_sag                         # subject's own "upright" is not exactly 0
    n = len(t)
    data = {TIME_COL: np.round(t * 1000, 3)}
    spine_local = np.stack([np.zeros(N_MARKERS), np.arange(N_MARKERS) * 50.0, np.zeros(N_MARKERS)], axis=1)
    markers = np.empty((n, N_MARKERS, 3))
    gyr_world = np.zeros((n, 3))
    up_world = np.array([0.0, 1.0, 0.0])
    imu_acc = {k: np.empty((n, 3)) for k in (1, 2, 3)}
    for i in range(n):
        r = rotation(sag[i], lat[i])
        markers[i] = (spine_local @ r.T) @ TO_MARKERS.T + np.array([0, 900, 0]) + rng.normal(0, 0.5, (N_MARKERS, 3))
        for k in (1, 2, 3):
            # accelerometer (in g) = world up expressed in the sensor(body) frame
            imu_acc[k][i] = TO_SENSOR @ (r.T @ up_world) + rng.normal(0, 0.005, 3)
    # angular rate (deg/s) roughly from angle derivatives, in body axes
    dsag = np.gradient(sag, t)
    dlat = np.gradient(lat, t)
    gyr_world[:, 0] = dsag              # rotation about right axis
    gyr_world[:, 2] = -dlat             # rotation about forward axis
    for k in (1, 2, 3):
        acc = imu_acc[k]
        gyr = gyr_world @ TO_SENSOR.T + rng.normal(0, 0.5, (n, 3))
        for j, ax in enumerate("XYZ"):
            data[f"IMU {k} - Acceleration {ax}"] = acc[:, j]
            data[f"IMU {k} - AngularVelocity {ax}"] = gyr[:, j]
    for i in range(N_MARKERS):
        for j, ax in enumerate("XYZ"):
            data[f"Marker {i + 1} - {ax}"] = markers[:, i, j]
    df = pd.DataFrame(data)
    assert set(RAW_IMU_COLUMNS) | set(RAW_MARKER_COLUMNS) <= set(df.columns)
    return df


def write_fake_polyu(root: Path, n_subjects: int = 4, sessions_per_subject: int = 2,
                     duration_s: float = 60.0, fs: float = 50.0) -> list[Path]:
    paths = []
    for s in range(1, n_subjects + 1):
        d = Path(root) / f"Subject {s}"
        d.mkdir(parents=True, exist_ok=True)
        for k in range(1, sessions_per_subject + 1):
            df = session_frame(duration_s, fs, seed=100 * s + k, offset_sag=1.0 * s)
            p = d / f"Trial_{k}.csv"
            df.to_csv(p, index=False)
            paths.append(p)
    return paths
