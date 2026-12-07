"""Fake data for the tests (and for trying the notebooks without the real data).

write_fake_polyu() writes files with the exact PolyU column layout. A fake subject leans
forward / back / left / right while the 3 fake IMUs and the 10 markers move with the
trunk, so every step of the pipeline can be checked from start to end.

imu_gain < 1 makes the IMU see only part of the trunk angle, like the real IMU 1
(about 2/3), so the angle mapping has something to learn.
"""
import os

import numpy as np
import pandas as pd

from backy.data.polyu import N_MARKERS, TIME_COL

# The simulation uses x right, y up, z forward. The PolyU markers and the IMUs use
# x right, y up, z BACKWARD (checked in the audit), so z is flipped when writing.
FLIP_Z = np.diag([1.0, 1.0, -1.0])
TO_SENSOR = FLIP_Z
TO_MARKERS = FLIP_Z


def rotation(sag_deg, lat_deg):
    """Body -> world rotation for a forward lean (sag) followed by a right lean (lat)."""
    s = np.radians(sag_deg)
    l = np.radians(lat_deg)
    # forward lean: the up axis tips toward +z (rotation about x)
    rx = np.array([[1, 0, 0], [0, np.cos(s), -np.sin(s)], [0, np.sin(s), np.cos(s)]])
    # right lean: the up axis tips toward +x (rotation about z)
    rz = np.array([[np.cos(l), np.sin(l), 0], [-np.sin(l), np.cos(l), 0], [0, 0, 1]])
    return rz @ rx


def lean_profile(duration_s, fs, rng):
    """Upright, then holds at different leans with upright in between, smooth 1 s changes."""
    t = np.arange(0, duration_s, 1 / fs)
    holds = [(0, 0), (25, 0), (0, 0), (-15, 0), (0, 0), (0, 20), (0, 0), (0, -20), (0, 0), (20, 15), (0, 0)]
    hold_s = duration_s / len(holds)
    sag = np.zeros_like(t)
    lat = np.zeros_like(t)
    for k, (a, b) in enumerate(holds):
        inside = (t >= k * hold_s) & (t < (k + 1) * hold_s)
        sag[inside] = a
        lat[inside] = b
    smooth = np.ones(int(fs)) / int(fs)
    sag = np.convolve(sag, smooth, mode="same") + rng.normal(0, 0.3, len(t))
    lat = np.convolve(lat, smooth, mode="same") + rng.normal(0, 0.3, len(t))
    return t, sag, lat


def session_frame(duration_s=60.0, fs=100.0, seed=0, offset_sag=3.0, imu_gain=1.0):
    """One fake trial in the raw PolyU layout (one row per sample)."""
    rng = np.random.default_rng(seed)
    t, sag, lat = lean_profile(duration_s, fs, rng)
    sag = sag + offset_sag                         # the subject's own upright is not exactly 0
    n = len(t)
    data = {TIME_COL: np.round(t * 1000, 3)}

    spine = np.stack([np.zeros(N_MARKERS), np.arange(N_MARKERS) * 50.0, np.zeros(N_MARKERS)], axis=1)
    up = np.array([0.0, 1.0, 0.0])
    markers = np.empty((n, N_MARKERS, 3))
    acc = np.empty((n, 3))
    for i in range(n):
        body = rotation(sag[i], lat[i])
        markers[i] = (spine @ body.T) @ TO_MARKERS.T + np.array([0, 900, 0]) + rng.normal(0, 0.5, (N_MARKERS, 3))
        # the accelerometer (in g) feels world-up written in the sensor axes
        upper_back = rotation(imu_gain * sag[i], imu_gain * lat[i])
        acc[i] = TO_SENSOR @ (upper_back.T @ up)

    # angular velocity (deg/s) from the change of the angles, on the body axes
    gyr_body = np.zeros((n, 3))
    gyr_body[:, 0] = imu_gain * np.gradient(sag, t)     # about the right axis
    gyr_body[:, 2] = -imu_gain * np.gradient(lat, t)    # about the forward axis

    for k in (1, 2, 3):
        acc_k = acc + rng.normal(0, 0.005, (n, 3))
        gyr_k = gyr_body @ TO_SENSOR.T + rng.normal(0, 0.5, (n, 3))
        for j, axis in enumerate("XYZ"):
            data[f"IMU {k} - Acceleration {axis}"] = acc_k[:, j]
            data[f"IMU {k} - AngularVelocity {axis}"] = gyr_k[:, j]
    for i in range(N_MARKERS):
        for j, axis in enumerate("XYZ"):
            data[f"Marker {i + 1} - {axis}"] = markers[:, i, j]
    return pd.DataFrame(data)


def write_fake_polyu(root, n_subjects=4, sessions_per_subject=2, duration_s=60.0, fs=50.0, imu_gain=1.0):
    """Write data/raw/<root>/Subject N/Trial_k.csv files. Returns the file paths."""
    paths = []
    for s in range(1, n_subjects + 1):
        folder = os.path.join(root, f"Subject {s}")
        os.makedirs(folder, exist_ok=True)
        for k in range(1, sessions_per_subject + 1):
            df = session_frame(duration_s, fs, seed=100 * s + k, offset_sag=1.0 * s, imu_gain=imu_gain)
            path = os.path.join(folder, f"Trial_{k}.csv")
            df.to_csv(path, index=False)
            paths.append(path)
    return paths
