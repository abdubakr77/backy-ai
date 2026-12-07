"""Window features from ONE IMU, in the user's calibrated body axes.

Because everything is measured from the user's own upright calibration, the features do
not depend on how the sensor is mounted. So they can be computed the same way from a
PolyU IMU and from the Backy device.

    tilt       sag_* (forward/back) and lat_* (left/right): mean, std, min, max, slope (deg/s)
    rotation   pitch / roll / yaw rate (gyro on the body axes): mean of the absolute value
               gyr_mag_mean, gyr_mag_p90 (size of the gyro vector)
    shaking    acc_mag_std (std of the size of the acceleration, in g)

The main method only needs sag_mean and lat_mean (posture) and gyr_mag_p90 and
acc_mag_std (movement). The other features are for the ML comparison.
"""
import numpy as np
import pandas as pd

from backy.processing.orientation import lowpass, tilt_angles
from backy.processing.windows import window_bounds

FEATURE_COLUMNS = [
    "sag_mean", "sag_std", "sag_min", "sag_max", "sag_slope",
    "lat_mean", "lat_std", "lat_min", "lat_max", "lat_slope",
    "pitch_rate_abs_mean", "roll_rate_abs_mean", "yaw_rate_abs_mean",
    "gyr_mag_mean", "gyr_mag_p90", "acc_mag_std",
]


def sample_signals(t, acc, gyr, frame, lowpass_n):
    """Signals for every row of a session (or of the live buffer), as a dict of arrays.

    acc in g, gyr in deg/s, frame = CalibrationFrame of this user.
    """
    acc = np.asarray(acc, dtype=float)
    gyr = np.asarray(gyr, dtype=float)
    sag, lat = tilt_angles(lowpass(acc, lowpass_n), frame)
    return {
        "t": np.asarray(t, dtype=float),
        "sag": sag,
        "lat": lat,
        "pitch_rate": gyr @ frame.e_right,   # bending forward / backward
        "roll_rate": gyr @ frame.e_fwd,      # bending to the side
        "yaw_rate": gyr @ frame.e_up,        # twisting
        "gyr_mag": np.linalg.norm(gyr, axis=1),
        "acc_mag": np.linalg.norm(acc, axis=1),
    }


def slope(t, y):
    """Straight-line slope of y over time (deg per second)."""
    ok = np.isfinite(y)
    if ok.sum() < 3:
        return np.nan
    return float(np.polyfit(t[ok], y[ok], 1)[0])


def window_features(sig, i0, i1):
    """Features of rows i0..i1-1 (one window)."""
    t = sig["t"][i0:i1]
    f = {}
    for name in ("sag", "lat"):
        v = sig[name][i0:i1]
        f[f"{name}_mean"] = np.nanmean(v)
        f[f"{name}_std"] = np.nanstd(v)
        f[f"{name}_min"] = np.nanmin(v)
        f[f"{name}_max"] = np.nanmax(v)
        f[f"{name}_slope"] = slope(t, v)
    for name in ("pitch", "roll", "yaw"):
        f[f"{name}_rate_abs_mean"] = np.nanmean(np.abs(sig[f"{name}_rate"][i0:i1]))
    f["gyr_mag_mean"] = np.nanmean(sig["gyr_mag"][i0:i1])
    f["gyr_mag_p90"] = np.nanpercentile(sig["gyr_mag"][i0:i1], 90)
    f["acc_mag_std"] = np.nanstd(sig["acc_mag"][i0:i1])
    return f


def session_features(sig, window_s, hop_s, fs, min_fill_ratio=0.8):
    """One row per window: t_end, i0, i1, n_samples + the features.

    Windows with too few rows (a gap in the data) are skipped.
    """
    expected_rows = window_s * fs
    rows = []
    for i0, i1, t_end in window_bounds(sig["t"], window_s, hop_s):
        n = i1 - i0
        if n < 3 or n < min_fill_ratio * expected_rows:
            continue
        row = {"t_end": t_end, "i0": i0, "i1": i1, "n_samples": n}
        row.update(window_features(sig, i0, i1))
        rows.append(row)
    return pd.DataFrame(rows)
