"""Window features from ONE IMU, expressed in the user's calibrated body frame.

Calibrated features (default) are independent of how the sensor is mounted, so the
same feature vector can be computed from a PolyU IMU and from the Backy device:

    tilt      sag_* / lat_*   mean, std, min, max, last, slope (deg/s)
    rotation  pitch/roll/yaw rate (gyro projected on body axes): mean |.|, std
              gyr_mag_mean, gyr_mag_p90, gyr_mag_max
    shocks    acc_mag_std_g, jerk_mean_g_per_s   (acc in units of the calibration gravity)

``raw=True`` adds mean/std/min/max of the raw sensor axes (the first notebook's features);
they are mounting-dependent and are kept only for comparison.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backy.processing.orientation import CalibrationFrame, lowpass, tilt_angles
from backy.processing.windows import window_bounds


@dataclass
class SampleSignals:
    """Per-sample signals derived once per session/buffer."""
    t: np.ndarray
    sag: np.ndarray
    lat: np.ndarray
    rate_pitch: np.ndarray   # rotation about the body right axis (forward/back bending)
    rate_roll: np.ndarray    # rotation about the body forward axis (side bending)
    rate_yaw: np.ndarray     # rotation about the body up axis (twisting)
    gyr_mag: np.ndarray
    acc_mag_g: np.ndarray
    acc_raw: np.ndarray
    gyr_raw: np.ndarray


def sample_signals(t: np.ndarray, acc: np.ndarray, gyr_dps: np.ndarray, frame: CalibrationFrame,
                   g_scale: float, lowpass_n: int) -> SampleSignals:
    acc = np.asarray(acc, dtype=float)
    gyr = np.asarray(gyr_dps, dtype=float)
    sag, lat = tilt_angles(lowpass(acc, lowpass_n), frame)
    return SampleSignals(
        t=np.asarray(t, dtype=float), sag=sag, lat=lat,
        rate_pitch=gyr @ frame.e_right, rate_roll=gyr @ frame.e_fwd, rate_yaw=gyr @ frame.e_up,
        gyr_mag=np.linalg.norm(gyr, axis=1),
        acc_mag_g=np.linalg.norm(acc, axis=1) / g_scale,
        acc_raw=acc, gyr_raw=gyr,
    )


def _slope(t: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(y)
    if m.sum() < 3:
        return np.nan
    tt = t[m] - t[m].mean()
    den = (tt ** 2).sum()
    return float((tt * (y[m] - y[m].mean())).sum() / den) if den > 0 else np.nan


def slice_features(s: SampleSignals, i0: int, i1: int, raw: bool = False) -> dict[str, float]:
    t = s.t[i0:i1]
    f: dict[str, float] = {}
    with np.errstate(all="ignore"):
        for name, v in (("sag", s.sag[i0:i1]), ("lat", s.lat[i0:i1])):
            f[f"{name}_mean"] = np.nanmean(v)
            f[f"{name}_std"] = np.nanstd(v)
            f[f"{name}_min"] = np.nanmin(v)
            f[f"{name}_max"] = np.nanmax(v)
            f[f"{name}_last"] = v[np.isfinite(v)][-1] if np.isfinite(v).any() else np.nan
            f[f"{name}_slope"] = _slope(t, v)
        f["tilt_radius_mean"] = np.nanmean(np.hypot(s.sag[i0:i1], s.lat[i0:i1]))
        for name, v in (("pitch", s.rate_pitch[i0:i1]), ("roll", s.rate_roll[i0:i1]),
                        ("yaw", s.rate_yaw[i0:i1])):
            f[f"rate_{name}_absmean"] = np.nanmean(np.abs(v))
            f[f"rate_{name}_std"] = np.nanstd(v)
        g = s.gyr_mag[i0:i1]
        f["gyr_mag_mean"] = np.nanmean(g)
        f["gyr_mag_p90"] = np.nanpercentile(g, 90)
        f["gyr_mag_max"] = np.nanmax(g)
        a = s.acc_mag_g[i0:i1]
        f["acc_mag_std_g"] = np.nanstd(a)
        dt = np.diff(t)
        jerk = np.abs(np.diff(a)) / np.where(dt > 0, dt, np.nan)
        f["jerk_mean_g_per_s"] = np.nanmean(jerk) if len(jerk) else np.nan
        if raw:
            for kind, arr in (("acc", s.acc_raw[i0:i1]), ("gyr", s.gyr_raw[i0:i1])):
                for k, ax in enumerate("xyz"):
                    col = arr[:, k]
                    f[f"raw_{kind}_{ax}_mean"] = np.nanmean(col)
                    f[f"raw_{kind}_{ax}_std"] = np.nanstd(col)
                    f[f"raw_{kind}_{ax}_min"] = np.nanmin(col)
                    f[f"raw_{kind}_{ax}_max"] = np.nanmax(col)
    return f


def window_features(s: SampleSignals, window_s: float, hop_s: float, fs: float,
                    min_fill_ratio: float = 0.8, raw: bool = False) -> pd.DataFrame:
    """One row per window: t_end, i0, i1, n_samples, fill_ratio + features."""
    expected = window_s * fs
    rows = []
    for i0, i1, t_end in window_bounds(s.t, window_s, hop_s):
        n = i1 - i0
        if n < 3 or n < min_fill_ratio * expected:
            continue
        rows.append({"t_end": t_end, "i0": i0, "i1": i1, "n_samples": n,
                     "fill_ratio": n / expected, **slice_features(s, i0, i1, raw=raw)})
    return pd.DataFrame(rows)


def feature_columns(df: pd.DataFrame, raw: bool | None = False) -> list[str]:
    """Model input columns.  raw=False -> calibrated only, True -> raw only, None -> both."""
    meta = {"t_end", "i0", "i1", "n_samples", "fill_ratio"}
    cols = [c for c in df.columns if c not in meta and df[c].dtype.kind in "fc"]
    calibrated = [c for c in cols if c.split("_")[0] in {"sag", "lat", "tilt", "rate", "gyr", "acc", "jerk"}
                  and not c.startswith("raw_")]
    rawc = [c for c in cols if c.startswith("raw_")]
    return {False: calibrated, True: rawc, None: calibrated + rawc}[raw]
