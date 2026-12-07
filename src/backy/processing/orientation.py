"""Single-IMU tilt relative to a per-user calibration.

This is the piece that makes a model trained on PolyU transferable to Backy:
raw sensor axes depend on how the device is mounted, but *the change of the gravity
direction from the user's own upright calibration* does not.

Pipeline (works offline on arrays and online sample-by-sample):

1. ``lowpass``            trailing moving average of the accelerometer -> gravity estimate
2. ``CalibrationFrame``   built from the gravity vector recorded while the user sits/stands
                          upright for a few seconds (app "Calibrate" button)
3. ``tilt_angles``        sagittal (+forward) and lateral (+right) angle in degrees

Units: the accelerometer may be in g or m/s^2 - only its direction is used.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def to_dps(gyr: np.ndarray, units: str) -> np.ndarray:
    if units == "deg/s":
        return gyr
    if units == "rad/s":
        return np.degrees(gyr)
    raise ValueError(f"unknown gyro units {units!r}")


def sampling_rate(t_s: np.ndarray) -> float:
    dt = np.diff(np.asarray(t_s, dtype=float))
    dt = dt[dt > 0]
    return float(1.0 / np.median(dt)) if len(dt) else float("nan")


def lowpass(x: np.ndarray, n_samples: int) -> np.ndarray:
    """Causal (trailing) moving average along axis 0, NaN-aware.  Same result offline/online."""
    x = np.asarray(x, dtype=float)
    n_samples = max(int(n_samples), 1)
    finite = np.isfinite(x)
    filled = np.where(finite, x, 0.0)
    csum = np.cumsum(filled, axis=0)
    ccnt = np.cumsum(finite, axis=0)
    pad = np.zeros((n_samples,) + x.shape[1:])
    csum = np.concatenate([pad, csum])
    ccnt = np.concatenate([pad, ccnt])
    s = csum[n_samples:] - csum[:-n_samples]
    c = ccnt[n_samples:] - ccnt[:-n_samples]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c > 0, s / np.maximum(c, 1), np.nan)


def _unit(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return v / norm


@dataclass(frozen=True)
class CalibrationFrame:
    """Body axes expressed in sensor coordinates, fixed at calibration time."""
    e_up: np.ndarray
    e_right: np.ndarray
    e_fwd: np.ndarray

    @classmethod
    def from_reference(cls, g_ref: np.ndarray, right_axis: int = 0, right_sign: float = 1.0) -> "CalibrationFrame":
        """g_ref: mean accelerometer vector (sensor frame) while upright.

        At rest the accelerometer reads +1 g along *world up*, so e_up = g_ref/|g_ref|.
        e_right = the sensor axis that points to the wearer's right, made orthogonal to e_up.
        e_fwd = e_up x e_right (right-handed sensor frame).
        """
        e_up = _unit(np.asarray(g_ref, dtype=float))
        axis = np.zeros(3)
        axis[right_axis] = right_sign
        r = axis - axis.dot(e_up) * e_up
        if np.linalg.norm(r) < 0.3:
            raise ValueError("right_axis is almost parallel to gravity: pick another sensor axis")
        e_right = _unit(r)
        e_fwd = np.cross(e_up, e_right)
        return cls(e_up=e_up, e_right=e_right, e_fwd=e_fwd)

    def to_dict(self) -> dict:
        return {k: getattr(self, k).tolist() for k in ("e_up", "e_right", "e_fwd")}

    @classmethod
    def from_dict(cls, d: dict) -> "CalibrationFrame":
        return cls(**{k: np.asarray(v, dtype=float) for k, v in d.items()})


def tilt_angles(acc_lp: np.ndarray, frame: CalibrationFrame) -> tuple[np.ndarray, np.ndarray]:
    """Sagittal (+forward) and lateral (+right) tilt in degrees relative to the calibration.

    If the body leans forward by theta, world-up seen from the body tilts *backward*:
    u . e_fwd = -sin(theta), u . e_up = cos(theta).  Same logic for lateral.
    """
    u = _unit(np.atleast_2d(acc_lp))
    up = u @ frame.e_up
    sagittal = np.degrees(np.arctan2(-(u @ frame.e_fwd), up))
    lateral = np.degrees(np.arctan2(-(u @ frame.e_right), up))
    return sagittal, lateral
