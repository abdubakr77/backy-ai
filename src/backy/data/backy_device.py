"""Loader for recordings from the Backy ESP32 device (contract v0.3: ONE IMU at T4, 7 columns).

Contract: ``docs/esp32_data_contract.md``.  One CSV per session, one row per sample::

    timestamp_ms,Acceleration_X,Acceleration_Y,Acceleration_Z,AngularVelocity_X,AngularVelocity_Y,AngularVelocity_Z[,label]

* ``timestamp_ms``  ``millis()`` of the ESP32, integer milliseconds
* acceleration      g      (at rest the 3 axes together give ~1.0)
* angular velocity  deg/s  (at rest close to 0)
* 100 Hz, fixed timer  (the PolyU training data is 100 Hz)

Device data is used to TEST the PolyU-trained model, not to train it.
The single device IMU is mapped to the standard name of PolyU IMU 1 (``imu1_acc_x`` ...),
because IMU 1 (11.5 cm below C7) is at the device position (T4, ~11 cm below C7).

File names: ``data/raw/backy/<participant_id>/<session_id>.csv``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TIME_COL = "timestamp_ms"
TIME_ALIASES = ("timestamp_ms", "timestamp", "t_ms")
DEVICE_IMU_ID = 1          # PolyU position the device corresponds to
DEVICE_IMU_COLUMNS = {
    f"{kind}_{ax}": f"imu{DEVICE_IMU_ID}_{short}_{ax.lower()}"
    for kind, short in (("Acceleration", "acc"), ("AngularVelocity", "gyr"))
    for ax in "XYZ"
}
DEVICE_COLUMNS = [TIME_COL, *DEVICE_IMU_COLUMNS]          # the 7 columns, in order
assert len(DEVICE_COLUMNS) == 7


def check_columns(columns) -> list[str]:
    """Return the contract columns that are missing (empty list = OK)."""
    cols = set(columns)
    missing = [c for c in DEVICE_IMU_COLUMNS if c not in cols]
    if not any(a in cols for a in TIME_ALIASES):
        missing.insert(0, TIME_COL)
    return missing


def _to_standard(raw: pd.DataFrame, rezero: bool) -> pd.DataFrame:
    raw = raw.copy()
    raw.columns = [str(c).strip() for c in raw.columns]
    missing = check_columns(raw.columns)
    if missing:
        raise ValueError(f"device data missing {len(missing)} contract columns: {missing}")
    tcol = next(a for a in TIME_ALIASES if a in raw.columns)
    t = raw[tcol].astype(float)
    out = pd.DataFrame({"t_s": ((t - t.iloc[0]) if rezero else t) / 1000.0})
    out = pd.concat([out, raw[list(DEVICE_IMU_COLUMNS)].rename(columns=DEVICE_IMU_COLUMNS).astype(float)], axis=1)
    if "label" in raw.columns:
        out["label"] = raw["label"].astype("string")
    return out


def standardize_device(raw: pd.DataFrame) -> pd.DataFrame:
    tcol = next((a for a in TIME_ALIASES if a in raw.columns), None)
    if tcol is not None:
        raw = raw.sort_values(tcol, kind="stable").drop_duplicates(tcol).reset_index(drop=True)
    return _to_standard(raw, rezero=True)


def load_device_session(path: Path) -> pd.DataFrame:
    path = Path(path)
    df = standardize_device(pd.read_csv(path))
    df["subject_id"] = path.parent.name
    df["session_id"] = f"{path.parent.name}/{path.stem}"
    df["source_file"] = path.name
    return df


def payload_to_frame(samples: list[dict]) -> pd.DataFrame:
    """JSON samples as sent over BLE/Wi-Fi (same 7 keys as the CSV) -> standard frame.

    Unlike ``standardize_device`` the time is NOT re-zeroed, so consecutive batches line up.
    """
    return _to_standard(pd.DataFrame(samples), rezero=False)


def device_quality(df: pd.DataFrame) -> dict:
    """The checks a recording must pass before it is used as a test session."""
    t_ms = df["t_s"].to_numpy() * 1000.0
    dt = np.diff(t_ms)
    med = float(np.median(dt)) if len(dt) else float("nan")
    imu = df[list(DEVICE_IMU_COLUMNS.values())].to_numpy(float)
    acc = df[[f"imu{DEVICE_IMU_ID}_acc_{a}" for a in "xyz"]].to_numpy(float)
    gyr = df[[f"imu{DEVICE_IMU_ID}_gyr_{a}" for a in "xyz"]].to_numpy(float)
    fs = 1000.0 / med if med > 0 else float("nan")
    return {
        "rows": len(df),
        "duration_s": float(df["t_s"].iloc[-1]) if len(df) else 0.0,
        "fs_hz": fs,                                                        # target 100
        "dt_std_ms": float(np.std(dt)) if len(dt) else float("nan"),       # timer jitter, target <= ~1 ms
        "gaps_over_2x_ratio": float(np.mean(dt > 2 * med)) if len(dt) else 0.0,
        "missing_ratio": float(np.isnan(imu).mean()),
        "acc_norm_median": float(np.nanmedian(np.linalg.norm(acc, axis=1))),   # ~1.0 if units are g
        "gyr_abs_median": float(np.nanmedian(np.abs(gyr))),                     # small (few deg/s) when still
        "fs_ok": bool(95 <= fs <= 105),
        "acc_units_ok": bool(0.9 <= np.nanmedian(np.linalg.norm(acc, axis=1)) <= 1.1),
    }
