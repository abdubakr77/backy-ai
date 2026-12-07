"""Load recordings from the Backy device (ESP32 + one IMU at T4).

Contract (docs/esp32_data_contract.md): one CSV per session, exactly these 7 columns,
100 rows per second, plus an optional "label" column:

    timestamp_ms, Acceleration_X/Y/Z (g), AngularVelocity_X/Y/Z (deg/s)

Device data is only used to TEST the method. Nothing is fitted or tuned on it.

The device sits where PolyU IMU 1 sat (T4, about 11 cm below C7), so its columns get the
same short names as PolyU IMU 1 (imu1_acc_x, ...). That way the same code reads both.
File names: data/raw/backy/<participant_id>/<session_id>.csv
"""
import os

import numpy as np
import pandas as pd

DEVICE_COLUMNS = [
    "timestamp_ms",
    "Acceleration_X", "Acceleration_Y", "Acceleration_Z",
    "AngularVelocity_X", "AngularVelocity_Y", "AngularVelocity_Z",
]

# device column -> short column name (the names of PolyU IMU 1)
DEVICE_TO_SHORT = {
    "Acceleration_X": "imu1_acc_x",
    "Acceleration_Y": "imu1_acc_y",
    "Acceleration_Z": "imu1_acc_z",
    "AngularVelocity_X": "imu1_gyr_x",
    "AngularVelocity_Y": "imu1_gyr_y",
    "AngularVelocity_Z": "imu1_gyr_z",
}


def missing_columns(columns):
    """Contract columns that are not in `columns` (empty list = OK)."""
    return [c for c in DEVICE_COLUMNS if c not in columns]


def device_rows_to_frame(raw, start_at_zero):
    """Device rows -> table with t_s and the short IMU column names."""
    missing = missing_columns(raw.columns)
    if missing:
        raise ValueError(f"device data is missing the contract columns {missing}")
    t_ms = raw["timestamp_ms"].astype(float)
    if start_at_zero:
        t_ms = t_ms - t_ms.iloc[0]
    df = pd.DataFrame({"t_s": t_ms.to_numpy() / 1000.0})
    for device_name, short_name in DEVICE_TO_SHORT.items():
        df[short_name] = raw[device_name].astype(float).to_numpy()
    if "label" in raw.columns:
        df["label"] = raw["label"].astype(str).to_numpy()
    return df


def load_device_session(path):
    raw = pd.read_csv(path)
    raw = raw.sort_values("timestamp_ms").drop_duplicates("timestamp_ms").reset_index(drop=True)
    df = device_rows_to_frame(raw, start_at_zero=True)
    participant = os.path.basename(os.path.dirname(path))
    session = os.path.splitext(os.path.basename(path))[0]
    df["subject_id"] = participant
    df["session_id"] = f"{participant}/{session}"
    df["source_file"] = os.path.basename(path)
    return df


def payload_to_frame(samples):
    """JSON samples sent over BLE/Wi-Fi (same 7 keys as the CSV) -> table.

    The time is NOT moved to start at zero, so batches sent one after another line up.
    """
    return device_rows_to_frame(pd.DataFrame(samples), start_at_zero=False)


def device_quality(df):
    """Checks a recording must pass before it is used as a test session."""
    t_ms = df["t_s"].to_numpy() * 1000.0
    steps = np.diff(t_ms)
    median_step = float(np.median(steps))
    acc = df[["imu1_acc_x", "imu1_acc_y", "imu1_acc_z"]].to_numpy(float)
    gyr = df[["imu1_gyr_x", "imu1_gyr_y", "imu1_gyr_z"]].to_numpy(float)
    acc_size = np.linalg.norm(acc, axis=1)
    fs = 1000.0 / median_step
    return {
        "rows": len(df),
        "duration_s": float(df["t_s"].iloc[-1] - df["t_s"].iloc[0]),
        "fs_hz": fs,                                            # target 100
        "step_std_ms": float(np.std(steps)),                    # timer jitter, target about 1 ms or less
        "gap_ratio": float(np.mean(steps > 2 * median_step)),   # share of steps longer than 2 normal steps
        "missing_ratio": float(np.isnan(np.c_[acc, gyr]).mean()),
        "acc_size_median_g": float(np.nanmedian(acc_size)),     # about 1.0 if the unit is g
        "gyr_abs_median_dps": float(np.nanmedian(np.abs(gyr))), # a few deg/s when still
        "fs_ok": bool(95 <= fs <= 105),
        "acc_units_ok": bool(0.9 <= np.nanmedian(acc_size) <= 1.1),
    }
