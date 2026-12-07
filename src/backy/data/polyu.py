"""Load the PolyU Spinal-Curvature-Dataset (doi:10.60933/PRDR/7AGONW).

Folder layout (as downloaded):  data/raw/polyu/Subject 7/20201028104639.csv
The file name is the recording time, so sorting the names gives the trial order.

Every file becomes one table ("session") with short column names:

    t_s                          time in seconds from the start of the trial
    imu1_acc_x ... imu3_gyr_z    3 IMUs: acceleration (g) and angular velocity (deg/s)
    marker1_x ... marker10_z     10 spine markers (mm), used only as the answer key
    subject_id, session_id, source_file
"""
import os
import re

import pandas as pd

TIME_COL = "Elapsed Millisecond"
N_IMUS = 3
N_MARKERS = 10

# raw column name -> short column name
RAW_IMU_COLUMNS = {}
for k in range(1, N_IMUS + 1):
    for axis in "XYZ":
        RAW_IMU_COLUMNS[f"IMU {k} - Acceleration {axis}"] = f"imu{k}_acc_{axis.lower()}"
        RAW_IMU_COLUMNS[f"IMU {k} - AngularVelocity {axis}"] = f"imu{k}_gyr_{axis.lower()}"

RAW_MARKER_COLUMNS = {}
for i in range(1, N_MARKERS + 1):
    for axis in "XYZ":
        RAW_MARKER_COLUMNS[f"Marker {i} - {axis}"] = f"marker{i}_{axis.lower()}"

MARKER_COLS = list(RAW_MARKER_COLUMNS.values())


def imu_cols(imu_id, kind):
    """imu_cols(1, "acc") -> ["imu1_acc_x", "imu1_acc_y", "imu1_acc_z"]"""
    return [f"imu{imu_id}_{kind}_x", f"imu{imu_id}_{kind}_y", f"imu{imu_id}_{kind}_z"]


def find_csv_files(root):
    paths = []
    for folder, _, files in os.walk(root):
        for name in files:
            if name.lower().endswith(".csv"):
                paths.append(os.path.join(folder, name))
    return sorted(paths)


def subject_id_from_path(path):
    """'.../Subject 7/xxx.csv' -> 'S07'"""
    folder = os.path.basename(os.path.dirname(path))
    match = re.search(r"subject\s*(\d+)", folder, flags=re.IGNORECASE)
    if match is None:
        raise ValueError(f"no 'Subject N' folder for {path}")
    return f"S{int(match.group(1)):02d}"


def load_session(path, data_root):
    raw = pd.read_csv(path, encoding="utf-8-sig")       # the files start with a BOM
    needed = [TIME_COL] + list(RAW_IMU_COLUMNS) + list(RAW_MARKER_COLUMNS)
    missing = [c for c in needed if c not in raw.columns]
    if missing:
        raise ValueError(f"{path} is missing {len(missing)} columns, e.g. {missing[:3]}")

    # one file has a repeated time stamp: keep the first row
    raw = raw.drop_duplicates(subset=TIME_COL).reset_index(drop=True)

    df = pd.DataFrame()
    df["t_s"] = (raw[TIME_COL] - raw[TIME_COL].iloc[0]) / 1000.0
    for raw_name, short_name in RAW_IMU_COLUMNS.items():
        df[short_name] = raw[raw_name].astype(float)
    for raw_name, short_name in RAW_MARKER_COLUMNS.items():
        df[short_name] = raw[raw_name].astype(float)

    subject = subject_id_from_path(path)
    trial = os.path.splitext(os.path.basename(path))[0]
    df["subject_id"] = subject
    df["session_id"] = f"{subject}/{trial}"                # trial names repeat across subjects
    df["source_file"] = os.path.relpath(path, data_root)
    return df


def load_all(data_root, verbose=True):
    """Load every file. Returns (sessions, skipped): skipped lists files that failed and why."""
    files = find_csv_files(data_root)
    sessions = []
    skipped = []
    for n, path in enumerate(files, start=1):
        try:
            sessions.append(load_session(path, data_root))
        except ValueError as error:
            skipped.append({"file": os.path.relpath(path, data_root), "error": str(error)})
        if verbose and (n % 10 == 0 or n == len(files)):
            print(f"loaded {n}/{len(files)} files")
    return sessions, pd.DataFrame(skipped, columns=["file", "error"])


def marker_array(df):
    """Markers as an array of shape (frames, 10 markers, 3 coordinates)."""
    return df[MARKER_COLS].to_numpy(dtype=float).reshape(len(df), N_MARKERS, 3)
