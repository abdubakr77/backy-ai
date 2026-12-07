"""Loader for the PolyU Spinal-Curvature-Dataset (doi:10.60933/PRDR/7AGONW).

The raw column names below come from the team's first exploration notebook.
``notebooks/01_data_audit.ipynb`` checks them against every file.

Every session is converted to one *standard* frame layout so the rest of the
pipeline never touches raw names:

    t_s, imu{k}_acc_{x,y,z}, imu{k}_gyr_{x,y,z}  (k = 1..3)
    marker{i}_{x,y,z}                             (i = 1..10)
    subject_id, session_id, source_file
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

TIME_COL = "Elapsed Millisecond"
AXES = ("X", "Y", "Z")
N_IMUS = 3
N_MARKERS = 10
SUPPORTED_EXTENSIONS = {".csv", ".tab", ".tsv", ".txt"}

RAW_IMU_COLUMNS = {
    f"IMU {k} - {kind} {ax}": f"imu{k}_{short}_{ax.lower()}"
    for k in range(1, N_IMUS + 1)
    for kind, short in (("Acceleration", "acc"), ("AngularVelocity", "gyr"))
    for ax in AXES
}
RAW_MARKER_COLUMNS = {
    f"Marker {i} - {ax}": f"marker{i}_{ax.lower()}"
    for i in range(1, N_MARKERS + 1)
    for ax in AXES
}
RAW_REQUIRED = [TIME_COL, *RAW_IMU_COLUMNS, *RAW_MARKER_COLUMNS]

MARKER_COLS = list(RAW_MARKER_COLUMNS.values())
META_COLS = ["subject_id", "session_id", "source_file"]


def imu_cols(imu_id: int, kind: str) -> list[str]:
    """kind = 'acc' or 'gyr' -> ['imu1_acc_x', 'imu1_acc_y', 'imu1_acc_z']"""
    return [f"imu{imu_id}_{kind}_{a}" for a in ("x", "y", "z")]


def discover_files(root: Path) -> list[Path]:
    return sorted(
        p for p in Path(root).rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def subject_id_from_path(path: Path) -> str:
    """'.../Subject 7/xxx.csv' -> 'S07'.  Never invent subjects from file names."""
    for part in Path(path).parts:
        m = re.search(r"subject\s*[_-]?\s*(\d+)", part, flags=re.IGNORECASE)
        if m:
            return f"S{int(m.group(1)):02d}"
    return "S_unknown"


def read_raw_table(path: Path) -> pd.DataFrame:
    """Read CSV/TAB/TSV with separator sniffing; returns raw columns (stripped)."""
    last_error: Exception | None = None
    for sep in ("\t", ",", None):
        try:
            df = pd.read_csv(path, sep=sep, engine="python", encoding="utf-8-sig")
        except Exception as exc:  # noqa: BLE001 - report the last parser error
            last_error = exc
            continue
        df.columns = [str(c).strip() for c in df.columns]
        if TIME_COL in df.columns:
            return df
    raise ValueError(f"Could not parse {path} (last error: {last_error})")


def standardize(raw: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in RAW_REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError(f"missing {len(missing)} required columns, e.g. {missing[:4]}")
    df = raw[RAW_REQUIRED].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=[TIME_COL]).sort_values(TIME_COL, kind="stable")
    df = df.drop_duplicates(subset=[TIME_COL], keep="first").reset_index(drop=True)
    out = pd.DataFrame({"t_s": (df[TIME_COL] - df[TIME_COL].iloc[0]) / 1000.0})
    out = pd.concat(
        [out, df[list(RAW_IMU_COLUMNS)].rename(columns=RAW_IMU_COLUMNS),
         df[list(RAW_MARKER_COLUMNS)].rename(columns=RAW_MARKER_COLUMNS)],
        axis=1,
    )
    return out


def load_session(path: Path, data_root: Path | None = None) -> pd.DataFrame:
    path = Path(path)
    df = standardize(read_raw_table(path))
    df["subject_id"] = subject_id_from_path(path)
    # file stems repeat across subjects ("Trial 1" in every folder) -> prefix the subject
    df["session_id"] = f"{df['subject_id'].iloc[0]}/{path.stem}"
    df["source_file"] = str(path.relative_to(data_root)) if data_root else path.name
    return df


def marker_array(df: pd.DataFrame) -> np.ndarray:
    """(n_frames, 10, 3) marker coordinates in file units (mm in the paper)."""
    return df[MARKER_COLS].to_numpy(dtype=float).reshape(len(df), N_MARKERS, 3)


def load_all(data_root: Path, verbose: bool = True) -> tuple[list[pd.DataFrame], pd.DataFrame]:
    """Load every session under ``data_root``.

    Returns (sessions, skipped) where skipped lists files that failed with the reason.
    """
    files = discover_files(data_root)
    sessions, skipped = [], []
    for i, f in enumerate(files, 1):
        try:
            sessions.append(load_session(f, data_root))
        except Exception as exc:  # noqa: BLE001 - keep going, report at the end
            skipped.append({"file": str(f.relative_to(data_root)), "error": repr(exc)})
        if verbose and (i % 10 == 0 or i == len(files)):
            print(f"loaded {i}/{len(files)} files")
    return sessions, pd.DataFrame(skipped, columns=["file", "error"])
