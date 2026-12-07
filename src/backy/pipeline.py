"""PolyU -> window-level training table.  The notebooks call these functions step by step.

    sessions, skipped = load_polyu(cfg)                 # raw files -> standard frames
    sessions = add_marker_geometry(sessions, cfg)       # tilt angles from markers
    quality  = session_quality(sessions, cfg)           # one row per file
    refs     = reference_offsets(...)                   # near-upright offset per subject
    sessions = add_pseudo_labels(sessions, refs, cfg)   # frame labels
    windows  = build_windows(sessions, cfg)             # features + window labels, per IMU
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backy.config import BackyConfig
from backy.data import polyu
from backy.features.imu import sample_signals, window_features
from backy.labels.posture import majority, posture_labels, reference_offsets
from backy.processing.markers import spine_geometry
from backy.processing.orientation import CalibrationFrame, lowpass, sampling_rate, tilt_angles, to_dps

LABEL_COLS = ("sagittal_class", "lateral_class", "posture_core", "posture_fine")


def load_polyu(cfg: BackyConfig, verbose: bool = True):
    root = cfg.paths.polyu_raw
    if not root.exists() or not polyu.discover_files(root):
        raise FileNotFoundError(f"No PolyU files under {root}. See data/README.md.")
    return polyu.load_all(root, verbose=verbose)


def add_marker_geometry(sessions: list[pd.DataFrame], cfg: BackyConfig) -> list[pd.DataFrame]:
    out = []
    for df in sessions:
        geo = spine_geometry(polyu.marker_array(df), cfg.markers)
        df = df.copy()
        df["sagittal_raw_deg"] = geo["sagittal_deg"]
        df["lateral_raw_deg"] = geo["lateral_deg"]
        df["curvature_mm"] = geo["curvature_mm"]
        df["spacing_median_mm"] = geo["spacing_median_mm"]
        df["spacing_ok_ratio"] = geo["spacing_ok_ratio"]
        df["markers_valid"] = geo["valid"]
        out.append(df)
    return out


def session_quality(sessions: list[pd.DataFrame], cfg: BackyConfig) -> pd.DataFrame:
    rows = []
    for df in sessions:
        t = df["t_s"].to_numpy()
        dt = np.diff(t)
        med = np.median(dt[dt > 0]) if (dt > 0).any() else np.nan
        row = {
            "source_file": df["source_file"].iloc[0], "subject_id": df["subject_id"].iloc[0],
            "session_id": df["session_id"].iloc[0], "rows": len(df), "duration_s": float(t[-1]),
            "fs_hz": sampling_rate(t), "gap_gt_3dt_ratio": float(np.mean(dt > 3 * med)) if len(dt) else 0.0,
            "marker_valid_ratio": float(df["markers_valid"].mean()),
            "spacing_median_mm": float(np.nanmedian(df["spacing_median_mm"])),
            "spacing_ok_ratio": float(np.nanmean(df["spacing_ok_ratio"])),
        }
        for k in range(1, polyu.N_IMUS + 1):
            acc = df[polyu.imu_cols(k, "acc")].to_numpy(float)
            gyr = df[polyu.imu_cols(k, "gyr")].to_numpy(float)
            row[f"imu{k}_missing_ratio"] = float(np.isnan(np.c_[acc, gyr]).mean())
            # Units check: |acc| at rest ~1 (g) or ~9.81 (m/s^2); gyro p99 ~ tens-hundreds (deg/s) or ~1-3 (rad/s)
            row[f"imu{k}_acc_norm_median"] = float(np.nanmedian(np.linalg.norm(acc, axis=1)))
            row[f"imu{k}_gyr_abs_p99"] = float(np.nanpercentile(np.abs(gyr), 99))
        rows.append(row)
    return pd.DataFrame(rows)


def compute_references(sessions: list[pd.DataFrame], cfg: BackyConfig) -> pd.DataFrame:
    cols = ["subject_id", "session_id", "sagittal_raw_deg", "lateral_raw_deg"]
    angles = pd.concat([df[cols] for df in sessions], ignore_index=True)
    return reference_offsets(angles, cfg.labels.baseline_scope, cfg.labels.baseline_lowest_percent)


def add_pseudo_labels(sessions: list[pd.DataFrame], refs: pd.DataFrame, cfg: BackyConfig) -> list[pd.DataFrame]:
    key = {"subject": "subject_id", "session": "session_id"}[cfg.labels.baseline_scope]
    ref = refs.set_index(key)
    out = []
    for df in sessions:
        g = df[key].iloc[0]
        df = df.copy()
        df["sagittal_deg"] = df["sagittal_raw_deg"] - ref.loc[g, "sagittal_ref_deg"]
        df["lateral_deg"] = df["lateral_raw_deg"] - ref.loc[g, "lateral_ref_deg"]
        labels = posture_labels(df["sagittal_deg"], df["lateral_deg"], cfg.labels.lean_threshold_deg)
        for c in LABEL_COLS:
            df[c] = labels[c].to_numpy()
        out.append(df)
    return out


def calibration_reference(df: pd.DataFrame, imu_id: int, cfg: BackyConfig) -> np.ndarray | None:
    acc = df[polyu.imu_cols(imu_id, "acc")].to_numpy(float)
    if cfg.imu.calibration == "first_seconds":
        mask = df["t_s"].to_numpy() < cfg.imu.calibration_s
    elif cfg.imu.calibration == "marker_upright":
        mask = (df["posture_fine"] == "Upright").to_numpy()
    else:
        raise ValueError(cfg.imu.calibration)
    sel = acc[mask]
    sel = sel[np.isfinite(sel).all(axis=1)]
    return sel.mean(axis=0) if len(sel) >= 5 else None


def imu_axis_search(sessions: list[pd.DataFrame], imu_id: int, cfg: BackyConfig) -> pd.DataFrame:
    """Which sensor axis/sign points to the wearer's right?  (mounting, not a learned parameter)

    For every candidate (axis, sign) build the calibration frame and correlate the IMU tilt
    with the marker tilt.  The right candidate gives two strong *positive* correlations.
    Requires add_marker_geometry() first.  Uses frames only (no labels).
    """
    rows = []
    for df in sessions:
        g_ref = calibration_reference(df.assign(posture_fine="Upright"), imu_id, cfg)
        if g_ref is None:
            continue
        acc = df[polyu.imu_cols(imu_id, "acc")].to_numpy(float)
        lp = max(1, round(cfg.imu.gravity_lowpass_s * sampling_rate(df["t_s"].to_numpy())))
        acc_lp = lowpass(acc, lp)
        for axis in range(3):
            for sign in (1.0, -1.0):
                try:
                    frame = CalibrationFrame.from_reference(g_ref, axis, sign)
                except ValueError:
                    continue
                sag, lat = tilt_angles(acc_lp, frame)
                ok = np.isfinite(sag) & np.isfinite(df["sagittal_raw_deg"].to_numpy())
                if ok.sum() < 50:
                    continue
                rows.append({"session_id": df["session_id"].iloc[0], "axis": axis, "sign": sign,
                             "corr_sagittal": np.corrcoef(sag[ok], df["sagittal_raw_deg"].to_numpy()[ok])[0, 1],
                             "corr_lateral": np.corrcoef(lat[ok], df["lateral_raw_deg"].to_numpy()[ok])[0, 1]})
    res = pd.DataFrame(rows).groupby(["axis", "sign"])[["corr_sagittal", "corr_lateral"]].median()
    res["score"] = res["corr_sagittal"] + res["corr_lateral"]
    return res.sort_values("score", ascending=False)


def session_windows(df: pd.DataFrame, imu_id: int, cfg: BackyConfig, raw: bool = False) -> pd.DataFrame:
    g_ref = calibration_reference(df, imu_id, cfg)
    if g_ref is None:
        return pd.DataFrame()
    frame = CalibrationFrame.from_reference(g_ref, *cfg.imu.mount_for(imu_id))
    t = df["t_s"].to_numpy()
    fs = sampling_rate(t)
    sig = sample_signals(
        t, df[polyu.imu_cols(imu_id, "acc")].to_numpy(float),
        to_dps(df[polyu.imu_cols(imu_id, "gyr")].to_numpy(float), cfg.imu.gyro_units),
        frame, g_scale=float(np.linalg.norm(g_ref)),
        lowpass_n=max(1, round(cfg.imu.gravity_lowpass_s * fs)),
    )
    w = window_features(sig, cfg.windows.window_s, cfg.windows.hop_s, fs, cfg.windows.min_fill_ratio, raw=raw)
    if w.empty:
        return w
    targets = []
    for i0, i1 in zip(w["i0"], w["i1"]):
        part = df.iloc[i0:i1]
        rec = {"target_sagittal_deg": float(part["sagittal_deg"].median()),
               "target_lateral_deg": float(part["lateral_deg"].median()),
               "curvature_mm": float(part["curvature_mm"].median())}
        for c in LABEL_COLS:
            rec[c], rec[f"{c}_purity"] = majority(part[c])
        targets.append(rec)
    w = pd.concat([w, pd.DataFrame(targets)], axis=1)
    w.insert(0, "imu_id", imu_id)
    for c in reversed(polyu.META_COLS):
        w.insert(0, c, df[c].iloc[0])
    return w


def build_windows(sessions: list[pd.DataFrame], cfg: BackyConfig, imu_ids=(1, 2, 3),
                  raw: bool = False, verbose: bool = True) -> pd.DataFrame:
    parts = []
    for i, df in enumerate(sessions, 1):
        for k in imu_ids:
            parts.append(session_windows(df, k, cfg, raw=raw))
        if verbose and (i % 10 == 0 or i == len(sessions)):
            print(f"windows: {i}/{len(sessions)} sessions")
    return pd.concat([p for p in parts if not p.empty], ignore_index=True)


def training_view(windows: pd.DataFrame, target: str, min_purity: float) -> pd.DataFrame:
    """Rows usable for training on ``target``: label present and purity above the threshold."""
    keep = windows[target].notna() & (windows[f"{target}_purity"] >= min_purity)
    return windows.loc[keep].reset_index(drop=True)
