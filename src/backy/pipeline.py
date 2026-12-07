"""PolyU files -> window table. The notebooks call these steps one at a time:

    sessions, skipped = load_polyu(cfg)                    # files -> tables
    sessions = add_marker_angles(sessions, cfg)            # marker tilt of every frame
    quality = session_quality(sessions)                    # one row per file
    refs = compute_references(sessions, cfg)               # each subject's upright marker angle
    sessions = add_true_angles(sessions, refs, cfg)        # "true" angles + labels per frame
    windows = build_windows(sessions, cfg, "subject_first_trial")   # IMU features + true angles

The markers are the answer key: they give the true angles, they are never a model input.
"""
import numpy as np
import pandas as pd

from backy.data import polyu
from backy.features.imu import sample_signals, session_features
from backy.labels.posture import posture_labels, subject_reference
from backy.processing.markers import spine_angles
from backy.processing.orientation import CalibrationFrame, lowpass, sampling_rate, tilt_angles

CALIBRATIONS = ["subject_first_trial", "marker_upright"]


def load_polyu(cfg, verbose=True):
    root = cfg.paths.polyu_raw
    if not polyu.find_csv_files(root):
        raise FileNotFoundError(f"No PolyU files under {root}. See data/README.md.")
    return polyu.load_all(root, verbose=verbose)


def session_info(df):
    """(subject_id, session_id) of a session table."""
    return df["subject_id"].iloc[0], df["session_id"].iloc[0]


# ---------------------------------------------------------------- markers (answer key)

def add_marker_angles(sessions, cfg):
    out = []
    for df in sessions:
        geo = spine_angles(polyu.marker_array(df), cfg.markers)
        df = df.copy()
        df["sagittal_raw_deg"] = geo["sagittal_deg"]
        df["lateral_raw_deg"] = geo["lateral_deg"]
        df["spacing_median_mm"] = geo["spacing_median_mm"]
        df["spacing_ok_ratio"] = geo["spacing_ok_ratio"]
        df["markers_valid"] = geo["valid"]
        out.append(df)
    return out


def session_quality(sessions):
    """One row per file: sampling rate, gaps, marker checks, and unit checks for each IMU."""
    rows = []
    for df in sessions:
        subject, session = session_info(df)
        t = df["t_s"].to_numpy()
        steps = np.diff(t)
        row = {
            "subject_id": subject, "session_id": session, "rows": len(df), "duration_s": float(t[-1]),
            "fs_hz": sampling_rate(t),
            "gap_ratio": float(np.mean(steps > 3 * np.median(steps))),
            "marker_valid_ratio": float(df["markers_valid"].mean()),
            "spacing_median_mm": float(np.nanmedian(df["spacing_median_mm"])),
            "spacing_ok_ratio": float(np.nanmean(df["spacing_ok_ratio"])),
        }
        for k in range(1, polyu.N_IMUS + 1):
            acc = df[polyu.imu_cols(k, "acc")].to_numpy(float)
            gyr = df[polyu.imu_cols(k, "gyr")].to_numpy(float)
            row[f"imu{k}_missing_ratio"] = float(np.isnan(np.c_[acc, gyr]).mean())
            # units: |acc| at rest is about 1 in g (9.81 in m/s^2); gyro p99 is tens of deg/s (1-3 in rad/s)
            row[f"imu{k}_acc_size_median"] = float(np.nanmedian(np.linalg.norm(acc, axis=1)))
            row[f"imu{k}_gyr_abs_p99"] = float(np.nanpercentile(np.abs(gyr), 99))
        rows.append(row)
    return pd.DataFrame(rows)


def compute_references(sessions, cfg):
    frames = pd.concat([df[["subject_id", "sagittal_raw_deg", "lateral_raw_deg"]] for df in sessions])
    return subject_reference(frames, cfg.labels.baseline_lowest_percent)


def add_true_angles(sessions, refs, cfg):
    """True angle = marker angle minus the subject's upright reference. Also adds frame labels."""
    ref = refs.set_index("subject_id")
    out = []
    for df in sessions:
        subject, _ = session_info(df)
        df = df.copy()
        df["sagittal_deg"] = df["sagittal_raw_deg"] - ref.loc[subject, "sagittal_ref_deg"]
        df["lateral_deg"] = df["lateral_raw_deg"] - ref.loc[subject, "lateral_ref_deg"]
        labels = posture_labels(df["sagittal_deg"], df["lateral_deg"], cfg.labels.lean_threshold_deg)
        for col in labels.columns:
            df[col] = labels[col].to_numpy()
        out.append(df)
    return out


# ---------------------------------------------------------------- calibration (upright reference)

def first_trial_ids(sessions):
    """subject_id -> session_id of that subject's first trial.

    File names are recording times (e.g. 20201028104639), so the smallest name is the first trial.
    """
    first = {}
    for df in sessions:
        subject, session = session_info(df)
        if subject not in first or session < first[subject]:
            first[subject] = session
    return first


def upright_references(sessions, imu_id, cfg, method):
    """session_id -> mean accelerometer vector while upright (the calibration of that session).

    "subject_first_trial": first calibration_s seconds of the subject's first trial, the same
                           vector for all trials of that subject (the realistic method).
    "marker_upright":      frames of the same trial that the markers call Upright (upper bound,
                           needs add_true_angles first). NaN if the trial has no such frame.
    """
    acc_cols = polyu.imu_cols(imu_id, "acc")
    refs = {}
    if method == "subject_first_trial":
        first = first_trial_ids(sessions)
        subject_ref = {}
        for df in sessions:
            subject, session = session_info(df)
            if session == first[subject]:
                start = df[df["t_s"] < cfg.imu.calibration_s]
                subject_ref[subject] = start[acc_cols].mean().to_numpy()
        for df in sessions:
            subject, session = session_info(df)
            refs[session] = subject_ref[subject]
    elif method == "marker_upright":
        for df in sessions:
            _, session = session_info(df)
            upright = df[df["posture"] == "Upright"]
            refs[session] = upright[acc_cols].mean().to_numpy()
    else:
        raise ValueError(f"unknown calibration method {method!r}, use one of {CALIBRATIONS}")
    return refs


def check_first_trials(sessions, cfg, max_tilt_deg=5.0):
    """Marker check (answer key only): does each subject's first trial START upright?

    The calibration assumes it does. Needs add_true_angles first.
    """
    first = first_trial_ids(sessions)
    rows = []
    for df in sessions:
        subject, session = session_info(df)
        if session != first[subject]:
            continue
        start = df[df["t_s"] < cfg.imu.calibration_s]
        tilt = float(np.hypot(start["sagittal_deg"], start["lateral_deg"]).median())
        rows.append({"subject_id": subject, "first_trial": session,
                     "start_tilt_deg": round(tilt, 2), "starts_upright": tilt <= max_tilt_deg})
    return pd.DataFrame(rows).sort_values("subject_id").reset_index(drop=True)


def lowpass_rows(t_s, cfg):
    """Number of rows in the gravity moving average."""
    return max(1, round(cfg.imu.gravity_lowpass_s * sampling_rate(t_s)))


def imu_axis_search(sessions, imu_id, cfg):
    """Which sensor axis points to the wearer's right? (a mounting fact, not a learned value)

    Try the 6 options (3 axes x 2 signs). For each one, compute the IMU tilt and correlate it
    with the marker tilt. The right option gives two strong POSITIVE correlations.
    Uses the realistic calibration (subject's first trial). Needs add_marker_angles first.
    """
    g_refs = upright_references(sessions, imu_id, cfg, "subject_first_trial")
    rows = []
    for df in sessions:
        _, session = session_info(df)
        acc_lp = lowpass(df[polyu.imu_cols(imu_id, "acc")].to_numpy(float), lowpass_rows(df["t_s"], cfg))
        marker_sag = df["sagittal_raw_deg"].to_numpy()
        marker_lat = df["lateral_raw_deg"].to_numpy()
        for axis in (0, 1, 2):
            for sign in (1.0, -1.0):
                try:
                    frame = CalibrationFrame.from_reference(g_refs[session], axis, sign)
                except ValueError:          # this axis is the one gravity runs along
                    continue
                sag, lat = tilt_angles(acc_lp, frame)
                ok = np.isfinite(sag) & np.isfinite(marker_sag)
                rows.append({"session_id": session, "axis": axis, "sign": sign,
                             "corr_sagittal": np.corrcoef(sag[ok], marker_sag[ok])[0, 1],
                             "corr_lateral": np.corrcoef(lat[ok], marker_lat[ok])[0, 1]})
    table = pd.DataFrame(rows).groupby(["axis", "sign"])[["corr_sagittal", "corr_lateral"]].median()
    table["score"] = table["corr_sagittal"] + table["corr_lateral"]
    return table.sort_values("score", ascending=False)


# ---------------------------------------------------------------- windows

def session_windows(df, imu_id, g_ref, cfg):
    """Features of one IMU in one trial + the true (marker) angles of each window."""
    axis, sign = cfg.imu.polyu_mount[imu_id]
    frame = CalibrationFrame.from_reference(g_ref, axis, sign)
    t = df["t_s"].to_numpy()
    sig = sample_signals(t, df[polyu.imu_cols(imu_id, "acc")].to_numpy(float),
                         df[polyu.imu_cols(imu_id, "gyr")].to_numpy(float),
                         frame, lowpass_rows(t, cfg))
    w = session_features(sig, cfg.windows.window_s, cfg.windows.hop_s, sampling_rate(t),
                         cfg.windows.min_fill_ratio)
    if w.empty:
        return w

    # true angles of a window = median of the marker angles inside it
    true_sag = []
    true_lat = []
    for i0, i1 in zip(w["i0"], w["i1"]):
        true_sag.append(df["sagittal_deg"].iloc[i0:i1].median())
        true_lat.append(df["lateral_deg"].iloc[i0:i1].median())
    w["true_sagittal_deg"] = true_sag
    w["true_lateral_deg"] = true_lat

    subject, session = session_info(df)
    w.insert(0, "imu_id", imu_id)
    w.insert(0, "session_id", session)
    w.insert(0, "subject_id", subject)
    return w


def build_windows(sessions, cfg, calibration, imu_ids=(1, 2, 3), verbose=True):
    """Window table for all sessions, for the given IMUs and calibration method."""
    parts = []
    for imu_id in imu_ids:
        g_refs = upright_references(sessions, imu_id, cfg, calibration)
        for df in sessions:
            _, session = session_info(df)
            if not np.isfinite(g_refs[session]).all():     # marker_upright: no upright frame
                continue
            parts.append(session_windows(df, imu_id, g_refs[session], cfg))
        if verbose:
            print(f"windows: IMU {imu_id} done ({calibration})")
    windows = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    windows.insert(0, "calibration", calibration)
    return windows
