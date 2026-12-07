"""Unit + end-to-end tests on synthetic data.  Run:  pytest -q"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synthetic import TO_MARKERS, TO_SENSOR, rotation, write_fake_polyu  # noqa: E402

from backy.alerts.policy import AlertPolicy, UserProfile  # noqa: E402
from backy.config import AlertConfig, BackyConfig, Paths  # noqa: E402
from backy.labels.posture import posture_labels  # noqa: E402
from backy.processing.markers import spine_angles  # noqa: E402
from backy.processing.orientation import CalibrationFrame, lowpass, tilt_angles  # noqa: E402
from backy.processing.windows import window_bounds  # noqa: E402


def test_marker_angles_recover_known_lean():
    local = np.stack([np.zeros(10), np.arange(10) * 50.0, np.zeros(10)], axis=1)
    for sag, lat in [(0, 0), (30, 0), (-20, 0), (0, 15), (0, -25), (70, 0)]:
        pts = ((local @ rotation(sag, 0).T) if lat == 0 else (local @ rotation(0, lat).T)) @ TO_MARKERS.T
        rng = np.random.default_rng(0)
        pts = pts[rng.permutation(10)]                     # order must not matter
        g = spine_angles(pts[None])
        assert abs(g["sagittal_deg"][0] - sag) < 0.5, (sag, g["sagittal_deg"][0])
        assert abs(g["lateral_deg"][0] - lat) < 0.5, (lat, g["lateral_deg"][0])
        assert abs(g["spacing_median_mm"][0] - 50.0) < 1e-6


def test_marker_nan_frame_is_invalid():
    pts = np.zeros((2, 10, 3))
    pts[0, :, 1] = np.arange(10) * 50.0
    pts[1, 3, 0] = np.nan
    g = spine_angles(pts)
    assert g["valid"].tolist() == [True, False]
    assert np.isnan(g["sagittal_deg"][1])


def test_imu_tilt_matches_body_lean_and_is_mount_invariant():
    upright = TO_SENSOR @ np.array([0, 1.0, 0])
    # mount the sensor rotated arbitrarily on the body: sensor = M @ body
    m = rotation(37, -12)[[0, 1, 2]]
    for sag, lat in [(20, 0), (-15, 0), (0, 18), (0, -10)]:
        acc_body = TO_SENSOR @ rotation(sag, lat).T @ np.array([0, 1.0, 0])
        frame = CalibrationFrame.from_reference(m @ upright, right_axis=0)
        # right axis of the sensor is no longer the body right axis -> use a frame built in body coords
        frame_body = CalibrationFrame.from_reference(upright, right_axis=0)
        s, l = tilt_angles(acc_body[None], frame_body)
        assert abs(s[0] - sag) < 1e-6 and abs(l[0] - lat) < 1e-6, (sag, lat, s, l)
        # total tilt magnitude is invariant to the mount even if axes are mislabelled
        s2, l2 = tilt_angles((m @ acc_body)[None], frame)
        assert abs(np.hypot(s2[0], l2[0]) - np.hypot(sag, lat)) < 1.0


def test_lowpass_is_causal_and_nan_aware():
    x = np.array([[1.0], [np.nan], [3.0], [5.0]])
    y = lowpass(x, 2)
    assert np.allclose(y[:, 0], [1.0, 1.0, 3.0, 4.0])


def test_window_bounds_time_aligned():
    t = np.arange(0, 10, 0.1)
    w = window_bounds(t, 2.0, 0.5)
    assert w[0][0] == 0 and w[0][1] == 20 and abs(w[0][2] - 2.0) < 1e-9
    assert all(e - s in (19, 20, 21) for s, e, _ in w)


def test_posture_labels():
    df = posture_labels([0, 15, -15, 0, 0, 20, 12], [0, 0, 0, 15, -15, 12, 20], 10)
    assert df["posture_core"].tolist() == ["Upright", "Forward", "Backward", "Right", "Left", "Forward", "Right"]
    assert df["posture"].tolist()[5] == "Forward + Right"


def test_alert_policy_stillness_and_personalisation():
    cfg = AlertConfig(still_limit_s=60, cooldown_s=30, response_window_s=10,
                      still_limit_range_s=(30, 600), posture_limit_s=20)
    pol = AlertPolicy(cfg)
    alerts = []
    for t in np.arange(0, 200, 1.0):
        out = pol.update(t, "Upright", 0.9, "still")
        if out["alert"]:
            alerts.append((t, out["alert"]))
    assert alerts and alerts[0][0] == 60.0 and alerts[0][1]["type"] == "move_break"
    # ignored alerts stretch the limit and escalate
    assert pol.profile.stretch["move_break"] > 1.0
    assert pol.profile.escalation["move_break"] >= 2
    # a response resets escalation
    pol.update(500, "Upright", 0.9, "still")
    pol.waiting["move_break"] = 500
    pol.update(505, "Upright", 0.9, "active")
    assert pol.profile.escalation["move_break"] == 1


def test_alert_policy_posture_bout():
    pol = AlertPolicy(AlertConfig(posture_limit_s=20, posture_limit_range_s=(5, 100), cooldown_s=60))
    fired = [t for t in np.arange(0, 40, 1.0)
             if pol.update(t, "Forward", 0.9, "micro")["alert"]]
    assert fired == [20.0]
    # low confidence does not start a bout
    pol2 = AlertPolicy(AlertConfig(posture_limit_s=20, posture_limit_range_s=(5, 100)))
    assert not any(pol2.update(t, "Forward", 0.3, "micro")["alert"] for t in np.arange(0, 40, 1.0))


def test_lean_threshold_is_personal_and_adapts():
    cfg = AlertConfig(posture_limit_s=10, posture_limit_range_s=(5, 100), cooldown_s=20, response_window_s=5)
    pol = AlertPolicy(cfg, UserProfile(lean_threshold_deg=12.0))
    assert pol.lean_threshold() == 12.0
    for t in np.arange(0, 52, 1.0):                       # leans forward and ignores the alerts
        pol.update(t, "Forward", 0.9, "micro")
    sent = pol.profile.alerts_sent["posture_correction"]
    ignored = sent - len(pol.waiting)
    assert ignored >= 2 and pol.lean_threshold() == 12.0 + ignored * cfg.threshold_step_deg
    before = pol.lean_threshold()
    pol.update(52, "Upright", 0.9, "micro")                # responds to the last alert
    assert pol.lean_threshold() == before - cfg.threshold_step_deg / 2
    assert AlertPolicy(cfg, UserProfile(lean_threshold_deg=30.0)).lean_threshold() == 20.0   # range limit


def test_end_to_end_pipeline_and_engine(tmp_path):
    from backy import pipeline
    from backy.features.imu import FEATURE_COLUMNS
    from backy.inference.engine import StreamingEngine
    from backy.models.evaluation import angle_report, cv_classifier, cv_mapping, per_subject_report
    from backy.models.zoo import posture_classifier

    write_fake_polyu(tmp_path / "data" / "raw" / "polyu", n_subjects=4, sessions_per_subject=1, duration_s=55)
    (tmp_path / "pyproject.toml").write_text("")
    cfg = BackyConfig(paths=Paths(root=tmp_path))

    sessions, skipped = pipeline.load_polyu(cfg, verbose=False)
    assert len(sessions) == 4 and skipped.empty
    sessions = pipeline.add_marker_angles(sessions, cfg)
    q = pipeline.session_quality(sessions)
    assert (q["marker_valid_ratio"] == 1).all() and q["fs_hz"].between(49, 51).all()
    refs = pipeline.compute_references(sessions, cfg)
    sessions = pipeline.add_true_angles(sessions, refs, cfg)
    windows = pipeline.build_windows(sessions, cfg, "subject_first_trial", imu_ids=(1,), verbose=False)
    truth = posture_labels(windows["true_sagittal_deg"], windows["true_lateral_deg"], 10.0)
    train = windows.assign(posture_core=truth["posture_core"].to_numpy())
    assert set(train["posture_core"]) >= {"Upright", "Forward", "Backward", "Left", "Right"}

    # main method (mapping + threshold) must agree with the marker labels on clean synthetic data
    pred_sag, pred_lat, lines = cv_mapping(train, n_splits=4)
    assert len(lines) == 4 and np.isfinite(pred_sag).all()
    report = angle_report(train["true_sagittal_deg"], train["true_lateral_deg"], pred_sag, pred_lat, 10.0)
    assert report["core_accuracy"] > 0.9 and report["mae_sagittal_deg"] < 3.0, report
    assert len(per_subject_report(train, pred_sag, pred_lat, 10.0)) == 4

    pred = cv_classifier(train, FEATURE_COLUMNS, train["posture_core"], posture_classifier, n_splits=4, verbose=False)
    assert len(pred) == len(train) and set(pred) <= set(train["posture_core"])

    # streaming engine reproduces offline physics predictions on a replay
    df = sessions[0]
    from backy.data.polyu import imu_cols
    a = df[imu_cols(1, "acc")].to_numpy()
    g = df[imu_cols(1, "gyr")].to_numpy()
    t = df["t_s"].to_numpy()
    eng = StreamingEngine(cfg)
    eng.calibrate(a[t < cfg.imu.calibration_s])
    results = []
    for i in range(0, len(t), 25):                      # 0.5 s BLE packets
        results += eng.push(t[i:i + 25], a[i:i + 25], g[i:i + 25])
    offline = windows[windows["session_id"] == df["session_id"].iloc[0]]
    on = {round(r["t"], 2): r["posture"]["sagittal_deg"] for r in results}
    off = {round(te, 2): s for te, s in zip(offline["t_end"], offline["sag_mean"])}
    common = sorted(set(on) & set(off))
    assert len(common) > 50
    assert max(abs(on[k] - off[k]) for k in common) < 0.2


def test_imu_axis_search_finds_mount(tmp_path):
    from backy import pipeline
    write_fake_polyu(tmp_path / "data" / "raw" / "polyu", n_subjects=1, sessions_per_subject=1, duration_s=55)
    (tmp_path / "pyproject.toml").write_text("")
    cfg = BackyConfig(paths=Paths(root=tmp_path))
    sessions, _ = pipeline.load_polyu(cfg, verbose=False)
    sessions = pipeline.add_marker_angles(sessions, cfg)
    best = pipeline.imu_axis_search(sessions, 1, cfg).index[0]
    assert best == (0, 1.0), best



def _fake_device_csv(path, fs=100.0, duration_s=30.0):
    """Synthetic session (PolyU IMU 1 signals) written with the 7-column device header."""
    from synthetic import session_frame
    from backy.data.backy_device import DEVICE_COLUMNS
    df = session_frame(duration_s, fs, seed=7)
    out = {"timestamp_ms": (df["Elapsed Millisecond"] + 120000).round().astype(int)}
    for kind in ("Acceleration", "AngularVelocity"):
        for ax in "XYZ":
            out[f"{kind}_{ax}"] = df[f"IMU 1 - {kind} {ax}"]
    dev = pd.DataFrame(out)
    assert list(dev.columns) == DEVICE_COLUMNS          # exactly the 7 contract columns, in order
    path.parent.mkdir(parents=True, exist_ok=True)
    dev.to_csv(path, index=False)
    return dev


def test_device_contract_7_columns_and_quality(tmp_path):
    from backy.data.backy_device import device_quality, load_device_session, payload_to_frame
    dev = _fake_device_csv(tmp_path / "P01" / "s1.csv", fs=100.0)
    d = load_device_session(tmp_path / "P01" / "s1.csv")
    assert d["t_s"].iloc[0] == 0 and d["subject_id"].iloc[0] == "P01"
    assert "imu1_acc_x" in d.columns                    # device IMU = PolyU IMU 1 position
    q = device_quality(d)
    assert q["fs_ok"] and q["acc_units_ok"] and q["missing_ratio"] == 0, q
    f = payload_to_frame(dev.iloc[:5].to_dict(orient="records"))
    assert f["t_s"].iloc[0] == 120.0                    # batch time not re-zeroed
    bad = dev.drop(columns=["AngularVelocity_Y"])
    try:
        payload_to_frame(bad.iloc[:5].to_dict(orient="records"))
        raise AssertionError("missing column must be rejected")
    except ValueError as e:
        assert "AngularVelocity_Y" in str(e)


def test_engine_on_device_rows_any_rate(tmp_path):
    """Same session at 60 Hz and 100 Hz -> same posture timeline (engine works on time, not row counts)."""
    from backy.data.backy_device import load_device_session, payload_to_frame
    from backy.inference.engine import StreamingEngine
    labels = {}
    for fs in (60.0, 100.0):
        dev = _fake_device_csv(tmp_path / f"P01/s_{int(fs)}.csv", fs=fs, duration_s=40.0)
        d = load_device_session(tmp_path / f"P01/s_{int(fs)}.csv")
        eng = StreamingEngine(BackyConfig())                         # fs estimated from timestamps
        assert eng.imu_id == 1
        eng.calibrate_frame(d[d["t_s"] < 2.0])
        res = []
        step = int(fs // 2)                                          # ~0.5 s batches
        for i in range(0, len(dev), step):
            res += eng.push_frame(payload_to_frame(dev.iloc[i:i + step].to_dict(orient="records")))
        labels[fs] = {round(r["t"] - 120.0, 1): r["posture"]["label"] for r in res}
    common = sorted(set(labels[60.0]) & set(labels[100.0]))
    agree = np.mean([labels[60.0][k] == labels[100.0][k] for k in common])
    assert len(common) > 60 and agree > 0.95, agree
    assert {"Forward", "Backward", "Left", "Right", "Upright"} <= set(labels[100.0].values())


def test_subject_first_trial_calibration(tmp_path):
    from backy import pipeline
    write_fake_polyu(tmp_path / "data" / "raw" / "polyu", n_subjects=2, sessions_per_subject=2, duration_s=30)
    (tmp_path / "pyproject.toml").write_text("")
    cfg = BackyConfig(paths=Paths(root=tmp_path))
    sessions, _ = pipeline.load_polyu(cfg, verbose=False)
    sessions = pipeline.add_marker_angles(sessions, cfg)
    sessions = pipeline.add_true_angles(sessions, pipeline.compute_references(sessions, cfg), cfg)

    first = pipeline.first_trial_ids(sessions)
    assert first == {"S01": "S01/Trial_1", "S02": "S02/Trial_1"}
    refs = pipeline.upright_references(sessions, 1, cfg, "subject_first_trial")
    first_df = next(df for df in sessions if df["session_id"].iloc[0] == "S01/Trial_1")
    expected = first_df.loc[first_df["t_s"] < cfg.imu.calibration_s, ["imu1_acc_x", "imu1_acc_y", "imu1_acc_z"]].mean()
    assert np.allclose(refs["S01/Trial_1"], expected) and np.allclose(refs["S01/Trial_2"], expected)

    check = pipeline.check_first_trials(sessions, cfg)
    assert check["starts_upright"].all() and len(check) == 2


def test_angle_mapping_recovers_a_known_line(tmp_path):
    from backy.models.angle_mapping import fit_mapping, load_mapping, map_angles, save_mapping
    rng = np.random.default_rng(1)
    true_sag = rng.uniform(-30, 90, 500)
    true_lat = rng.uniform(-40, 40, 500)
    windows = pd.DataFrame({"true_sagittal_deg": true_sag, "true_lateral_deg": true_lat,
                            "sag_mean": (true_sag - 2.0) / 1.5 + rng.normal(0, 0.5, 500),   # IMU sees 2/3
                            "lat_mean": true_lat / 1.3 + rng.normal(0, 0.5, 500)})
    windows.loc[3, "sag_mean"] = np.nan                                                 # missing value is skipped
    m = fit_mapping(windows)
    assert abs(m["sagittal"]["a"] - 1.5) < 0.05 and abs(m["sagittal"]["b"] - 2.0) < 0.5
    assert abs(m["lateral"]["a"] - 1.3) < 0.05 and abs(m["lateral"]["b"]) < 0.5
    sag, lat = map_angles([20.0], [10.0], m)
    assert abs(sag[0] - 32.0) < 1.0 and abs(lat[0] - 13.0) < 1.0
    save_mapping(str(tmp_path / "m.json"), m, note="test")
    assert load_mapping(str(tmp_path / "m.json")) == m


def test_mapping_learns_partial_imu_angle_end_to_end(tmp_path):
    """The fake IMU sees 2/3 of the trunk angle (like real IMU 1); the mapping must undo it."""
    from backy import pipeline
    from backy.models.angle_mapping import fit_mapping, map_angles
    write_fake_polyu(tmp_path / "data" / "raw" / "polyu", n_subjects=3, sessions_per_subject=1,
                     duration_s=33, imu_gain=2 / 3)
    (tmp_path / "pyproject.toml").write_text("")
    cfg = BackyConfig(paths=Paths(root=tmp_path))
    sessions, _ = pipeline.load_polyu(cfg, verbose=False)
    sessions = pipeline.add_marker_angles(sessions, cfg)
    sessions = pipeline.add_true_angles(sessions, pipeline.compute_references(sessions, cfg), cfg)
    windows = pipeline.build_windows(sessions, cfg, "subject_first_trial", imu_ids=(1,), verbose=False)
    m = fit_mapping(windows)
    assert 1.35 < m["sagittal"]["a"] < 1.75 and 1.35 < m["lateral"]["a"] < 1.75, m
    sag, _ = map_angles(windows["sag_mean"], windows["lat_mean"], m)
    error_raw = np.mean(np.abs(windows["sag_mean"] - windows["true_sagittal_deg"]))
    error_mapped = np.mean(np.abs(sag - windows["true_sagittal_deg"]))
    assert error_mapped < 0.6 * error_raw, (error_raw, error_mapped)


def test_engine_uses_mapping_and_personal_threshold(tmp_path):
    from backy.data.backy_device import load_device_session
    from backy.inference.engine import StreamingEngine
    _fake_device_csv(tmp_path / "P01" / "s1.csv", fs=100.0, duration_s=40.0)
    d = load_device_session(tmp_path / "P01" / "s1.csv")
    mapping = {"sagittal": {"a": 1.5, "b": 0.0}, "lateral": {"a": 1.5, "b": 0.0}}
    runs = {}
    for name, m, thr in (("plain", None, 10.0), ("mapped", mapping, 10.0), ("strict", None, 18.0)):
        eng = StreamingEngine(BackyConfig(), mapping=m, profile=UserProfile(lean_threshold_deg=thr))
        eng.calibrate_frame(d[d["t_s"] < 2.0])
        runs[name] = eng.push_frame(d)
    plain = np.array([r["posture"]["sagittal_deg"] for r in runs["plain"]])
    mapped = np.array([r["posture"]["sagittal_deg"] for r in runs["mapped"]])
    big = np.abs(plain) > 5
    assert np.allclose(mapped[big] / plain[big], 1.5, atol=0.02)
    assert runs["mapped"][0]["method"] == "imu_tilt_mapping" and runs["plain"][0]["method"] == "imu_tilt"
    labels = {r["posture"]["label"] for r in runs["plain"]}
    assert "Forward + Right" in labels                        # combined label from the 20/15 deg hold
    def leaning(run):
        return sum(r["posture"]["label"] != "Upright" for r in run)
    assert leaning(runs["strict"]) < leaning(runs["plain"])   # a higher personal threshold leans less often
    assert runs["strict"][0]["posture"]["threshold_deg"] == 18.0
