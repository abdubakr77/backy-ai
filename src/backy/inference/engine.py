"""Streaming inference: raw IMU samples in, app-ready JSON results out.

Used identically by the notebooks (replaying a recorded session), the FastAPI demo
server, and later by an on-phone port.  Output schema: ``docs/api_contract.md``.

    engine = StreamingEngine(bundle)          # bundle=None -> physics baseline
    engine.calibrate_frame(upright_rows)      # ~3 s of device rows while the user sits upright
    for result in engine.push_frame(rows):    # rows = standard frame (backy_device.payload_to_frame)
        send_to_app(result)

The Backy device is one IMU at T4 (~11 cm below C7); its 7 columns are mapped to the standard names of PolyU
IMU 1 (backy_device.DEVICE_IMU_ID), the position the product model is trained on.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backy.alerts.policy import AlertPolicy, UserProfile
from backy.config import BackyConfig
from backy.data.polyu import imu_cols
from backy.features.imu import sample_signals, slice_features
from backy.labels.movement import movement_state
from backy.labels.posture import posture_labels
from backy.models.bundle import ModelBundle
from backy.processing.orientation import CalibrationFrame, sampling_rate, to_dps


class StreamingEngine:
    def __init__(self, bundle: ModelBundle | None = None, cfg: BackyConfig | None = None,
                 profile: UserProfile | None = None, fs_hz: float | None = None, imu_id: int | None = None):
        self.cfg = cfg or BackyConfig()
        self.bundle = bundle
        self.window_s = bundle.window_s if bundle else self.cfg.windows.window_s
        self.hop_s = bundle.hop_s if bundle else self.cfg.windows.hop_s
        self.threshold = bundle.lean_threshold_deg if bundle else self.cfg.labels.lean_threshold_deg
        self.fs_hz = fs_hz                    # None -> estimated from the incoming timestamps
        if imu_id is None:
            imu_id = int(bundle.cv_metrics.get("imu_id", 1)) if bundle else 1
        self.imu_id = imu_id
        # PolyU replay: mount found in notebook 01 (cfg after apply_audit_decisions).
        # Backy device: cfg.imu.mount (fill from the hardware photo) or right_axis/right_sign.
        self.mount = self.cfg.imu.mount_for(imu_id)
        self.policy = AlertPolicy(self.cfg.alerts, profile)
        self.frame: CalibrationFrame | None = None
        self.g_scale = 1.0
        self._t = np.empty(0)
        self._acc = np.empty((0, 3))
        self._gyr = np.empty((0, 3))
        self._next_emit: float | None = None

    @property
    def model_name(self) -> str:
        if self.bundle is None:
            return "physics_threshold"
        return type(self.bundle.model[-1]).__name__ if hasattr(self.bundle.model, "steps") else type(self.bundle.model).__name__

    def calibrate(self, acc_upright: np.ndarray) -> dict:
        acc_upright = np.asarray(acc_upright, dtype=float)
        g_ref = np.nanmean(acc_upright, axis=0)
        self.frame = CalibrationFrame.from_reference(g_ref, *self.mount)
        self.g_scale = float(np.linalg.norm(g_ref))
        # posture during calibration should be steady; report it so the app can ask to retry
        spread = float(np.nanstd(np.linalg.norm(acc_upright, axis=1)) / self.g_scale)
        return {"calibrated": True, "frame": self.frame.to_dict(), "steadiness_std_g": round(spread, 4),
                "ok": spread < 0.05}

    def calibrate_frame(self, df: pd.DataFrame) -> dict:
        """Calibrate from standard-format rows (any source) using this engine's IMU."""
        return self.calibrate(df[imu_cols(self.imu_id, "acc")].to_numpy(float))

    def push_frame(self, df: pd.DataFrame, gyro_units: str = "deg/s") -> list[dict]:
        """Push standard-format rows (t_s + imu{k}_acc_*/imu{k}_gyr_*); other IMUs are ignored."""
        return self.push(df["t_s"].to_numpy(float), df[imu_cols(self.imu_id, "acc")].to_numpy(float),
                         to_dps(df[imu_cols(self.imu_id, "gyr")].to_numpy(float), gyro_units))

    def push(self, t_s: np.ndarray, acc: np.ndarray, gyr_dps: np.ndarray) -> list[dict]:
        if self.frame is None:
            raise RuntimeError("call calibrate() first")
        self._t = np.concatenate([self._t, np.asarray(t_s, float)])
        self._acc = np.vstack([self._acc, np.asarray(acc, float)])
        self._gyr = np.vstack([self._gyr, np.asarray(gyr_dps, float)])
        if self._next_emit is None and len(self._t):
            self._next_emit = self._t[0] + self.window_s

        results = []
        while self._next_emit is not None and len(self._t) and self._t[-1] >= self._next_emit:
            results.append(self._emit(self._next_emit))
            self._next_emit += self.hop_s
        # keep only what the next windows + low-pass history need
        keep_from = self._next_emit - self.window_s - self.cfg.imu.gravity_lowpass_s - 1.0
        k = np.searchsorted(self._t, keep_from)
        self._t, self._acc, self._gyr = self._t[k:], self._acc[k:], self._gyr[k:]
        return results

    def _emit(self, t_end: float) -> dict:
        fs = self.fs_hz or sampling_rate(self._t)
        fs = fs if np.isfinite(fs) else 50.0
        lp_n = max(1, round(self.cfg.imu.gravity_lowpass_s * fs))
        sig = sample_signals(self._t, self._acc, self._gyr, self.frame, self.g_scale, lp_n)
        i0 = int(np.searchsorted(self._t, t_end - self.window_s, side="left"))
        i1 = int(np.searchsorted(self._t, t_end, side="left"))
        if i1 - i0 < 3:
            return {"t": round(t_end, 2), "status": "insufficient_samples"}
        feats = slice_features(sig, i0, i1, raw=False)

        if self.bundle is None:
            label = posture_labels([feats["sag_mean"]], [feats["lat_mean"]], self.threshold)["posture_core"][0]
            margin = max(abs(feats["sag_mean"]), abs(feats["lat_mean"])) - self.threshold
            confidence = float(1 / (1 + np.exp(-abs(margin) / 2.0)))   # far from the threshold -> confident
        else:
            x = pd.DataFrame([[feats[c] for c in self.bundle.features]], columns=self.bundle.features)
            proba = self.bundle.model.predict_proba(x)[0]
            j = int(np.argmax(proba))
            label, confidence = str(self.bundle.model.classes_[j]), float(proba[j])
            if label == "Neutral":          # single-axis targets (sagittal_class / lateral_class)
                label = "Upright"

        movement = str(movement_state([feats["gyr_mag_p90"]], [feats["acc_mag_std_g"]], self.cfg.movement)[0])
        decision = self.policy.update(t_end, label, confidence, movement)
        return {
            "t": round(t_end, 2),
            "posture": {"label": label, "confidence": round(confidence, 3),
                        "sagittal_deg": round(float(feats["sag_mean"]), 1),
                        "lateral_deg": round(float(feats["lat_mean"]), 1)},
            "movement": movement,
            **decision,
            "model": self.model_name,
        }
