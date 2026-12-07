"""Streaming engine: raw IMU rows in, one app-ready result every 0.5 s out.

The same code runs offline (notebook 05 replays a recorded trial) and live (the demo
server). Output format: docs/api_contract.md.

    engine = StreamingEngine(cfg, mapping)       # mapping = the 4 numbers from notebook 03
    engine.calibrate_frame(upright_rows)         # about 3 s while the user sits upright
    for result in engine.push_frame(rows):       # rows from backy_device.payload_to_frame
        send_to_app(result)

What happens for every window (2 s, every 0.5 s):
  1. tilt from the 6 IMU columns, relative to the calibration (processing/orientation.py)
  2. IMU angles -> true degrees with the straight lines (models/angle_mapping.py)
  3. threshold rule with THIS user's threshold -> "Forward + Left" etc. (labels/posture.py)
  4. movement state from gyro and shaking (labels/movement.py)
  5. alert decision + personalisation (alerts/policy.py)

The device columns use the names of PolyU IMU 1 (data/backy_device.py), so imu_id is 1.
"""
import numpy as np

from backy.alerts.policy import AlertPolicy, UserProfile
from backy.config import BackyConfig
from backy.data.polyu import imu_cols
from backy.features.imu import sample_signals, window_features
from backy.labels.movement import movement_state
from backy.labels.posture import posture_labels
from backy.models.angle_mapping import IDENTITY, map_angles
from backy.processing.orientation import CalibrationFrame, sampling_rate


def label_confidence(sagittal_deg, lateral_deg, threshold):
    """0.5 when an angle sits right on the threshold, close to 1 when both are far from it."""
    margin = min(abs(abs(sagittal_deg) - threshold), abs(abs(lateral_deg) - threshold))
    return float(1 / (1 + np.exp(-margin / 2.0)))


class StreamingEngine:
    def __init__(self, cfg=None, mapping=None, profile=None, imu_id=1, mount=None):
        self.cfg = cfg or BackyConfig()
        self.mapping = mapping or IDENTITY
        self.method = "imu_tilt_mapping" if mapping else "imu_tilt"
        self.imu_id = imu_id
        # Backy device: the hardware mount. PolyU replay: pass cfg.imu.polyu_mount[imu_id].
        self.mount = mount or (self.cfg.imu.device_right_axis, self.cfg.imu.device_right_sign)
        profile = profile or UserProfile(lean_threshold_deg=self.cfg.labels.lean_threshold_deg)
        self.policy = AlertPolicy(self.cfg.alerts, profile)
        self.window_s = self.cfg.windows.window_s
        self.hop_s = self.cfg.windows.hop_s
        self.frame = None
        self.t = np.empty(0)
        self.acc = np.empty((0, 3))
        self.gyr = np.empty((0, 3))
        self.next_emit = None

    def calibrate(self, acc_upright):
        """acc_upright: accelerometer rows (g) while the user sits upright for about 3 s."""
        acc_upright = np.asarray(acc_upright, dtype=float)
        g_ref = np.nanmean(acc_upright, axis=0)
        axis, sign = self.mount
        self.frame = CalibrationFrame.from_reference(g_ref, axis, sign)
        # the user should be still during calibration; the app can ask to retry if not
        steadiness = float(np.nanstd(np.linalg.norm(acc_upright, axis=1)))
        return {"calibrated": True, "frame": self.frame.to_dict(),
                "steadiness_std_g": round(steadiness, 4), "ok": steadiness < 0.05}

    def calibrate_frame(self, df):
        return self.calibrate(df[imu_cols(self.imu_id, "acc")].to_numpy(float))

    def push_frame(self, df):
        """Push rows of a table with t_s and imu{k}_acc_* / imu{k}_gyr_* columns."""
        return self.push(df["t_s"].to_numpy(float),
                         df[imu_cols(self.imu_id, "acc")].to_numpy(float),
                         df[imu_cols(self.imu_id, "gyr")].to_numpy(float))

    def push(self, t_s, acc, gyr):
        """Add new rows (time s, acc g, gyro deg/s). Returns the results of the windows now complete."""
        if self.frame is None:
            raise RuntimeError("call calibrate() first")
        self.t = np.concatenate([self.t, np.asarray(t_s, dtype=float)])
        self.acc = np.vstack([self.acc, np.asarray(acc, dtype=float)])
        self.gyr = np.vstack([self.gyr, np.asarray(gyr, dtype=float)])
        if self.next_emit is None:
            self.next_emit = self.t[0] + self.window_s

        results = []
        while self.t[-1] >= self.next_emit:
            results.append(self.emit(self.next_emit))
            self.next_emit += self.hop_s

        # keep only the rows the next windows (and the gravity average) still need
        keep_from = self.next_emit - self.window_s - self.cfg.imu.gravity_lowpass_s - 1.0
        k = np.searchsorted(self.t, keep_from)
        self.t, self.acc, self.gyr = self.t[k:], self.acc[k:], self.gyr[k:]
        return results

    def emit(self, t_end):
        lowpass_n = max(1, round(self.cfg.imu.gravity_lowpass_s * sampling_rate(self.t)))
        sig = sample_signals(self.t, self.acc, self.gyr, self.frame, lowpass_n)
        i0 = int(np.searchsorted(self.t, t_end - self.window_s, side="left"))
        i1 = int(np.searchsorted(self.t, t_end, side="left"))
        if i1 - i0 < 3:
            return {"t": round(t_end, 2), "status": "insufficient_samples"}
        f = window_features(sig, i0, i1)

        sag, lat = map_angles([f["sag_mean"]], [f["lat_mean"]], self.mapping)
        sag, lat = float(sag[0]), float(lat[0])
        threshold = self.policy.lean_threshold()
        labels = posture_labels([sag], [lat], threshold).iloc[0]
        confidence = label_confidence(sag, lat, threshold) if labels["posture"] is not None else 0.0

        movement = str(movement_state([f["gyr_mag_p90"]], [f["acc_mag_std"]], self.cfg.movement)[0])
        decision = self.policy.update(t_end, labels["posture"], confidence, movement)
        return {
            "t": round(t_end, 2),
            "posture": {"label": labels["posture"],
                        "sagittal": labels["sagittal_class"],
                        "lateral": labels["lateral_class"],
                        "sagittal_deg": round(sag, 1),
                        "lateral_deg": round(lat, 1),
                        "threshold_deg": round(threshold, 1),
                        "confidence": round(confidence, 3)},
            "movement": movement,
            "static_duration_s": decision["static_duration_s"],
            "posture_duration_s": decision["posture_duration_s"],
            "alert": decision["alert"],
            "method": self.method,
        }
