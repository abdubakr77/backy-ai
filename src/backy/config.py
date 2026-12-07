"""Central configuration for the Backy AI pipeline.

Plain dataclasses (no YAML dependency) so that a notebook can do::

    from backy.config import BackyConfig
    cfg = BackyConfig()
    cfg.windows.window_s = 3.0

Every number here is an engineering default, not a medical threshold.
Values marked VERIFY must be confirmed against the real data in
``notebooks/01_data_audit.ipynb``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


def find_repo_root(start: Path | None = None) -> Path:
    """Walk up from ``start`` (default: cwd) until the folder holding pyproject.toml."""
    here = (start or Path.cwd()).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists():
            return p
    return here


@dataclass
class Paths:
    root: Path = field(default_factory=find_repo_root)
    polyu_subdir: str = "polyu"          # "polyu_fake" for the synthetic stand-in

    @property
    def polyu_raw(self) -> Path:
        return self.root / "data" / "raw" / self.polyu_subdir

    @property
    def audit_decisions(self) -> Path:
        return self.interim / f"audit_decisions_{self.polyu_subdir}.json"

    @property
    def backy_raw(self) -> Path:
        return self.root / "data" / "raw" / "backy"

    @property
    def interim(self) -> Path:
        return self.root / "data" / "interim"

    @property
    def processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    def ensure(self) -> "Paths":
        for p in (self.interim, self.processed, self.models,
                  self.reports / "figures", self.reports / "metrics"):
            p.mkdir(parents=True, exist_ok=True)
        return self


@dataclass
class MarkerConfig:
    # Marker axes: X right, Y up.  The paper's figure says Z forward, but the data says Z points
    # BACKWARD: the 90-degree forward flexions give sagittal angles down to -90 with forward_sign=+1,
    # and only forward_sign=-1 makes all 3 IMUs agree with the markers on both axes (audit 2026-12-06).
    right_axis: int = 0
    up_axis: int = 1
    forward_axis: int = 2
    # Flip to -1 if notebook 01 shows forward bends giving negative sagittal angles (or right -> left).
    forward_sign: float = -1.0
    right_sign: float = 1.0
    # Markers were placed ~5 cm apart on the strap (paper). Used only for QC.
    spacing_ok_mm: tuple[float, float] = (35.0, 65.0)


@dataclass
class ImuConfig:
    # The Backy device is ONE IMU at T4 (~11 cm below C7).  PolyU IMUs sit 11.5, 32 and 44 cm below C7 (paper);
    # IMU 1 is at the device position, so the product model is trained on IMU 1.  2 and 3 are comparisons only.
    imu_id: int = 1
    # Sensor axis that points roughly to the wearer's right, and its sign.  VERIFY in notebook 01
    # (the audit correlates IMU tilt with marker tilt and tells you whether to flip).
    right_axis: int = 0
    right_sign: float = 1.0
    # Per-IMU override {imu_id: (axis, sign)}, filled by notebook 01 (pipeline.imu_axis_search).
    mount: dict = field(default_factory=dict)
    # Units are not documented in the CSV header.  VERIFY: magnitude at rest ~1 -> g, ~9.81 -> m/s^2.
    gyro_units: str = "deg/s"          # "deg/s" or "rad/s"
    gravity_lowpass_s: float = 0.5     # moving-average length used to estimate gravity
    # How the upright reference is chosen on PolyU sessions:
    #   "first_seconds"  mean gravity over the first `calibration_s` of the session - mimics the
    #                    Backy "Calibrate" button; only valid if trials start upright (VERIFY).
    #   "marker_upright" gravity over frames the markers call Upright - an upper bound that uses
    #                    marker information, report it separately.
    calibration: str = "first_seconds"
    calibration_s: float = 2.0

    def mount_for(self, imu_id: int) -> tuple[int, float]:
        axis, sign = self.mount.get(imu_id, self.mount.get(str(imu_id), (self.right_axis, self.right_sign)))
        return int(axis), float(sign)


@dataclass
class LabelConfig:
    lean_threshold_deg: float = 10.0       # pseudo-label threshold, NOT a clinical cut-off
    baseline_lowest_percent: float = 10.0  # near-upright reference = lowest X% tilt frames
    baseline_scope: str = "subject"        # "subject" or "session"
    # Training target: "sagittal_class", "lateral_class", "posture_core" or "posture_fine".
    target: str = "posture_core"


@dataclass
class WindowConfig:
    window_s: float = 2.0
    hop_s: float = 0.5
    min_fill_ratio: float = 0.8     # min fraction of expected samples present in a window
    min_label_purity: float = 0.8   # drop ambiguous transition windows from training


@dataclass
class MovementConfig:
    # Window is "still" when gyro magnitude p90 and acc-magnitude std are both below these.
    # Units follow ImuConfig.gyro_units after conversion to deg/s.  Tune on Backy data.
    still_gyro_p90_dps: float = 8.0
    still_acc_std_g: float = 0.02
    active_gyro_p90_dps: float = 40.0


@dataclass
class AlertConfig:
    still_limit_s: float = 30 * 60        # alert after 30 min without meaningful movement
    posture_limit_s: float = 60.0         # alert after 60 s continuously in a lean class
    min_confidence: float = 0.6           # ignore low-confidence posture predictions
    cooldown_s: float = 10 * 60           # minimum gap between two alerts of the same kind
    response_window_s: float = 120.0      # user "responded" if they move/correct within this
    # Personalisation bounds: the policy adapts the limits within these ranges.
    still_limit_range_s: tuple[float, float] = (15 * 60, 60 * 60)
    posture_limit_range_s: tuple[float, float] = (30.0, 300.0)
    demo_time_scale: float = 1.0          # e.g. 60 -> 30 min becomes 30 s for a live demo


@dataclass
class CVConfig:
    n_splits: int = 5
    random_state: int = 42
    n_jobs: int = 4


@dataclass
class BackyConfig:
    paths: Paths = field(default_factory=Paths)
    markers: MarkerConfig = field(default_factory=MarkerConfig)
    imu: ImuConfig = field(default_factory=ImuConfig)
    labels: LabelConfig = field(default_factory=LabelConfig)
    windows: WindowConfig = field(default_factory=WindowConfig)
    movement: MovementConfig = field(default_factory=MovementConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)
    cv: CVConfig = field(default_factory=CVConfig)


def save_audit_decisions(cfg: BackyConfig, **extra) -> Path:
    """Persist what notebook 01 verified so later notebooks use the same settings."""
    path = cfg.paths.audit_decisions
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"gyro_units": cfg.imu.gyro_units, "calibration": cfg.imu.calibration,
               "mount": {str(k): list(v) for k, v in cfg.imu.mount.items()}, **extra}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def apply_audit_decisions(cfg: BackyConfig) -> dict:
    """Load notebook 01 decisions into ``cfg`` (no-op with a warning if 01 was not run)."""
    path = cfg.paths.audit_decisions
    if not path.exists():
        print(f"WARNING: {path.name} not found - run notebooks/01_data_audit.ipynb first; using defaults.")
        return {}
    d = json.loads(path.read_text(encoding="utf-8"))
    cfg.imu.gyro_units = d.get("gyro_units", cfg.imu.gyro_units)
    cfg.imu.calibration = d.get("calibration", cfg.imu.calibration)
    cfg.imu.mount = {int(k): tuple(v) for k, v in d.get("mount", {}).items()}
    return d
