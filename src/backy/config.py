"""All the settings of the project in one place.

Use it in a notebook like this:

    cfg = BackyConfig()
    cfg.windows.window_s = 3.0

Every number here is an engineering choice, not a medical threshold.
"""
import json
import os
from dataclasses import dataclass, field


def find_repo_root():
    """Go up from the current folder until a folder with pyproject.toml is found."""
    folder = os.path.abspath(os.getcwd())
    while not os.path.exists(os.path.join(folder, "pyproject.toml")):
        parent = os.path.dirname(folder)
        if parent == folder:                      # reached the top of the drive
            return os.path.abspath(os.getcwd())
        folder = parent
    return folder


@dataclass
class Paths:
    root: str = field(default_factory=find_repo_root)
    polyu_folder: str = "polyu"          # "polyu_fake" for the synthetic stand-in data

    @property
    def polyu_raw(self):
        return os.path.join(self.root, "data", "raw", self.polyu_folder)

    @property
    def backy_raw(self):
        return os.path.join(self.root, "data", "raw", "backy")

    @property
    def interim(self):
        return os.path.join(self.root, "data", "interim")

    @property
    def processed(self):
        return os.path.join(self.root, "data", "processed")

    @property
    def models(self):
        return os.path.join(self.root, "models")

    @property
    def metrics(self):
        return os.path.join(self.root, "reports", "metrics")

    @property
    def figures(self):
        return os.path.join(self.root, "reports", "figures")

    @property
    def audit_decisions(self):
        return os.path.join(self.interim, f"audit_decisions_{self.polyu_folder}.json")

    @property
    def windows_file(self):
        return os.path.join(self.processed, f"windows_{self.polyu_folder}.csv.gz")

    @property
    def mapping_file(self):
        return os.path.join(self.models, f"angle_mapping_{self.polyu_folder}.json")

    def make_folders(self):
        for folder in (self.interim, self.processed, self.models, self.metrics, self.figures):
            os.makedirs(folder, exist_ok=True)


@dataclass
class MarkerConfig:
    # Marker axes in the PolyU files: X right, Y up, Z BACKWARD. The paper's figure says Z
    # forward, but with Z forward the 90 degree forward bends come out as -90, and only
    # Z backward makes all 3 IMUs agree with the markers (audit 2026-12-06).
    right_axis: int = 0
    up_axis: int = 1
    forward_axis: int = 2
    forward_sign: float = -1.0
    right_sign: float = 1.0
    # Markers are about 5 cm apart on the strap (paper). Only used as a quality check.
    spacing_ok_mm: tuple = (35.0, 65.0)


@dataclass
class ImuConfig:
    # The device is ONE IMU at T4 (about 11 cm below C7). PolyU IMU 1 sits 11.5 cm below C7,
    # so the product uses IMU 1. IMU 2 (32 cm) and IMU 3 (44 cm) are only for comparison.
    imu_id: int = 1
    # Which sensor axis points to the wearer's right, and its sign, for each PolyU IMU:
    # {imu_id: (axis, sign)}. Found from the data by notebook 01 (pipeline.imu_axis_search);
    # these defaults are its result on the real files (2026-12-06).
    polyu_mount: dict = field(default_factory=lambda: {1: (0, 1.0), 2: (0, 1.0), 3: (1, -1.0)})
    # The same for the Backy device. Fixed by the hardware: VERIFY with the mounting photo.
    device_right_axis: int = 0
    device_right_sign: float = 1.0
    gravity_lowpass_s: float = 0.5       # moving average length used to follow gravity
    # Upright reference ("calibration") used on PolyU:
    #   "subject_first_trial"  first calibration_s seconds of each subject's FIRST trial, used
    #                          for all that subject's trials. Like pressing "Calibrate" once
    #                          when putting the device on. This is the realistic, main method.
    #   "marker_upright"       frames the markers call Upright, per trial. Uses the answer key,
    #                          so it is only an upper bound to report next to the main result.
    calibration: str = "subject_first_trial"
    calibration_s: float = 2.0


@dataclass
class LabelConfig:
    lean_threshold_deg: float = 10.0       # leaning starts here (true-angle degrees), not a clinical cut-off
    baseline_lowest_percent: float = 10.0  # subject's upright marker angle = the lowest 10 % tilt frames


@dataclass
class WindowConfig:
    window_s: float = 2.0
    hop_s: float = 0.5
    min_fill_ratio: float = 0.8     # skip windows with less than 80 % of the expected rows


@dataclass
class MovementConfig:
    # "still" when gyro p90 AND acceleration std are both below these. Gyro in deg/s
    # (checked on all PolyU files, fixed by the device contract). Starting values.
    still_gyro_p90_dps: float = 8.0
    still_acc_std_g: float = 0.02
    active_gyro_p90_dps: float = 40.0


@dataclass
class AlertConfig:
    still_limit_s: float = 30 * 60        # alert after 30 min without real movement
    posture_limit_s: float = 60.0         # alert after 60 s of continuous leaning
    min_confidence: float = 0.6           # ignore windows too close to the lean threshold
    cooldown_s: float = 10 * 60           # minimum gap between two alerts of the same kind
    response_window_s: float = 120.0      # the user "responded" if they move / sit upright within this
    # Personalisation: the policy changes each user's limits only inside these ranges.
    still_limit_range_s: tuple = (15 * 60, 60 * 60)
    posture_limit_range_s: tuple = (30.0, 300.0)
    lean_threshold_range_deg: tuple = (5.0, 20.0)
    threshold_step_deg: float = 1.0       # added to a user's threshold after an ignored posture alert
    demo_time_scale: float = 1.0          # e.g. 60 -> 30 min becomes 30 s for a live demo


@dataclass
class CVConfig:
    n_splits: int = 5          # folds of subject-grouped cross-validation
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


def save_audit_decisions(cfg, **extra):
    """Save what notebook 01 found, so notebooks 02-05 use the same settings."""
    path = cfg.paths.audit_decisions
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {"polyu_mount": {str(k): list(v) for k, v in cfg.imu.polyu_mount.items()}}
    payload.update(extra)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path


def apply_audit_decisions(cfg):
    """Load the notebook 01 results into cfg (prints a warning if 01 was not run yet)."""
    path = cfg.paths.audit_decisions
    if not os.path.exists(path):
        print(f"WARNING: {os.path.basename(path)} not found, run notebooks/01_data_audit.ipynb first. Using defaults.")
        return {}
    with open(path, encoding="utf-8") as f:
        decisions = json.load(f)
    if "polyu_mount" in decisions:
        cfg.imu.polyu_mount = {int(k): tuple(v) for k, v in decisions["polyu_mount"].items()}
    return decisions
