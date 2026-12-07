"""Movement state from window motion features (rule-based first version).

``still``  almost no rotation and no acceleration change  -> counts toward "prolonged stillness"
``micro``  small fidgeting / typing / breathing-level motion
``active`` clear trunk movement (stretching, standing up, walking)

The thresholds are placeholders to be tuned on Backy recordings (notebook 04).  A learned
model can replace this once labelled Backy data exists; the interface stays the same.
"""
from __future__ import annotations

import numpy as np

from backy.config import MovementConfig

MOVEMENT_STATES = ("still", "micro", "active")


def movement_state(gyro_p90_dps: np.ndarray, acc_mag_std_g: np.ndarray,
                   cfg: MovementConfig | None = None) -> np.ndarray:
    cfg = cfg or MovementConfig()
    g = np.asarray(gyro_p90_dps, dtype=float)
    a = np.asarray(acc_mag_std_g, dtype=float)
    out = np.full(g.shape, "micro", dtype=object)
    out[(g < cfg.still_gyro_p90_dps) & (a < cfg.still_acc_std_g)] = "still"
    out[g >= cfg.active_gyro_p90_dps] = "active"
    return out
