"""Movement state of a window, from simple rules.

    still    almost no rotation and no shaking -> counts toward "sitting still too long"
    micro    small movements: typing, fidgeting, breathing
    active   clear trunk movement: stretching, standing up, walking

The thresholds are starting values. Tune them on PolyU only (notebook 04): Backy
recordings are a test set. A learned model could replace these rules later.
"""
import numpy as np

from backy.config import MovementConfig

MOVEMENT_STATES = ("still", "micro", "active")


def movement_state(gyr_mag_p90, acc_mag_std, cfg=None):
    """gyr_mag_p90 in deg/s and acc_mag_std in g (window features) -> array of states."""
    cfg = cfg or MovementConfig()
    gyro = np.asarray(gyr_mag_p90, dtype=float)
    shake = np.asarray(acc_mag_std, dtype=float)
    states = np.full(gyro.shape, "micro", dtype=object)
    states[(gyro < cfg.still_gyro_p90_dps) & (shake < cfg.still_acc_std_g)] = "still"
    states[gyro >= cfg.active_gyro_p90_dps] = "active"
    return states
