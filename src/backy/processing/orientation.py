"""Trunk tilt from one IMU, measured from the user's own upright pose.

Idea: when the body is still, the accelerometer only feels gravity, so it points to
"world up". If we remember that direction while the user stands (or sits) upright,
the angle between "up now" and "up at calibration" is how much the trunk leans.

1. lowpass()          smooth the accelerometer so it follows gravity, not quick shakes
2. CalibrationFrame   the user's body axes (up, right, forward), saved at calibration
3. tilt_angles()      sagittal angle (+ forward) and lateral angle (+ right), in degrees

Only the direction of the accelerometer is used, so its unit does not matter here.
"""
import numpy as np
import pandas as pd


def sampling_rate(t_s):
    """Samples per second, from the median time step."""
    steps = np.diff(np.asarray(t_s, dtype=float))
    return float(1.0 / np.median(steps[steps > 0]))


def lowpass(acc, n_samples):
    """Moving average over the last n_samples rows (only past rows, so it also works live).

    Missing values are skipped.
    """
    table = pd.DataFrame(np.asarray(acc, dtype=float))
    return table.rolling(window=max(int(n_samples), 1), min_periods=1).mean().to_numpy()


def unit_vectors(v):
    """Scale every vector (row) to length 1."""
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


class CalibrationFrame:
    """The user's body axes, written in sensor coordinates, fixed at calibration time."""

    def __init__(self, e_up, e_right, e_fwd):
        self.e_up = np.asarray(e_up, dtype=float)
        self.e_right = np.asarray(e_right, dtype=float)
        self.e_fwd = np.asarray(e_fwd, dtype=float)

    @classmethod
    def from_reference(cls, g_ref, right_axis=0, right_sign=1.0):
        """g_ref: mean accelerometer reading while the user is upright.

        e_up    = direction of g_ref (gravity at rest points to world up)
        e_right = the sensor axis that points to the wearer's right, made perpendicular to e_up
        e_fwd   = e_up x e_right
        """
        e_up = unit_vectors(np.asarray(g_ref, dtype=float))
        axis = np.zeros(3)
        axis[right_axis] = right_sign
        right = axis - np.dot(axis, e_up) * e_up
        if np.linalg.norm(right) < 0.3:
            raise ValueError("right_axis is almost parallel to gravity: pick another sensor axis")
        e_right = unit_vectors(right)
        e_fwd = np.cross(e_up, e_right)
        return cls(e_up, e_right, e_fwd)

    def to_dict(self):
        return {"e_up": self.e_up.tolist(), "e_right": self.e_right.tolist(), "e_fwd": self.e_fwd.tolist()}


def tilt_angles(acc_lowpass, frame):
    """Sagittal (+ forward) and lateral (+ right) tilt in degrees.

    When the body leans forward by an angle a, "world up" seen from the body leans
    BACKWARD by a: up . e_fwd = -sin(a) and up . e_up = cos(a). Same for left/right.
    """
    up = unit_vectors(np.atleast_2d(acc_lowpass))
    up_part = up @ frame.e_up
    sagittal = np.degrees(np.arctan2(-(up @ frame.e_fwd), up_part))
    lateral = np.degrees(np.arctan2(-(up @ frame.e_right), up_part))
    return sagittal, lateral
