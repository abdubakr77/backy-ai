"""Trunk tilt from the 10 spine markers (the "answer key"; the device has no markers).

For every frame we fit one straight line through the 10 markers and measure how much
that line leans from vertical:

    sagittal_deg   + = leaning forward
    lateral_deg    + = leaning to the right

The line is the main direction of the marker cloud (PCA, done with SVD). This works
even for a 90 degree forward bend and does not depend on the marker order, which
matters because marker labels sometimes swap between frames in the PolyU files.

Marker spacing (distance between neighbours along the line) is kept only as a quality check.
"""
import numpy as np

from backy.config import MarkerConfig


def spine_angles(points, cfg=None):
    """points: array (frames, markers, 3). Frames with a missing marker get NaN.

    Returns a dict of arrays (one value per frame):
      sagittal_deg, lateral_deg, spacing_median_mm, spacing_ok_ratio, valid
    """
    cfg = cfg or MarkerConfig()
    n_frames = points.shape[0]
    valid = np.isfinite(points).all(axis=(1, 2))
    out = {
        "sagittal_deg": np.full(n_frames, np.nan),
        "lateral_deg": np.full(n_frames, np.nan),
        "spacing_median_mm": np.full(n_frames, np.nan),
        "spacing_ok_ratio": np.full(n_frames, np.nan),
        "valid": valid,
    }
    if not valid.any():
        return out

    p = points[valid]
    centered = p - p.mean(axis=1, keepdims=True)

    # main direction of each frame's markers = first right-singular vector of the SVD
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    direction = vt[:, 0, :]
    flip = direction[:, cfg.up_axis] < 0                 # make every line point up
    direction[flip] = -direction[flip]

    up = direction[:, cfg.up_axis]
    forward = cfg.forward_sign * direction[:, cfg.forward_axis]
    right = cfg.right_sign * direction[:, cfg.right_axis]
    out["sagittal_deg"][valid] = np.degrees(np.arctan2(forward, up))
    out["lateral_deg"][valid] = np.degrees(np.arctan2(right, up))

    # spacing check: sort the markers along the line, then measure neighbour distances
    position = (centered * direction[:, None, :]).sum(axis=2)
    order = np.argsort(position, axis=1)
    sorted_points = np.take_along_axis(p, order[:, :, None], axis=1)
    gaps = np.linalg.norm(np.diff(sorted_points, axis=1), axis=2)
    low, high = cfg.spacing_ok_mm
    out["spacing_median_mm"][valid] = np.median(gaps, axis=1)
    out["spacing_ok_ratio"][valid] = ((gaps >= low) & (gaps <= high)).mean(axis=1)
    return out
