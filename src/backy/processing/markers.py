"""Marker geometry -> trunk tilt angles (the reference signal for pseudo-labels).

Changes vs. the first exploration notebook:

* The spine axis is the principal direction (SVD/PCA) of the 10 markers instead of a
  regression of X/Z on Y.  Regression on Y breaks down for large forward bends, where
  the markers stop being spread along Y; PCA does not care about the orientation.
* The line fit does not depend on marker order, so ordering is only used for QC
  (spacing between neighbours) and is done by projecting on the fitted axis, which is
  vectorised and does not chain errors like a nearest-neighbour walk.
* A curvature index (max distance of a marker from the fitted line, in mm) is kept as
  an extra signal, since curvature is what the dataset was collected for.
"""
from __future__ import annotations

import numpy as np

from backy.config import MarkerConfig


def spine_geometry(points: np.ndarray, cfg: MarkerConfig | None = None) -> dict[str, np.ndarray]:
    """Per-frame tilt and QC from marker coordinates.

    points: (n_frames, n_markers, 3).  Frames with any NaN marker get NaN outputs.

    Returns arrays of length n_frames:
      sagittal_deg  + = trunk axis tilted forward (top of the spine ahead of the bottom)
      lateral_deg   + = trunk axis tilted to the right
      curvature_mm  max perpendicular distance of a marker from the fitted axis
      spacing_median_mm, spacing_ok_ratio  neighbour spacing QC
      valid         bool, all markers present
    """
    cfg = cfg or MarkerConfig()
    n, m, _ = points.shape
    valid = np.isfinite(points).all(axis=(1, 2))
    out = {k: np.full(n, np.nan) for k in
           ("sagittal_deg", "lateral_deg", "curvature_mm", "spacing_median_mm", "spacing_ok_ratio")}
    out["valid"] = valid
    if not valid.any():
        return out

    p = points[valid]
    centered = p - p.mean(axis=1, keepdims=True)
    # First right-singular vector of each (m x 3) frame = spine direction.
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    d = vt[:, 0, :]
    d = d * np.where(d[:, cfg.up_axis] < 0, -1.0, 1.0)[:, None]   # point "up"

    up = d[:, cfg.up_axis]
    fwd = cfg.forward_sign * d[:, cfg.forward_axis]
    right = cfg.right_sign * d[:, cfg.right_axis]
    out["sagittal_deg"][valid] = np.degrees(np.arctan2(fwd, up))
    out["lateral_deg"][valid] = np.degrees(np.arctan2(right, up))

    proj = np.einsum("fmk,fk->fm", centered, d)                      # position along the axis
    perp = centered - proj[..., None] * d[:, None, :]
    out["curvature_mm"][valid] = np.linalg.norm(perp, axis=2).max(axis=1)

    order = np.argsort(proj, axis=1)
    ordered = np.take_along_axis(p, order[..., None], axis=1)
    gaps = np.linalg.norm(np.diff(ordered, axis=1), axis=2)
    lo, hi = cfg.spacing_ok_mm
    out["spacing_median_mm"][valid] = np.median(gaps, axis=1)
    out["spacing_ok_ratio"][valid] = ((gaps >= lo) & (gaps <= hi)).mean(axis=1)
    return out
