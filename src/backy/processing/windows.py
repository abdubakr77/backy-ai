"""Sliding windows over a time-indexed session."""
from __future__ import annotations

import numpy as np


def window_bounds(t_s: np.ndarray, window_s: float, hop_s: float) -> list[tuple[int, int, float]]:
    """Return (start_idx, end_idx_exclusive, t_end) for windows [t_end - window_s, t_end).

    Windows are aligned on *time*, not sample count, so gaps and jitter in the
    device clock do not shift labels.  t_end is the time at which an online system
    would emit the prediction (causal).
    """
    t = np.asarray(t_s, dtype=float)
    if len(t) == 0:
        return []
    ends = np.arange(t[0] + window_s, t[-1] + 1e-9, hop_s)
    starts_idx = np.searchsorted(t, ends - window_s, side="left")
    ends_idx = np.searchsorted(t, ends, side="left")
    return [(int(s), int(e), float(te)) for s, e, te in zip(starts_idx, ends_idx, ends)]
