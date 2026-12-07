"""Sliding windows over the time column of a session."""
import numpy as np


def window_bounds(t_s, window_s, hop_s):
    """List of (start_index, end_index, t_end) for windows covering [t_end - window_s, t_end).

    Windows are placed by TIME, not by row count, so a missing row or a slightly
    different sampling rate does not shift them. t_end is when a live system would
    give its answer, so a window only uses the past.
    """
    t = np.asarray(t_s, dtype=float)
    if len(t) == 0:
        return []
    ends = np.arange(t[0] + window_s, t[-1] + 1e-9, hop_s)
    starts_idx = np.searchsorted(t, ends - window_s, side="left")
    ends_idx = np.searchsorted(t, ends, side="left")
    return [(int(s), int(e), float(te)) for s, e, te in zip(starts_idx, ends_idx, ends)]
