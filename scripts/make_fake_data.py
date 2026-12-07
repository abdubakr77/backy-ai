"""Write a small synthetic dataset with the exact PolyU raw layout.

    python scripts/make_fake_data.py            -> data/raw/polyu_fake/Subject N/Trial_k.csv

Use it to run the notebooks end to end before the real data is in place.
The numbers it produces say nothing about real performance.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from synthetic import write_fake_polyu  # noqa: E402

if __name__ == "__main__":
    out = ROOT / "data" / "raw" / "polyu_fake"
    paths = write_fake_polyu(out, n_subjects=6, sessions_per_subject=2, duration_s=90, fs=50)
    print(f"wrote {len(paths)} files under {out}")
