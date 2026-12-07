"""Write a small fake dataset with the exact PolyU file layout.

    py scripts/make_fake_data.py        -> data/raw/polyu_fake/Subject N/Trial_k.csv

Use it to run the notebooks before the real data is in place (set USE_FAKE_DATA = True).
The fake IMU sees 2/3 of the trunk angle, like the real IMU 1.
The numbers it gives say nothing about real performance.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from synthetic import write_fake_polyu

if __name__ == "__main__":
    out = os.path.join(ROOT, "data", "raw", "polyu_fake")
    paths = write_fake_polyu(out, n_subjects=6, sessions_per_subject=2, duration_s=90, fs=50, imu_gain=2 / 3)
    print(f"wrote {len(paths)} files under {out}")
