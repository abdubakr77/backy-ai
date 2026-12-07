# Backy AI

**Trunk lean, movement state and personalised posture reminders from one wearable IMU on the upper back (T4, about 11 cm below C7; ESP32).**

The AI part of *Backy*, a team project for the **Shoubra AI Innovators Challenge 2026**.

> Backy is a habit-awareness tool. It does **not** diagnose spinal conditions, and one IMU cannot measure the shape of the whole spine. It estimates how much the trunk leans and whether the user moves, then decides when a reminder is useful.

---

## What the AI does

```
ESP32: 1 IMU at T4, 7 columns (timestamp_ms + acceleration XYZ in g + rotation speed XYZ in deg/s), 100 Hz
   │  BLE / Wi-Fi, batches of 0.5 s
   ▼
[1] Tilt angles      gravity direction vs the user's own upright calibration
                     -> sagittal angle (+ forward) and lateral angle (+ right)
[2] Angle line       true_deg ≈ a · imu_deg + b per axis (4 numbers fitted on PolyU)
[3] Threshold rule   per axis: beyond ± threshold = leaning -> "Forward + Left", "Upright", ...
                     the threshold is personal (default 10°, set in the app, adapts to the user)
[4] Movement         still / micro / active, from rotation speed and shaking
[5] Alerts           too long still, too long leaning, cooldown, stronger alerts when ignored
   ▼
App ← JSON every 0.5 s { posture: {label, sagittal_deg, lateral_deg, threshold_deg, confidence}, movement, alert }
```

Main choices (details in [docs/architecture.md](docs/architecture.md)):

- **Maths first, not a black box.** Steps 1 to 3 are physics plus a straight line plus a threshold. Easy to explain, and it runs anywhere (laptop, phone, even the ESP32).
- **The IMU sees only part of the angle.** On PolyU, IMU 1 sees about 2/3 of the whole-spine angle. We learn that with one line per axis instead of deleting data.
- **Angles, not fixed classes.** The label comes from a threshold applied to angles, so every user can have their own threshold without retraining.
- **Honest numbers only.** Every score comes from subject-grouped cross-validation: the people in the test part were never used for fitting.
- **ML only as a comparison.** Notebook 03 compares the maths with ML models on the same folds. ML goes into the product only if it is clearly better, and the team decides.

## Data

| Source | Role | In repo? |
|---|---|---|
| [PolyU Spinal-Curvature-Dataset](https://researchdata.lib.polyu.edu.hk/dataset.xhtml?persistentId=doi:10.60933/PRDR/7AGONW): 3 IMUs + 10 spine markers, standing trunk bending, 14 subjects ([Mak et al., *Sensors* 2023](https://www.mdpi.com/1424-8220/23/13/6122)) | **Fitting and measuring.** IMU 1 (11.5 cm below C7) is at the device position, so the product uses IMU 1. The markers are the answer key only, never an input. | No: non-commercial licence, download it yourself |
| **Backy test recordings**, made with the device itself (sitting, standing, moving) | **Test only**: nothing is fitted or tuned on them. They check that the PolyU method works on our hardware | No: personal data |

Setup: [data/README.md](data/README.md). Dataset notes and limits: [docs/dataset_polyu.md](docs/dataset_polyu.md). Test protocol: [docs/data_collection_protocol.md](docs/data_collection_protocol.md). Device format: [docs/esp32_data_contract.md](docs/esp32_data_contract.md).

## Repository layout

```
backy-ai/
├── src/backy/                 # the package (all the logic lives here)
│   ├── config.py              # every setting in one place
│   ├── data/                  # PolyU loader, Backy device loader
│   ├── processing/            # marker angles, IMU tilt and calibration, windows
│   ├── features/              # window features
│   ├── labels/                # threshold rule (posture labels), movement rules
│   ├── models/                # angle line (main), ML comparison models, grouped CV
│   ├── alerts/                # alert policy + per-user profile and threshold
│   ├── inference/             # streaming engine (same code offline and live)
│   ├── serving/               # FastAPI demo server
│   └── pipeline.py            # PolyU -> window table, step by step
├── notebooks/                 # numbered, run in order (short: they call src/backy)
├── tests/                     # tests on fake data (pytest)
├── scripts/                   # fake data generator
├── docs/                      # architecture, data, contracts, protocol
├── firmware/                  # ESP32 side notes
├── data/{raw,interim,processed}/   # ignored by git
├── models/                    # ignored by git: angle_mapping_polyu.json
└── reports/{figures,metrics}/ # ignored by git
```

## Notebooks

| # | Notebook | Output |
|---|---|---|
| 01 | `01_data_audit` | file, units and sampling checks, marker quality, first-trial calibration check, IMU mounting → `data/interim/audit_decisions_polyu.json`, `reports/metrics/session_quality_polyu.csv` |
| 02 | `02_labels_and_windows` | true angles, labels, window table for 3 IMUs × 2 calibrations → `data/processed/windows_polyu.csv.gz` |
| 03 | `03_posture_models` | main method (tilt + line + threshold) vs ML, per subject, per IMU → `reports/metrics/posture_*_polyu.csv`, `models/angle_mapping_polyu.json` |
| 04 | `04_movement_and_alerts` | movement thresholds, alert simulation with the personal threshold |
| 05 | `05_streaming_and_integration` | replay through the streaming engine, JSON for the app, API demo, device test section |

## Quick start (Windows)

```bash
git clone <repo-url> backy-ai && cd backy-ai
py -m pip install -e ".[dev]"
# put the PolyU data under data/raw/polyu/  (see data/README.md)
py -m pytest -q                                        # tests on fake data, no real data needed
jupyter lab notebooks/
```

No data yet? `py scripts/make_fake_data.py` writes a small fake dataset with the PolyU layout. Set `USE_FAKE_DATA = True` in the notebooks to run them end to end.

Live demo server:

```bash
py -m pip install -e ".[serve]"
set BACKY_DEMO_TIME_SCALE=60
uvicorn backy.serving.api:app --host 0.0.0.0 --port 8000
```

`BACKY_DEMO_TIME_SCALE=60` makes a 30-minute stillness limit fire after 30 seconds, for presentations. The JSON contract is in [docs/api_contract.md](docs/api_contract.md).

## Status

- [x] Package, pipeline, tests on fake data
- [x] 01: audit of the real PolyU files (axes, units, 100 Hz, marker quality)
- [ ] 01 to 03 again with the first-trial calibration: real numbers for the main method vs ML
- [ ] Backy firmware streaming with the agreed contract
- [ ] Backy test recordings (7-column contract) and the test report
- [ ] App integration demo

## Licence and attribution

Code: [Apache License 2.0](LICENSE). The licence covers the code only. The PolyU dataset has its own non-commercial terms and is not shared here. Cite Mak et al. (2023) and the dataset DOI `10.60933/PRDR/7AGONW` when presenting results.
