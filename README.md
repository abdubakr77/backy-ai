# Backy AI

**Movement-pattern recognition, prolonged-stillness detection and personalised posture reminders from one wearable IMU on the upper back (T4, about 11 cm below C7; ESP32).**

The AI part of *Backy*, a team project for the **Shoubra AI Innovators Challenge 2026**.

> Backy is a habit-awareness tool. It does **not** diagnose spinal conditions, and one IMU cannot measure the shape of the whole spine. It estimates trunk tilt and movement, then decides when a reminder is useful.

---

## What the AI does

```
ESP32: 1 IMU at T4 (~11 cm below C7), 7 columns (timestamp_ms + acc XYZ + gyro XYZ), fixed 100 Hz
   │  BLE / Wi-Fi, batches of ~0.5 s
   ▼
[1] Signal processing   gravity low-pass → tilt relative to the user's own upright calibration
[2] Window features     2 s windows every 0.5 s: tilt stats, body-axis rotation rates, shocks
[3] Pattern models      posture: Upright / Forward / Backward / Left / Right   (+ confidence)
                        movement: still / micro / active
[4] Alert policy        prolonged stillness, sustained lean, cooldown, escalation,
                        per-user adaptation from how they respond to alerts
   ▼
App ← JSON result { posture, confidence, movement, static_duration_s, alert }
```

Design choices (details in [docs/architecture.md](docs/architecture.md)):

- **Calibrated features, not raw axes.** Tilt is measured against the user's own upright pose, recorded with a 3-second "Calibrate" step. This makes the features independent of how the device is mounted, so a model trained on research data can transfer to the Backy hardware.
- **Physics baseline first.** A threshold on calibrated tilt needs no training. Every ML model is reported next to it and must beat it to be used.
- **Subject-grouped validation only.** No person appears in both train and test.
- **Rules + personalisation for alerts.** The alert logic is explainable and works from day one. It adapts each user's limits and escalation from their responses. It can later be replaced by a learned policy without changing the app contract.

## Data

| Source | Role | In repo? |
|---|---|---|
| [PolyU Spinal-Curvature-Dataset](https://researchdata.lib.polyu.edu.hk/dataset.xhtml?persistentId=doi:10.60933/PRDR/7AGONW): 3 IMUs + 10 spine markers, standing trunk bending ([Mak et al., *Sensors* 2023](https://www.mdpi.com/1424-8220/23/13/6122)) | Training. IMU 1 (11.5 cm below C7) matches the device position (T4, about 11 cm below C7), so the product model uses IMU 1. The markers give the reference angles. | No: non-commercial licence, download it yourself |
| **Backy test recordings**, made with the device itself (sitting, standing, moving) | **Test only**, never used for training or tuning: checks that the PolyU model transfers to our hardware | No: personal data |

Setup: [data/README.md](data/README.md). Dataset notes and limits: [docs/dataset_polyu.md](docs/dataset_polyu.md). Test protocol: [docs/data_collection_protocol.md](docs/data_collection_protocol.md). Device format: [docs/esp32_data_contract.md](docs/esp32_data_contract.md).

## Repository layout

```
backy-ai/
├── src/backy/                 # the importable package (all logic lives here)
│   ├── config.py              # every tunable number in one place
│   ├── data/                  # PolyU loader, Backy device loader
│   ├── processing/            # marker geometry, IMU orientation/calibration, windows
│   ├── features/              # window features (calibrated + optional raw)
│   ├── labels/                # posture pseudo-labels, movement states
│   ├── models/                # model zoo, grouped CV, model bundle
│   ├── alerts/                # alert policy + per-user profile
│   ├── inference/             # streaming engine (same code offline and live)
│   ├── serving/               # FastAPI demo server
│   └── pipeline.py            # PolyU → window table, step by step
├── notebooks/                 # numbered, run in order (thin: they call src/backy)
├── tests/                     # synthetic-data tests (pytest)
├── scripts/                   # helpers (fake data generator)
├── docs/                      # architecture, data, contracts, protocol
├── firmware/                  # ESP32 side contract / sketch notes
├── data/{raw,interim,processed}/   # git-ignored
├── models/                    # git-ignored trained bundles
└── reports/{figures,metrics}/ # git-ignored outputs
```

## Notebooks

| # | Notebook | Output |
|---|---|---|
| 01 | `01_data_audit` | file/schema/units/sampling checks, marker QC, IMU mount axis check → `reports/metrics/session_quality.csv` |
| 02 | `02_labels_and_windows` | marker tilt, subject reference, pseudo-labels, window table → `data/processed/windows.csv.gz` |
| 03 | `03_posture_models` | physics baseline vs ML, per IMU, subject-grouped CV, angle regression → `models/posture_model_polyu.joblib` |
| 04 | `04_movement_and_alerts` | movement-state thresholds, stillness bouts, alert policy simulation and personalisation |
| 05 | `05_streaming_and_integration` | replay a session through the streaming engine, JSON output for the app, ONNX export, API usage |

## Quick start

```bash
git clone <repo-url> backy-ai && cd backy-ai
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
# put the PolyU data under data/raw/polyu/  (see data/README.md)
pytest -q                                              # synthetic tests, no data needed
jupyter lab notebooks/
```

No data yet? `python scripts/make_fake_data.py` writes a small synthetic dataset with the PolyU layout, so you can run all notebooks end to end.

Live demo server:

```bash
pip install -e ".[serve]"
BACKY_DEMO_TIME_SCALE=60 uvicorn backy.serving.api:app --host 0.0.0.0 --port 8000
```

`BACKY_DEMO_TIME_SCALE=60` makes a 30-minute stillness limit fire after 30 seconds, for presentations. The JSON contract is in [docs/api_contract.md](docs/api_contract.md).

## Status

- [x] Package, pipeline, tests on synthetic data
- [ ] 01: audit the real PolyU files and confirm axes, units and sampling rate
- [ ] 02–03: first real benchmark (physics vs ML, per IMU)
- [ ] Backy firmware streaming with the agreed contract
- [ ] Backy test recordings (7-column contract) and the held-out test report
- [ ] App integration demo

## Licence and attribution

Code: [Apache License 2.0](LICENSE). The licence covers the code only. The PolyU dataset is under its own non-commercial terms and is not redistributed here. Cite Mak et al. (2023) and the dataset DOI `10.60933/PRDR/7AGONW` when presenting results.
