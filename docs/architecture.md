# Architecture and technical decisions

## The questions

Every 0.5 s, from one IMU at T4 (about 11 cm below C7, 7 columns at 100 Hz, see esp32_data_contract.md), Backy answers three questions:

1. **How much is the trunk leaning, and which way, compared to this user's upright pose?** → two angles + a combined label such as `Forward + Left`
2. **Is the user moving?** → `still` / `micro` / `active`
3. **Is a reminder useful right now, for this user?** → alert or no alert

Questions 1 and 2 are measurement. Question 3 is a decision, and its value comes from timing and personalisation.

## Main method: maths + a straight line + a threshold

| Step | Module | Learned? | What it does |
|---|---|---|---|
| Gravity + calibration | `processing/orientation.py` | no | At rest the accelerometer points to "world up". A 3 s upright calibration saves the user's own up/right/forward axes. |
| Tilt angles | `processing/orientation.py` | no | Sagittal (+ forward) and lateral (+ right) angle from the calibration, from the 6 IMU columns. |
| Windows + features | `features/imu.py` | no | 2 s windows every 0.5 s: mean angles, rotation speed, shaking. |
| Angle mapping | `models/angle_mapping.py` | **4 numbers** | `true ≈ a · imu + b` per axis, fitted on PolyU with the markers as the answer key. |
| Threshold rule | `labels/posture.py` | no | Per axis: beyond ± threshold = leaning. Then the two axes are combined. |
| Movement | `labels/movement.py` | no (rules) | Thresholds on rotation speed and shaking. |
| Alerts | `alerts/policy.py` | adapts per user | Time limits, alert level and lean threshold change with the user's responses. |
| Streaming engine | `inference/engine.py` | no | The same code runs offline (notebooks) and live (server or app). |

### Why the angle mapping

On PolyU, IMU 1 (our device position) sees only about **2/3 of the whole-spine angle** (for example 33° when the markers say 50°). It measures the upper back, while the markers measure the whole spine. The difference is systematic, not noise. So we do not delete those rows and we do not change the sensor values: we learn one straight line per axis that turns the IMU angle into "true" degrees.

### Why angles and not fixed classes

The engine outputs angles in degrees. The label comes from a threshold applied afterwards, so every user can have their own threshold without any retraining. A classifier trained on fixed labels cannot do that.

### Why calibrated angles, not raw axes

Raw sensor axes depend on how the device is mounted: turn the device by 90° and every raw value changes. The change of gravity's direction since the user's own upright calibration is a physical quantity. It is the same for a PolyU IMU and for the Backy device, so what we fit on PolyU can transfer to our hardware.

One mounting fact remains: which sensor axis points to the wearer's right. It is fixed by the hardware (`ImuConfig.device_right_axis/device_right_sign`). For PolyU, `pipeline.imu_axis_search` finds it from the data.

## Calibration on PolyU

The device calibrates once, when the user presses "Calibrate" standing or sitting upright. On PolyU the same thing is `subject_first_trial`: the first 2 s of each subject's **first** trial (file names are recording times), used for all that subject's trials. Notebook 01 checks with the markers that each first trial starts upright.

Only 34 % of all trials start upright (notebook 01, real data), so "calibrate at the start of every trial" does not work. Our guess is that the short trials (set 2) start already bent; notebook 01 checks this.

`marker_upright` (calibrate on frames the markers call upright) uses the answer key, so it is only reported as an upper bound.

## ML: only a comparison

Notebook 03 compares the main method with two extra-trees regressors (one per angle) and an extra-trees classifier (5 classes, the old approach). All use the same subject folds. ML goes into the product only if it is **clearly** better in the measured numbers, and the team decides. The maths is simpler, easy to explain to judges, and runs anywhere.

## Alert policy

- `move_break`: no `active` window for `still_limit_s` (default 30 min, adapts within 15 to 60 min).
- `posture_correction`: leaning (any label except `Upright`, confidence ≥ 0.6) for `posture_limit_s` (default 60 s, adapts within 30 to 300 s).
- Cooldown per alert type (default 10 min).
- Response tracking: did the user move, or sit upright, within 2 min?
  - ignored → time limit × 1.10, alert level +1 (vibration → notification → exercise suggestion), lean threshold +1°;
  - responded → time limit back toward the base, level back to 1, lean threshold −0.5°.
- Lean threshold: default 10°, chosen by the user in the app, always within 5° to 20°.
- Still periods the user ends by themselves are saved to show the user their own rhythm.

Next step once usage logs exist: learn the alert timing per user (a contextual bandit, rewarded when the user responds). The app contract does not change.

## Evaluation (notebook 03)

- `GroupKFold` on `subject_id`: a subject is never in the fitting part and the test part at the same time.
- Angles: MAE in degrees, sagittal and lateral.
- Labels after the threshold: accuracy and macro-F1 for sagittal (3 classes), lateral (3), core (5) and combined (9).
- Per-subject table, and per IMU position and calibration.
- The truth of a window = median marker angle in it, minus the subject's upright marker angle.

## What PolyU can and cannot show

| Can | Cannot |
|---|---|
| Our tilt maths is right (IMU vs marker angle) | Sitting posture |
| How much of the angle IMU 1 sees, and the line that fixes it | Long stillness (the trials are short) |
| That this works on people never seen before | How users respond to alerts |

The right column is why the [Backy test protocol](data_collection_protocol.md) exists. Backy recordings are a test set only.
