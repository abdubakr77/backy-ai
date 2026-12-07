# Architecture and technical decisions

## Problem framing

Backy has to answer three questions every few hundred milliseconds, from one IMU at T4, about 11 cm below C7 (7-column stream at 100 Hz; see esp32_data_contract.md):

1. **How is the trunk tilted, relative to this user's normal upright pose?** → posture class + angles
2. **Is the user moving?** → movement state (still / micro / active)
3. **Is a reminder useful right now for this user?** → alert decision

Questions 1 and 2 are perception problems that can be partly learned. Question 3 is a decision problem. Its value comes from timing and personalisation, not from a bigger classifier.

## Layers

| Layer | Module | Learned? | Why |
|---|---|---|---|
| Gravity estimate + calibration | `processing/orientation.py` | no | Physics: the accelerometer at rest points to world-up. A 3 s upright calibration gives the user's own reference. |
| Window features | `features/imu.py` | no | 2 s windows, 0.5 s hop. Posture changes over seconds, and 0.5 s keeps the app responsive. |
| Posture model | `models/zoo.py` | yes (or physics) | Maps calibrated features to Upright/Forward/Backward/Left/Right with a confidence score |
| Movement state | `labels/movement.py` | rules → learned later | Thresholds on rotation rate / acceleration variability |
| Alert policy | `alerts/policy.py` | adaptive rules | Explainable, works without data, adapts per user |
| Streaming engine | `inference/engine.py` | no | The same code runs offline (notebooks) and live (server or app) |

### Why calibrated features

Raw sensor axes depend on how the device is mounted: rotate the device by 90° and every raw feature changes. Gravity's change of direction since the user's own upright calibration is a physical quantity. It is the same for a PolyU IMU and for the Backy device. Rotation rates are also projected on the body axes (pitch, roll, yaw). This is what makes transfer from the research dataset to our hardware plausible.

One mounting detail remains: which sensor axis points to the wearer's right. It is fixed by the hardware design (`ImuConfig.right_axis/right_sign`). For PolyU, `pipeline.imu_axis_search` finds it from the data.

### Why a physics baseline

With calibrated tilt, "lean forward more than 10°" is just a threshold. If that already matches the marker labels well, the ML model has to earn its place on:

- confidence calibration and robustness to noise and motion;
- cases where the upper-back IMU disagrees with the whole-spine marker axis;
- learned movement patterns once Backy data exists.

Reporting both is honest, and judges like it.

### Model choice

Small tabular models on window features: logistic regression, a shallow decision tree, random forest, extra trees and histogram gradient boosting.

- Data is small (tens of subjects), so deep sequence models would overfit and are hard to validate.
- Trees export to ONNX (phone) or to plain C (ESP32, via `emlearn`/`m2cgen`) if we later want on-device inference.
- If enough Backy data is collected, a 1D-CNN/GRU on raw windows becomes worth testing against the same CV protocol.

### Alert policy

- `move_break`: no `active` window for `still_limit_s` (default 30 min, adaptive within 15–60 min).
- `posture_correction`: the same lean class, with confidence ≥ 0.6, for `posture_limit_s` (default 60 s, adaptive within 30–300 s).
- Cooldown per alert type (default 10 min).
- Response tracking: did the user move or sit upright within 2 min?
  - ignored → limit × 1.10 and escalation +1 (vibration → notification → exercise suggestion);
  - responded → limit drifts back to base and escalation resets.
- Natural (self-started) breaks are logged to show the user their own rhythm.

Next step once usage logs exist: treat alert timing and escalation as a contextual bandit, rewarded when the user responds. The app contract does not change.

## Evaluation protocol (see notebook 03)

- `GroupKFold` on `subject_id` (leave-one-subject-out when there are few subjects).
- Classification: pooled macro-F1, balanced accuracy, recall per class, minimum class recall, std across folds.
- Regression (angles): MAE in degrees for sagittal and lateral tilt.
- Always reported next to the physics baseline, per IMU position.
- Calibration method reported separately: `first_seconds` (realistic) vs `marker_upright` (uses marker info, upper bound).

Engineering gates (not scientific standards), to decide whether to move on:

- data: ≥ 95 % files parsed, ≥ 99 % frames with all markers, sampling rate stable;
- labels: every core class present in ≥ 5 subjects;
- model: macro-F1 ≥ 0.80, min class recall ≥ 0.70, fold std ≤ 0.10, and better than the physics baseline.

## What PolyU can and cannot prove

| Can | Cannot |
|---|---|
| Our tilt maths is right (IMU vs marker angle agreement) | Sitting posture behaviour |
| Which IMU position tracks trunk lean best | Prolonged-stillness patterns (short standing trials) |
| Lean-direction classifiers generalise across people | Response to alerts, personalisation |

The gap on the right is the reason for the [Backy data collection protocol](data_collection_protocol.md).
