# AI → App contract (v0.3)

The streaming engine sends one result per window: every 0.5 s, about the last 2 s of data. The app should treat unknown fields as optional.

## Window result

```json
{
  "t": 812.5,
  "posture": {
    "label": "Forward + Left",
    "sagittal": "Forward",
    "lateral": "Left",
    "sagittal_deg": 18.4,
    "lateral_deg": -12.1,
    "threshold_deg": 10.0,
    "confidence": 0.87
  },
  "movement": "still",
  "static_duration_s": 1260.0,
  "posture_duration_s": 74.5,
  "alert": {
    "type": "posture_correction",
    "level": 2,
    "message": "You have been leaning forward + left for 74 s. Sit back upright.",
    "limit_s": 66.0
  },
  "method": "imu_tilt_mapping"
}
```

| Field | Meaning |
|---|---|
| `posture.label` | combined label: `Upright`, `Forward`, `Backward`, `Left`, `Right`, or two together such as `Forward + Left` |
| `posture.sagittal` / `posture.lateral` | each axis alone: `Forward` / `Backward` / `Neutral` and `Left` / `Right` / `Neutral` |
| `sagittal_deg` / `lateral_deg` | estimated trunk angle in degrees, from the user's calibration (+ forward, + right). It is the IMU angle after the straight-line mapping fitted on PolyU (notebook 03) |
| `threshold_deg` | this user's lean threshold right now: an axis counts as leaning from this angle on |
| `confidence` | 0.5 to 1. It is 0.5 when an angle is right on the threshold and gets close to 1 when both angles are far from it. Show "uncertain" below about 0.6 |
| `movement` | `still`, `micro`, `active` |
| `static_duration_s` | time since the last `active` window |
| `posture_duration_s` | time leaning without coming back to `Upright` (0 when upright) |
| `alert` | `null` or an object. `type` is `move_break` or `posture_correction`. `level`: 1 = vibration, 2 = + notification, 3 = + suggested exercise |
| `method` | `imu_tilt_mapping` (with the PolyU line) or `imu_tilt` (no mapping file found) |

## Personal threshold

Every user has a lean threshold (default 10°, allowed 5° to 20°):

- the user can choose it in the app (`PUT /users/{user_id}/threshold`);
- the alert policy adds a little to it when the user keeps ignoring posture alerts (+1° per ignored alert), and takes it back slowly when they respond (-0.5° per responded alert).

Because the engine outputs angles and not fixed classes, changing the threshold needs no retraining.

## Demo server endpoints (`backy.serving.api`)

Each item in `samples` is one device row with the 7 keys of [esp32_data_contract.md](esp32_data_contract.md). Send about 3 s (300 rows) to `/calibrate` while the user sits upright.

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/health` | | `{ok, method, mapping, expects_columns}` |
| POST | `/sessions/{user_id}/calibrate` | `{"samples": [...]}` about 3 s upright | `{calibrated, ok, steadiness_std_g, frame}` |
| POST | `/sessions/{user_id}/samples` | `{"samples": [...]}` | list of window results |
| GET | `/users/{user_id}/profile` | | personalisation state: threshold, time limit stretch, alert levels, response counts, natural breaks |
| PUT | `/users/{user_id}/threshold` | `{"lean_threshold_deg": 12}` | the updated profile |

Integration options, from least to most effort:

1. **Hackathon demo:** phone or ESP32 → HTTP → laptop running the FastAPI server.
2. **On the phone:** the method is maths plus 4 numbers (the two lines in `models/angle_mapping_polyu.json`), so the feature, label and alert code (a few hundred lines) can be ported to Dart/Kotlin. The tests in `tests/` give reference outputs.
3. **On the device:** the same maths fits on the ESP32; only alerts are sent over BLE.
