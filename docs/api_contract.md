# AI → App contract (v0.1)

The streaming engine emits one result per window, every 0.5 s by default. The app should treat unknown fields as optional.

## Window result

```json
{
  "t": 812.5,
  "posture": {
    "label": "Forward",
    "confidence": 0.87,
    "sagittal_deg": 18.4,
    "lateral_deg": -2.1
  },
  "movement": "still",
  "static_duration_s": 1260.0,
  "posture_duration_s": 74.5,
  "alert": {
    "type": "posture_correction",
    "level": 2,
    "message": "You have been leaning forward for 74 s. Sit back upright.",
    "limit_s": 66.0
  },
  "model": "ExtraTreesClassifier"
}
```

| Field | Meaning |
|---|---|
| `posture.label` | `Upright`, `Forward`, `Backward`, `Left`, `Right` |
| `posture.confidence` | 0–1. Show "uncertain" below ~0.6 |
| `sagittal_deg` / `lateral_deg` | tilt vs the user's calibration (+forward, +right) |
| `movement` | `still`, `micro`, `active` |
| `static_duration_s` | time since the last `active` window |
| `posture_duration_s` | time in the current lean (0 when upright) |
| `alert` | `null` or an object. `type` is `move_break` or `posture_correction`. `level` 1 = vibrate, 2 = notification, 3 = notification + exercise |

## Demo server endpoints (`backy.serving.api`)

Each item in `samples` is one device row with the 7 keys of [esp32_data_contract.md](esp32_data_contract.md). Send about 3 s (300 rows) to `/calibrate` while the user sits upright.

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/health` | | `{ok, model}` |
| POST | `/sessions/{user_id}/calibrate` | `{"samples": [...]}` ≈ 3 s upright | `{imu_used, calibrated, ok, steadiness_std_g, frame}` |
| POST | `/sessions/{user_id}/samples` | `{"samples": [...]}` | list of window results |
| GET | `/users/{user_id}/profile` | | personalisation state (limits stretch, escalation, response counts, natural breaks) |

Integration options, in order of effort:

1. **Hackathon demo:** phone or ESP32 → HTTP → laptop running the FastAPI server.
2. **On-phone:** export the posture model to ONNX (notebook 05) and port the feature and policy code (about 200 lines) to Dart/Kotlin. The tests in `tests/` are the reference outputs.
3. **On-device:** a shallow decision tree exported to C, with only alerts sent over BLE.
