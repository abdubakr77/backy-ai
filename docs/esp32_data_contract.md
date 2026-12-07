# ESP32 → AI data contract (v0.3)

This is the agreement between the firmware team and the AI pipeline. Change it only together.
Code that enforces it: `src/backy/data/backy_device.py` (`DEVICE_COLUMNS`, `device_quality`).

## The device

- **One IMU**, worn at **T4**, on the spine between the shoulder blades.
- How to find it: C7 is the bony bump at the base of the neck (easy to feel when the head bends forward). Vertebrae go **down** from there: C7, T1, T2, T3, T4... Measure about **11 cm down** from C7 and centre the device there.
- Why: in the research data (PolyU), IMU 1 sits 11.5 cm below C7 (about T4). The angle line is fitted on IMU 1, so the device sits where IMU 1 sat. Keep it close to 11 cm: the upright calibration removes small differences in how the board is tilted, but not in its height on the spine, and the line was fitted at that height.

## One row = one reading = 7 columns

| # | Column | Unit | What it means |
|---|---|---|---|
| 1 | `timestamp_ms` | ms | time of the reading, from `millis()`, integer |
| 2 | `Acceleration_X` | g | tilt / acceleration along X |
| 3 | `Acceleration_Y` | g | along Y |
| 4 | `Acceleration_Z` | g | along Z |
| 5 | `AngularVelocity_X` | deg/s | rotation speed around X |
| 6 | `AngularVelocity_Y` | deg/s | around Y |
| 7 | `AngularVelocity_Z` | deg/s | around Z |

Exact header:

```
timestamp_ms,Acceleration_X,Acceleration_Y,Acceleration_Z,AngularVelocity_X,AngularVelocity_Y,AngularVelocity_Z
```

Example rows (device still, 100 Hz):

```
120340,0.09,0.99,-0.20,-2.8,2.7,-2.7
120350,0.09,0.99,-0.20,-2.8,3.8,-2.9
120360,0.08,0.99,-0.21,-2.6,3.1,-2.5
```

Rules:

- **Time:** milliseconds, integer, increasing. Not seconds, and not a time of day.
- **Acceleration in g.** At rest the 3 values together give about 1.0. If you see about 9.8, the unit is m/s²: divide by 9.81.
- **Rotation speed in deg/s.** At rest the values are a few deg/s; in a fast movement, tens to hundreds. If the biggest values you ever see are around 1–3, the unit is rad/s: multiply by 57.3.
- **These match the training data**, which was checked on all 90 PolyU files: acceleration in g (|a| = 1.00), rotation speed in deg/s, 100 Hz.
- **The device sends no window columns** such as `time_start_s` or `n_frames`. The Python code makes the windows.

## Sampling rate: 100 Hz, fixed

- **100 readings per second = one row every 10 ms.** This is the rate of the training data.
- Use a hardware timer, not `delay()`. Every gap in `timestamp_ms` should be 10, or 9–11 at most.
- The AI code works on time, not on row counts (it outputs a result every 0.5 s from the last 2 s), so a slightly different rate still works. 100 Hz keeps test data identical to training data.
- Check every recording with `device_quality()`. The rate should be about 100 Hz, the jitter about 1 ms or less, with no gaps or missing values, and |acc| ≈ 1 g.

## Mounting

- The board sits flat on the back at T4 (about 11 cm below C7), centred on the spine. Take a photo.
- Write down which board axis points to the wearer's **right** and which points **up**, as marked on the sensor chip or board. The AI side sets `ImuConfig.device_right_axis/device_right_sign` from that.
- The board must not move against the body. Use a tight strap or vest. A loose device measures the fabric, not the back.
- Use a plain tight strap or vest, not a posture-corrector brace. A brace holds the back upright, so the device would not see the leaning it is meant to detect.

## Calibration (app side)

At the start of every session the user sits upright for **3 s**. Those 300 rows are sent to `/calibrate`. All tilt is then measured relative to that pose.

## Transport (live demo)

Batches of about 0.5 s (50 rows). Each sample has the same 7 keys as the CSV:

```json
{"device_id": "backy-01", "seq": 1234,
 "samples": [{"timestamp_ms": 120340, "Acceleration_X": 0.09, "Acceleration_Y": 0.99, "Acceleration_Z": -0.20,
              "AngularVelocity_X": -2.8, "AngularVelocity_Y": 2.7, "AngularVelocity_Z": -2.7}]}
```

- `seq` increases by 1 per batch, so the receiver can detect lost packets.
- 100 Hz × 7 values is small: Wi-Fi (HTTP) or BLE both work.

## Logging for test sessions

Write the same 7 columns as CSV (SD card or phone), one file per session: `data/raw/backy/<participant>/<session>.csv`. An optional `label` column holds the scripted step (see [data_collection_protocol.md](data_collection_protocol.md)).
