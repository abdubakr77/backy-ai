# Backy test-data protocol

**Everything is fitted on PolyU only. Recordings from the Backy device are a held-out TEST set.** They show whether the PolyU method works on our hardware, at our mounting position, in our use case. Nothing recorded here is used to fit or tune anything: not the angle line, not the threshold, not the movement rules.

> If device data is used to choose thresholds or models, it stops being a test. Change settings only on PolyU (notebooks 01 to 04). Then run the test once and report the result as it is.

## Participants and consent

- **5–10 participants** is enough for a test. Do not include anyone from the development team, if possible.
- Consent: motion data only, no video stored unless agreed, and the right to withdraw.
- Use participant IDs (`P01`, ...), with no names in the files.

## Hardware settings

- One device at **T4**: find C7 (the bony bump at the base of the neck), go about **11 cm down** the spine, centre the device there, held tight against the back. Take a photo of the placement for each participant.
- Fixed 100 Hz, with the 7-column format from [esp32_data_contract.md](esp32_data_contract.md).
- Before the session, run `device_quality()` on a 1-minute recording. Check the rate, jitter, missing values, and that |acc| ≈ 1 g at rest.

## Session A: scripted (≈ 15 min, labelled by the protocol)

The app shows each instruction and logs its start and end timestamps. Those timestamps are the labels.

| Step | Duration | Expected label |
|---|---|---|
| Calibrate: sit upright, look ahead (the app sends 3 s of it) | 5 s | `calibration` |
| Sit upright, typing | 1 min | `Upright` |
| Lean forward toward the desk | 45 s | `Forward` |
| Recline against the chair back | 45 s | `Backward` |
| Lean to the left | 45 s | `Left` |
| Lean to the right | 45 s | `Right` |
| Stand: bend forward / back / left / right, as in PolyU | 2 min | as above |
| Sit completely still | 2 min | movement `still` |
| Fidget, reach for objects | 1 min | movement `micro` |
| Stand up, walk, sit down | 1 min | movement `active` |
| Repeat the sitting posture block in a random order | 4 min | as above |

The standing block is the same task PolyU was recorded on. If the method works standing but not sitting, the problem is the change of task (standing vs sitting), not the hardware.

## Session B: free use (20–40 min, optional)

The participant studies or works normally. The app logs every alert, a "how are you sitting?" prompt every 5 min, and a button for "I stood up". This checks alert timing in realistic conditions.

## Labelling rules

- Drop the first and last 3 s of each scripted step (transitions).
- Keep the raw rows. Never edit sensor values by hand.
- Files: `data/raw/backy/<participant>/<session>.csv`, plus `<session>_events.csv` with the step timestamps.

## What we report (notebook 05, test section)

- Accuracy, macro-F1 and confusion matrix of the labels:
  - for the main method (IMU angle + PolyU line + threshold), and for an ML model only if the team chose one in notebook 03;
  - separately for standing and sitting.
- Angle check: the estimated angles against the expected direction of each step (no markers here, so no MAE in degrees).
- Alert replay on Session B: alerts per hour, and how many fall in real still or leaning periods.
- Device quality table for each session.
