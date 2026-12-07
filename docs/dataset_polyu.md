# PolyU Spinal-Curvature-Dataset: notes

- **Source:** PolyU Research Data Repository, DOI [10.60933/PRDR/7AGONW](https://researchdata.lib.polyu.edu.hk/dataset.xhtml?persistentId=doi:10.60933/PRDR/7AGONW)
- **Paper:** Mak et al., *Sensors* 2023, 23(13), 6122, <https://www.mdpi.com/1424-8220/23/13/6122>
- **Licence:** non-commercial research use (check the repository page for the exact terms). The data is **not** committed to this repo.

## Content (checked on the real files, 2026-12-06)

- **90 CSV files, 14 subjects** (Subject 1–13 and 15; the paper recruited 15), 6–7 trials each, 10–102 s per trial.
- 49 columns: `Elapsed Millisecond`, 3 IMUs × 6, and 10 markers × 3.
- **100 Hz** in every file (10 ms steps).
- **Accelerometer in g**: median |a| is 1.00 for all 3 IMUs.
- **Gyroscope in deg/s**: the p99 of |w| is 40–57. The paper gives the MPU-9250 scale as 16.4 LSB/(°/s).
- **Markers:** frames are complete in 100 % of files, and neighbour spacing is 51.7 mm (paper: 5 cm).
- **IMU positions** (paper): 11.5, 32 and 44 cm below C7.
  - IMU 1 is the top one. 11.5 cm below C7 is about T4, which is where the Backy device is worn.
  - IMU 3 is mounted rotated: its X axis points up at rest. The mounting search handles this.
- **Hardware:** two MPU-9250s and one LSM6DS3 (on an Arduino Nano 33 IoT); Vicon motion capture.
- **Marker axes:** X right, Y up, and **Z backward**. The paper's figure says forward, but the data shows two things:
  - with Z taken as forward, the 90° forward flexions come out as −90°;
  - only Z backward makes all 3 IMUs agree with the markers on both axes.

  `MarkerConfig.forward_sign = -1` handles this.
- **Protocol** (standing only):
  - Set 1 (4 times): flexion to 90°, extension, lateral left and right, the 4 combinations, and rotation both ways. Participants return to upright between steps.
  - Set 2 (2 times): sweeps left and right while bent forward at several heights.

## How we use it

1. **True angle** of every frame: the tilt of the straight line through the 10 markers (PCA), minus the subject's own upright angle (median of their 10 % least tilted frames). Sagittal is + forward, lateral is + right.
2. **Calibration** (`subject_first_trial`): the first 2 s of each subject's first trial (file names are recording times) give the upright reference for all that subject's trials. Notebook 01 checks with the markers that these first trials start upright.
3. **IMU 1 only** for the product: it sits 11.5 cm below C7, where the Backy device sits. IMU 2 and IMU 3 are only for comparison.
4. **Angle mapping:** IMU 1 sees about 2/3 of the marker angle. One straight line per axis (`true ≈ a · imu + b`) is fitted on PolyU and measured with subject-grouped cross-validation (notebook 03).
5. A threshold (10° by default) turns the angles into labels, for the truth and for the prediction alike.

The markers are the answer key only. They are never a model input, and the device has no markers.

## Limits to state in every presentation

- The labels come from marker geometry and a threshold. They are not annotations from the authors.
- Standing bending is not desk sitting. There are no sitting or prolonged-sitting labels.
- The markers measure the whole spine; the device measures the upper back at T4. The line fixes the average difference, not the differences between people.
- Pure axial rotation (twisting) barely changes the two tilt angles, so it ends up in "Upright".
