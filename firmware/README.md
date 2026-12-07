# firmware/

Space for the ESP32 code, owned by the hardware team. The AI side only depends on the [data contract](../docs/esp32_data_contract.md):

- one IMU at T4 (about 11 cm below C7), 7 columns per row: `timestamp_ms`, acceleration XYZ in g, angular velocity XYZ in deg/s;
- fixed 100 Hz from a hardware timer (one row every 10 ms);
- batches of about 0.5 s (50 samples at 100 Hz) over BLE or HTTP, with a `seq` counter;
- a CSV logging mode for data collection sessions;
- a photo and a note of the mounting orientation (which axis points to the wearer's right).
