"""Demo server for the hackathon (install with: pip install -e .[serve]).

Run:   uvicorn backy.serving.api:app --host 0.0.0.0 --port 8000
The phone (or the ESP32) and the laptop must be on the same Wi-Fi.

Endpoints (details in docs/api_contract.md):
  GET  /health
  POST /sessions/{user_id}/calibrate    {"samples": [...]}   about 3 s while sitting upright
  POST /sessions/{user_id}/samples      {"samples": [...]}   -> list of window results
  GET  /users/{user_id}/profile         personalisation state
  PUT  /users/{user_id}/threshold       {"lean_threshold_deg": 12}   the user's own threshold
"""
import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from backy.config import BackyConfig
from backy.data.backy_device import DEVICE_COLUMNS, payload_to_frame
from backy.inference.engine import StreamingEngine
from backy.models.angle_mapping import load_mapping

cfg = BackyConfig()       # device mount: cfg.imu.device_right_axis / device_right_sign
cfg.alerts.demo_time_scale = float(os.getenv("BACKY_DEMO_TIME_SCALE", "1"))
MAPPING_PATH = os.getenv("BACKY_MAPPING", cfg.paths.mapping_file)
MAPPING = load_mapping(MAPPING_PATH) if os.path.exists(MAPPING_PATH) else None
ENGINES = {}              # user_id -> StreamingEngine

app = FastAPI(title="Backy AI", version="0.3.0")


class Batch(BaseModel):
    # every sample has the 7 contract keys: timestamp_ms, Acceleration_X/Y/Z, AngularVelocity_X/Y/Z
    samples: list[dict[str, float]]


class Threshold(BaseModel):
    lean_threshold_deg: float


def to_frame(batch):
    try:
        return payload_to_frame(batch.samples)
    except ValueError as error:
        raise HTTPException(422, f"{error}. Expected keys: {DEVICE_COLUMNS}") from error


@app.get("/health")
def health():
    return {"ok": True,
            "method": "imu_tilt_mapping" if MAPPING else "imu_tilt (no mapping file found)",
            "mapping": MAPPING,
            "expects_columns": DEVICE_COLUMNS}


@app.post("/sessions/{user_id}/calibrate")
def calibrate(user_id: str, batch: Batch):
    if len(batch.samples) < 200:
        raise HTTPException(400, "send about 3 s of samples (300 rows) while sitting upright")
    old = ENGINES.get(user_id)                        # calibrating again keeps the personal profile
    engine = StreamingEngine(cfg, MAPPING, profile=old.policy.profile if old else None)
    engine.policy.profile.user_id = user_id
    result = engine.calibrate_frame(to_frame(batch))
    ENGINES[user_id] = engine                          # saved only after a good calibration
    return result


@app.post("/sessions/{user_id}/samples")
def samples(user_id: str, batch: Batch):
    engine = ENGINES.get(user_id)
    if engine is None:
        raise HTTPException(409, "calibrate first")
    return engine.push_frame(to_frame(batch))


@app.get("/users/{user_id}/profile")
def profile(user_id: str):
    engine = ENGINES.get(user_id)
    if engine is None:
        raise HTTPException(404, "unknown user, calibrate first")
    return {**engine.policy.profile.to_dict(), "current_threshold_deg": engine.policy.lean_threshold()}


@app.put("/users/{user_id}/threshold")
def set_threshold(user_id: str, body: Threshold):
    engine = ENGINES.get(user_id)
    if engine is None:
        raise HTTPException(404, "unknown user, calibrate first")
    low, high = cfg.alerts.lean_threshold_range_deg
    if not low <= body.lean_threshold_deg <= high:
        raise HTTPException(422, f"lean_threshold_deg must be between {low} and {high}")
    engine.policy.profile.lean_threshold_deg = body.lean_threshold_deg
    engine.policy.profile.threshold_extra_deg = 0.0     # a new choice by the user starts fresh
    return {**engine.policy.profile.to_dict(), "current_threshold_deg": engine.policy.lean_threshold()}
