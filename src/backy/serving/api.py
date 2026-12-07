"""Demo inference server for the hackathon (optional dependency: ``pip install -e .[serve]``).

Run:   uvicorn backy.serving.api:app --host 0.0.0.0 --port 8000
Phone and laptop on the same Wi-Fi; the app (or the ESP32 directly) POSTs batches of samples.

Endpoints (schemas in docs/api_contract.md):
  GET  /health
  POST /sessions/{user_id}/calibrate   {"samples": [...]}  ~3 s while sitting upright
  POST /sessions/{user_id}/samples     {"samples": [...]}  -> list of window results
  GET  /users/{user_id}/profile        personalisation state
"""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from backy.config import BackyConfig
from backy.data.backy_device import DEVICE_COLUMNS, payload_to_frame
from backy.inference.engine import StreamingEngine
from backy.models.bundle import ModelBundle


class Batch(BaseModel):
    # each sample = the 7 contract keys: timestamp_ms, Acceleration_X/Y/Z, AngularVelocity_X/Y/Z
    samples: list[dict[str, float]]


cfg = BackyConfig()   # device mount: cfg.imu.mount / right_axis (see esp32_data_contract.md)
cfg.alerts.demo_time_scale = float(os.getenv("BACKY_DEMO_TIME_SCALE", "1"))
_model_path = Path(os.getenv("BACKY_MODEL", cfg.paths.models / "posture_model_polyu.joblib"))
BUNDLE = ModelBundle.load(_model_path) if _model_path.exists() else None
ENGINES: dict[str, StreamingEngine] = {}

app = FastAPI(title="Backy AI", version="0.2.0")


def _frame(batch: Batch):
    try:
        return payload_to_frame(batch.samples)
    except ValueError as exc:
        raise HTTPException(422, f"{exc}. Expected keys: {DEVICE_COLUMNS}") from exc


@app.get("/health")
def health():
    return {"ok": True, "model": "physics_threshold" if BUNDLE is None else str(_model_path.name),
            "expects_columns": DEVICE_COLUMNS}


@app.post("/sessions/{user_id}/calibrate")
def calibrate(user_id: str, batch: Batch):
    if len(batch.samples) < 200:
        raise HTTPException(400, "send ~3 s of samples while sitting upright")
    old = ENGINES.get(user_id)                      # re-calibrating keeps the personal profile
    engine = StreamingEngine(BUNDLE, cfg, profile=old.policy.profile if old else None)
    engine.policy.profile.user_id = user_id
    ENGINES[user_id] = engine
    return {"imu_used": engine.imu_id, **engine.calibrate_frame(_frame(batch))}


@app.post("/sessions/{user_id}/samples")
def samples(user_id: str, batch: Batch):
    engine = ENGINES.get(user_id)
    if engine is None or engine.frame is None:
        raise HTTPException(409, "calibrate first")
    return engine.push_frame(_frame(batch))


@app.get("/users/{user_id}/profile")
def profile(user_id: str):
    engine = ENGINES.get(user_id)
    if engine is None:
        raise HTTPException(404, "unknown user")
    return engine.policy.profile.to_dict()
