"""Save / load a trained model together with everything inference needs."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import joblib


@dataclass
class ModelBundle:
    model: object
    features: list[str]
    target: str
    classes: list[str]
    window_s: float
    hop_s: float
    lean_threshold_deg: float
    trained_on: str = "PolyU Spinal-Curvature-Dataset (standing trunk bending), marker pseudo-labels"
    cv_metrics: dict = field(default_factory=dict)
    notes: str = "Not validated on sitting or on the Backy device yet."

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        meta = {k: v for k, v in asdict(self).items() if k != "model"}
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    @staticmethod
    def load(path: Path) -> "ModelBundle":
        return joblib.load(path)
