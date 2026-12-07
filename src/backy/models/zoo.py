"""Candidate models.  Small, fast, and exportable (ONNX / C for ESP32) on purpose.

The physics baseline needs no training: it thresholds the calibrated IMU tilt with the
same rule that produced the marker pseudo-labels.  Any ML model has to beat it to earn
its place in the app.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from backy.labels.posture import posture_labels


def physics_predict(windows: pd.DataFrame, target: str, threshold_deg: float) -> np.ndarray:
    labels = posture_labels(windows["sag_mean"], windows["lat_mean"], threshold_deg)
    return labels[target].to_numpy()


def classifier_zoo(random_state: int = 42, n_jobs: int = 4) -> dict[str, Callable[[], Pipeline]]:
    imp = lambda: SimpleImputer(strategy="median")  # noqa: E731
    return {
        "logreg": lambda: Pipeline([("imp", imp()), ("sc", StandardScaler()),
                                    ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
        "tree_d6": lambda: Pipeline([("imp", imp()), ("clf", DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=20, class_weight="balanced", random_state=random_state))]),
        "random_forest": lambda: Pipeline([("imp", imp()), ("clf", RandomForestClassifier(
            n_estimators=200, min_samples_leaf=3, class_weight="balanced_subsample",
            random_state=random_state, n_jobs=n_jobs))]),
        "extra_trees": lambda: Pipeline([("imp", imp()), ("clf", ExtraTreesClassifier(
            n_estimators=200, min_samples_leaf=2, class_weight="balanced",
            random_state=random_state, n_jobs=n_jobs))]),
        "hist_gb": lambda: Pipeline([("imp", imp()), ("clf", HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=random_state))]),
    }


def angle_regressor(random_state: int = 42, n_jobs: int = 4) -> Pipeline:
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("reg", ExtraTreesRegressor(
        n_estimators=200, min_samples_leaf=3, random_state=random_state, n_jobs=n_jobs))])
