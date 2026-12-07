"""Honest evaluation with subject-grouped cross-validation.

The subjects are split into folds. Each fold fits on the other subjects and is tested on
subjects it has never seen. Windows of one person overlap and look almost the same, so a
random split would leak and give numbers that are too good.

Every method returns "out-of-fold" predictions: each window is predicted by the fold
where its subject was in the test part. The scores are then computed once on all of them.

Scores:
  * MAE: mean absolute error of the angle, in degrees, per axis
  * accuracy and macro-F1 of the labels after the threshold rule
    (sagittal 3 classes, lateral 3 classes, core 5 classes, combined 9 classes)

The window table must have finite true angles (drop the other rows first).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from sklearn.model_selection import GroupKFold

from backy.labels.posture import posture_labels
from backy.models.angle_mapping import fit_mapping, map_angles

TRUE_COLS = ["true_sagittal_deg", "true_lateral_deg"]
LABEL_VIEWS = {"sagittal": "sagittal_class", "lateral": "lateral_class",
               "core": "posture_core", "combined": "posture"}


def subject_folds(windows, n_splits):
    """List of (train_rows, test_rows). Every subject is in exactly one test part."""
    n_subjects = windows["subject_id"].nunique()
    folds = GroupKFold(n_splits=min(n_splits, n_subjects))
    return list(folds.split(windows, groups=windows["subject_id"]))


def cv_mapping(windows, n_splits):
    """Main method. Returns (pred_sagittal, pred_lateral, lines): lines = a, b of every fold."""
    pred_sag = np.full(len(windows), np.nan)
    pred_lat = np.full(len(windows), np.nan)
    lines = []
    for fold, (train, test) in enumerate(subject_folds(windows, n_splits), start=1):
        mapping = fit_mapping(windows.iloc[train])
        test_part = windows.iloc[test]
        pred_sag[test], pred_lat[test] = map_angles(test_part["sag_mean"], test_part["lat_mean"], mapping)
        lines.append({"fold": fold,
                      "test_subjects": ", ".join(sorted(test_part["subject_id"].unique())),
                      "sagittal_a": mapping["sagittal"]["a"], "sagittal_b": mapping["sagittal"]["b"],
                      "lateral_a": mapping["lateral"]["a"], "lateral_b": mapping["lateral"]["b"]})
    return pred_sag, pred_lat, pd.DataFrame(lines)


def cv_regressors(windows, features, make_model, n_splits, verbose=True):
    """ML comparison: one regressor for the sagittal angle and one for the lateral angle."""
    X = windows[features]
    pred_sag = np.full(len(windows), np.nan)
    pred_lat = np.full(len(windows), np.nan)
    for fold, (train, test) in enumerate(subject_folds(windows, n_splits), start=1):
        model = make_model()
        model.fit(X.iloc[train], windows["true_sagittal_deg"].iloc[train])
        pred_sag[test] = model.predict(X.iloc[test])
        model = make_model()
        model.fit(X.iloc[train], windows["true_lateral_deg"].iloc[train])
        pred_lat[test] = model.predict(X.iloc[test])
        if verbose:
            print(f"  fold {fold}: {len(test)} test windows")
    return pred_sag, pred_lat


def cv_classifier(windows, features, labels, make_model, n_splits, verbose=True):
    """ML comparison: a classifier that predicts the label directly (no angles)."""
    X = windows[features]
    y = np.asarray(labels, dtype=object)
    pred = np.empty(len(windows), dtype=object)
    for fold, (train, test) in enumerate(subject_folds(windows, n_splits), start=1):
        model = make_model()
        model.fit(X.iloc[train], y[train])
        pred[test] = model.predict(X.iloc[test])
        if verbose:
            print(f"  fold {fold}: {len(test)} test windows")
    return pred


def label_scores(y_true, y_pred, name):
    """Accuracy and macro-F1 (average F1 over the classes present in y_true)."""
    y_true = np.asarray(y_true, dtype=str)
    y_pred = np.asarray(y_pred, dtype=str)
    classes = sorted(set(y_true))
    return {f"{name}_accuracy": accuracy_score(y_true, y_pred),
            f"{name}_macro_f1": f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)}


def angle_report(true_sag, true_lat, pred_sag, pred_lat, threshold):
    """Angle errors + label scores after applying the same threshold to truth and prediction."""
    truth = posture_labels(true_sag, true_lat, threshold)
    pred = posture_labels(pred_sag, pred_lat, threshold)
    report = {"mae_sagittal_deg": mean_absolute_error(true_sag, np.nan_to_num(pred_sag)),
              "mae_lateral_deg": mean_absolute_error(true_lat, np.nan_to_num(pred_lat))}
    for name, col in LABEL_VIEWS.items():
        report.update(label_scores(truth[col], pred[col], name))
    return report


def per_subject_report(windows, pred_sag, pred_lat, threshold):
    """angle_report for every subject on its own (one row per subject)."""
    rows = []
    for subject in sorted(windows["subject_id"].unique()):
        rows_of_subject = (windows["subject_id"] == subject).to_numpy()
        part = windows[rows_of_subject]
        report = angle_report(part["true_sagittal_deg"], part["true_lateral_deg"],
                              pred_sag[rows_of_subject], pred_lat[rows_of_subject], threshold)
        rows.append({"subject_id": subject, "windows": len(part), **report})
    return pd.DataFrame(rows)
