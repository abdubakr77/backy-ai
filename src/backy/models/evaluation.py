"""Subject-grouped evaluation.  A subject is never in train and test at the same time.

Windows overlap in time and consecutive windows of one person are nearly identical,
so any random split would leak.  GroupKFold on subject_id is the minimum; with few
subjects use n_splits = n_subjects (leave-one-subject-out).
"""
from __future__ import annotations

import time
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, recall_score)
from sklearn.model_selection import GroupKFold


def _splits(groups: pd.Series, n_splits: int):
    n_groups = groups.nunique()
    if n_groups < 3:
        raise ValueError(f"only {n_groups} subject(s): subject-grouped CV needs >= 3")
    return GroupKFold(n_splits=min(n_splits, n_groups))


def classification_metrics(y_true, y_pred, labels) -> dict:
    rec = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    present = [i for i, c in enumerate(labels) if (np.asarray(y_true) == c).any()]
    return {
        "macro_f1": f1_score(y_true, y_pred, labels=[labels[i] for i in present], average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
        "min_class_recall": float(rec[present].min()) if present else np.nan,
        **{f"recall_{c}": float(rec[i]) for i, c in enumerate(labels)},
    }


def cv_classifier(df: pd.DataFrame, features: list[str], target: str, factory: Callable,
                  n_splits: int = 5, group_col: str = "subject_id", verbose: bool = True):
    """Out-of-fold predictions + pooled and per-fold metrics."""
    y = df[target].astype(str).to_numpy()
    labels = sorted(np.unique(y))
    X = df[features].replace([np.inf, -np.inf], np.nan)
    oof_pred = np.empty(len(df), dtype=object)
    oof_conf = np.full(len(df), np.nan)
    oof_fold = np.zeros(len(df), dtype=int)
    fold_scores = []
    for fold, (tr, te) in enumerate(_splits(df[group_col], n_splits).split(X, y, df[group_col]), 1):
        t0 = time.time()
        model = factory()
        model.fit(X.iloc[tr], y[tr])
        oof_pred[te] = model.predict(X.iloc[te])
        if hasattr(model, "predict_proba"):
            oof_conf[te] = model.predict_proba(X.iloc[te]).max(axis=1)
        oof_fold[te] = fold
        score = f1_score(y[te], oof_pred[te], average="macro", zero_division=0)
        fold_scores.append(score)
        if verbose:
            subj = ", ".join(sorted(df[group_col].iloc[te].unique()))
            print(f"  fold {fold}: macro-F1={score:.3f}  n_test={len(te)}  [{subj}]  {time.time()-t0:.1f}s")
    summary = classification_metrics(y, oof_pred, labels)
    summary.update(macro_f1_fold_mean=float(np.mean(fold_scores)), macro_f1_fold_std=float(np.std(fold_scores)),
                   folds=len(fold_scores), n_windows=len(df), n_subjects=df[group_col].nunique())
    preds = df[[group_col, "session_id", "t_end"]].assign(fold=oof_fold, y_true=y, y_pred=oof_pred, confidence=oof_conf)
    cm = pd.DataFrame(confusion_matrix(y, oof_pred.astype(str), labels=labels),
                      index=pd.Index(labels, name="true"), columns=pd.Index(labels, name="pred"))
    return summary, preds, cm


def cv_regressor(df: pd.DataFrame, features: list[str], targets: list[str], factory: Callable,
                 n_splits: int = 5, group_col: str = "subject_id", verbose: bool = True):
    Y = df[targets].to_numpy(float)
    X = df[features].replace([np.inf, -np.inf], np.nan)
    oof = np.full_like(Y, np.nan)
    for fold, (tr, te) in enumerate(_splits(df[group_col], n_splits).split(X, Y, df[group_col]), 1):
        model = factory()
        model.fit(X.iloc[tr], Y[tr])
        oof[te] = model.predict(X.iloc[te]).reshape(len(te), -1)
        if verbose:
            maes = [mean_absolute_error(Y[te, j], oof[te, j]) for j in range(len(targets))]
            print(f"  fold {fold}: MAE " + ", ".join(f"{t}={m:.2f}" for t, m in zip(targets, maes)))
    summary = {f"mae_{t}": mean_absolute_error(Y[:, j], oof[:, j]) for j, t in enumerate(targets)}
    return summary, oof
