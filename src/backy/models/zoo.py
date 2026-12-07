"""ML models, kept only to COMPARE with the main method (models/angle_mapping.py).

We use ML in the product only if it is clearly better in measured numbers, and the
team decides. Extra-trees: small, fast, no scaling needed, and works well on tables.
"""
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


def angle_regressor(random_state=42, n_jobs=4):
    """Predicts one angle (degrees) from the window features."""
    return Pipeline([
        ("fill_missing", SimpleImputer(strategy="median")),
        ("model", ExtraTreesRegressor(n_estimators=200, min_samples_leaf=3,
                                      random_state=random_state, n_jobs=n_jobs)),
    ])


def posture_classifier(random_state=42, n_jobs=4):
    """Predicts the posture label directly from the window features (the old approach)."""
    return Pipeline([
        ("fill_missing", SimpleImputer(strategy="median")),
        ("model", ExtraTreesClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced",
                                       random_state=random_state, n_jobs=n_jobs)),
    ])
