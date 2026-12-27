"""The five base classifiers used in the paper: LR, DT, KNN, RF, XGB."""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def default_base_estimators(random_state: int = 42, n_jobs: int | None = -1):
    """Return ``[(name, estimator), ...]`` for LR, DT, KNN, RF and XGB.

    Scaling lives inside the pipelines of the scale-sensitive models, so it
    is always fitted on training folds only.
    """
    from xgboost import XGBClassifier

    return [
        ("LR", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=random_state))),
        ("DT", DecisionTreeClassifier(random_state=random_state)),
        ("KNN", make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, n_jobs=n_jobs))),
        ("RF", RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=n_jobs)),
        (
            "XGB",
            XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=n_jobs,
            ),
        ),
    ]
