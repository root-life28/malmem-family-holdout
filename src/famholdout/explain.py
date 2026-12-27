"""Exact TreeSHAP attributions from the ensemble's XGBoost member."""
from __future__ import annotations

import numpy as np


def tree_shap(xgb_model, X: np.ndarray) -> np.ndarray:
    """Per-sample, per-feature SHAP contributions (log-odds), bias column dropped."""
    import xgboost as xgb

    contribs = xgb_model.get_booster().predict(xgb.DMatrix(np.asarray(X, dtype=float)), pred_contribs=True)
    return contribs[:, :-1]


def global_attribution(xgb_model, X: np.ndarray, max_samples: int = 1000, seed: int = 42) -> np.ndarray:
    """Mean absolute SHAP value per feature over (a sample of) X."""
    X = np.asarray(X, dtype=float)
    if len(X) > max_samples:
        X = X[np.random.default_rng(seed).choice(len(X), max_samples, replace=False)]
    return np.abs(tree_shap(xgb_model, X)).mean(axis=0)
