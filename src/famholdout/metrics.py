"""The four pre-specified measures of the validation protocol (see PROTOCOL.md)."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def detection_rate(proba_malware: np.ndarray, threshold: float = 0.5) -> float:
    """Share of malware samples flagged (recall on the malware samples given)."""
    proba_malware = np.asarray(proba_malware)
    return float((proba_malware >= threshold).mean())


def false_positives_per_1000(proba_benign: np.ndarray, threshold: float = 0.5) -> float:
    """False alarms per 1,000 benign samples."""
    proba_benign = np.asarray(proba_benign)
    return float(1000.0 * (proba_benign >= threshold).mean())


def expected_calibration_error(y: np.ndarray, proba: np.ndarray, bins: int = 10) -> float:
    """ECE with equal-width bins on the predicted malware probability."""
    y, proba = np.asarray(y, dtype=float), np.asarray(proba, dtype=float)
    idx = np.minimum((proba * bins).astype(int), bins - 1)
    ece = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - proba[mask].mean())
    return float(ece)


def brier_score(y: np.ndarray, proba: np.ndarray) -> float:
    y, proba = np.asarray(y, dtype=float), np.asarray(proba, dtype=float)
    return float(np.mean((proba - y) ** 2))


def explanation_stability(attr_reference: np.ndarray, attr_other: np.ndarray, top_k: int = 5) -> dict:
    """Compare two global attribution vectors (mean |SHAP| per feature).

    Returns the Spearman rank correlation over all features and the Jaccard
    overlap of the ``top_k`` most important features.
    """
    a, b = np.asarray(attr_reference, dtype=float), np.asarray(attr_other, dtype=float)
    rho = spearmanr(a, b).statistic
    top_a, top_b = set(np.argsort(-a)[:top_k]), set(np.argsort(-b)[:top_k])
    return {
        "spearman": float(rho) if np.isfinite(rho) else 0.0,
        "top_k_jaccard": len(top_a & top_b) / len(top_a | top_b),
        "top_k": top_k,
    }
