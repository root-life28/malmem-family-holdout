"""Adaptive Weighted Voting with Error Correlation Correction (AWV-ECC).

Reference implementation of the ensemble described in:

    K. M. Sujon, A. I. Miraz, A. Shafi, T. Rahman, M. T. F. Shehun,
    M. M. Islam, M. M. I. Molla, "A Novel Approach to Malware Detection in
    Memory Forensics via Adaptive Weighted Voting with Error Correlation
    Correction," 28th Int. Conf. on Computer and Information Technology
    (ICCIT), 2025. DOI: 10.1109/ICCIT68739.2025.11490479

Each base classifier h_i receives the weight

    w_i  =  (1 / eps_i) / sum_j (1 + rho_ij)          (normalised to sum to 1)

where eps_i is the out-of-fold error rate of h_i and rho_ij is the Pearson
correlation between the out-of-fold binary error vectors of h_i and h_j.
Accurate models are rewarded; models whose mistakes duplicate the mistakes of
the other members are penalised.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_is_fitted


def error_correlation(errors: np.ndarray) -> np.ndarray:
    """Pearson correlation between the columns of a binary error matrix.

    ``errors`` has shape (n_samples, n_models); entry (n, i) is 1 when model
    i misclassified sample n. A model that makes no out-of-fold errors (or
    errs on every sample) has a constant error vector, for which correlation
    is undefined; its off-diagonal correlations are set to 0, i.e. it is
    treated as uncorrelated with the others.
    """
    errors = np.asarray(errors, dtype=float)
    m = errors.shape[1]
    rho = np.eye(m)
    std = errors.std(axis=0)
    centred = errors - errors.mean(axis=0)
    for i in range(m):
        for j in range(i + 1, m):
            if std[i] > 0 and std[j] > 0:
                r = float((centred[:, i] * centred[:, j]).mean() / (std[i] * std[j]))
                rho[i, j] = rho[j, i] = r
    return rho


def awv_ecc_weights(error_rates, rho, floor: float) -> np.ndarray:
    """Compute normalised AWV-ECC weights (Eq. 2-3 of the paper).

    ``floor`` is the smallest error rate allowed, so that a model with zero
    out-of-fold errors gets a large but finite weight.
    """
    eps = np.maximum(np.asarray(error_rates, dtype=float), floor)
    rho = np.asarray(rho, dtype=float)
    raw = (1.0 / eps) / (1.0 + rho).sum(axis=1)
    if np.any(raw <= 0) or not np.all(np.isfinite(raw)):
        raise ValueError("AWV-ECC produced a non-positive or non-finite weight")
    return raw / raw.sum()


class AWVECCClassifier(ClassifierMixin, BaseEstimator):
    """Soft-voting ensemble with AWV-ECC weights.

    Parameters
    ----------
    estimators : list of (name, estimator)
        Base classifiers; each must implement ``predict_proba``.
    cv : int
        Number of stratified folds used to obtain out-of-fold predictions.
    threshold : float
        Decision threshold on the weighted positive-class probability.
    random_state : int or None
        Seed for the fold assignment.
    n_jobs : int or None
        Parallelism passed to ``cross_val_predict``.

    Attributes
    ----------
    weights_ : ndarray of shape (n_estimators,)
    error_rates_ : ndarray, out-of-fold error rate of each base model
    error_correlation_ : ndarray of shape (n_estimators, n_estimators)
    estimators_ : list of fitted base models (refit on all training data)
    oof_proba_ : ndarray (n_samples, n_estimators), out-of-fold P(class 1)
    """

    def __init__(self, estimators, cv=10, threshold=0.5, random_state=42, n_jobs=None):
        self.estimators = estimators
        self.cv = cv
        self.threshold = threshold
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        self.classes_ = unique_labels(y)
        if len(self.classes_) != 2:
            raise ValueError("AWVECCClassifier supports binary problems only")
        if not self.estimators:
            raise ValueError("at least one base estimator is required")
        y01 = (y == self.classes_[1]).astype(int)

        folds = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
        oof = np.column_stack(
            [
                cross_val_predict(clone(est), X, y01, cv=folds, method="predict_proba", n_jobs=self.n_jobs)[:, 1]
                for _, est in self.estimators
            ]
        )
        errors = ((oof >= 0.5).astype(int) != y01[:, None]).astype(int)

        self.oof_proba_ = oof
        self.error_rates_ = errors.mean(axis=0)
        self.error_correlation_ = error_correlation(errors)
        # Half an error over the training set: the smallest rate we can resolve.
        self.weights_ = awv_ecc_weights(self.error_rates_, self.error_correlation_, floor=0.5 / len(y01))
        self.estimators_ = [clone(est).fit(X, y01) for _, est in self.estimators]
        self.names_ = [name for name, _ in self.estimators]
        return self

    def base_proba(self, X) -> np.ndarray:
        """P(class 1) from every base model, shape (n_samples, n_estimators)."""
        check_is_fitted(self, "estimators_")
        X = np.asarray(X)
        return np.column_stack([est.predict_proba(X)[:, 1] for est in self.estimators_])

    def predict_proba(self, X):
        p1 = self.base_proba(X) @ self.weights_
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        p1 = self.predict_proba(X)[:, 1]
        return self.classes_[(p1 >= self.threshold).astype(int)]
