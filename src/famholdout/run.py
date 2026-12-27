"""Run the family-held-out validation study and write results/results.json.

Usage:  python -m famholdout.run --data data/MalMem2022.csv
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import roc_auc_score

from .data import MALMEM_SHA256, feature_columns, load_malmem
from .ensemble import AWVECCClassifier
from .explain import global_attribution
from .metrics import (
    brier_score,
    detection_rate,
    expected_calibration_error,
    explanation_stability,
    false_positives_per_1000,
)
from .models import default_base_estimators
from .splits import group_holdout_splits, in_distribution_split

THRESHOLD = 0.5  # fixed in PROTOCOL.md before any held-out result was seen


def evaluate(df, X, cols, split, seed, cv):
    y = df["label"].to_numpy()
    family = df["family"].to_numpy()
    tr, te = split.train_idx, split.test_idx
    clf = AWVECCClassifier(default_base_estimators(seed), cv=cv, random_state=seed).fit(X[tr], y[tr])

    base = clf.base_proba(X[te])
    models = {"AWV-ECC": base @ clf.weights_, **{n: base[:, i] for i, n in enumerate(clf.names_)}}
    y_te, fam_te = y[te], family[te]
    mal, ben = y_te == 1, y_te == 0

    out = {"name": split.name, "n_train": int(len(tr)), "n_test_malware": int(mal.sum()),
           "n_test_benign": int(ben.sum()), "weights": dict(zip(clf.names_, map(float, clf.weights_))),
           "models": {}, "per_family": {}}
    for name, p in models.items():
        out["models"][name] = {
            "detection_rate": detection_rate(p[mal], THRESHOLD),
            "missed": int((p[mal] < THRESHOLD).sum()),
            "fp_per_1000_benign": false_positives_per_1000(p[ben], THRESHOLD),
            "false_positives": int((p[ben] >= THRESHOLD).sum()),
            "ece": expected_calibration_error(y_te, p),
            "brier": brier_score(y_te, p),
            "auc": float(roc_auc_score(y_te, p)),
        }

    # Explanation stability: do the features that drive the detector on the
    # malware it was trained on also drive it on the malware it was not?
    xgb_model = clf.estimators_[clf.names_.index("XGB")]
    reference = global_attribution(xgb_model, X[tr][y[tr] == 1], seed=seed)
    top5 = [cols[i] for i in np.argsort(-reference)[:5]]
    out["reference_top5_features"] = top5
    p_ens = models["AWV-ECC"]
    for fam in sorted(set(fam_te[mal])):
        m = fam_te == fam
        attr = global_attribution(xgb_model, X[te][m], seed=seed)
        out["per_family"][fam] = {
            "n": int(m.sum()),
            "detection_rate": detection_rate(p_ens[m], THRESHOLD),
            "mean_probability": float(p_ens[m].mean()),
            "explanation_stability": explanation_stability(reference, attr),
            "top5_features": [cols[i] for i in np.argsort(-attr)[:5]],
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/MalMem2022.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cv", type=int, default=5, help="inner folds used to derive AWV-ECC weights")
    args = ap.parse_args()

    t0 = time.time()
    df = load_malmem(args.data)
    cols = feature_columns(df)
    X = df[cols].to_numpy(dtype=float)

    results = {
        "dataset": {"name": "CIC-MalMem-2022", "sha256": MALMEM_SHA256, "rows_after_dedup": int(len(df)),
                    "benign": int((df.label == 0).sum()), "malware": int((df.label == 1).sum()),
                    "features": len(cols),
                    "families": df[df.label == 1].groupby("family").size().to_dict(),
                    "family_category": df[df.label == 1].groupby("family")["category"].first().to_dict()},
        "protocol": {"threshold": THRESHOLD, "seed": args.seed, "inner_cv": args.cv, "benign_test_share": 0.2},
    }

    print("in-distribution baseline ...", flush=True)
    results["in_distribution"] = evaluate(df, X, cols, in_distribution_split(df, args.seed), args.seed, args.cv)

    for key, col in (("family_holdout", "family"), ("category_holdout", "category")):
        results[key] = []
        for split in group_holdout_splits(df, col, args.seed):
            r = evaluate(df, X, cols, split, args.seed, args.cv)
            m = r["models"]["AWV-ECC"]
            print(f"{key:17s} {split.name:13s} detection={m['detection_rate']:.4f} "
                  f"fp/1000={m['fp_per_1000_benign']:.2f} ece={m['ece']:.4f}", flush=True)
            results[key].append(r)

    results["environment"] = {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                              "runtime_seconds": round(time.time() - t0, 1)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(f"wrote {out / 'results.json'} in {results['environment']['runtime_seconds']}s")


if __name__ == "__main__":
    main()
