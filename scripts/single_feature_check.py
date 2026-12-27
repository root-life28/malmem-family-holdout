"""How far does ONE feature get? A check on what the detector may be relying on.

Takes the most important feature of the in-distribution model (from
results/results.json), fits a one-threshold rule on the training split and
scores it on the test split, overall and per malware family.

Usage:  python scripts/single_feature_check.py --data data/MalMem2022.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from famholdout.data import feature_columns, load_malmem
from famholdout.splits import in_distribution_split


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/MalMem2022.csv")
    ap.add_argument("--results", default="results/results.json")
    ap.add_argument("--out", default="results/single_feature_check.json")
    args = ap.parse_args()

    results = json.loads(Path(args.results).read_text())
    seed = results["protocol"]["seed"]
    df = load_malmem(args.data)
    y, fam = df["label"].to_numpy(), df["family"].to_numpy()
    split = in_distribution_split(df, seed)
    tr, te = split.train_idx, split.test_idx

    out = {"features": []}
    for feature in results["in_distribution"]["reference_top5_features"][:3]:
        x = df[feature].to_numpy(dtype=float)
        stump = DecisionTreeClassifier(max_depth=1, random_state=seed).fit(x[tr, None], y[tr])
        pred = stump.predict(x[te, None])
        mal, ben = y[te] == 1, y[te] == 0
        pct = lambda v: [float(q) for q in np.percentile(v, [5, 50, 95])]
        out["features"].append({
            "feature": feature,
            "threshold": float(stump.tree_.threshold[0]),
            "malware_side": "below" if stump.predict([[x.min() - 1]])[0] == 1 else "above",
            "test_accuracy": float((pred == y[te]).mean()),
            "test_detection_rate": float(pred[mal].mean()),
            "test_fp_per_1000_benign": float(1000 * pred[ben].mean()),
            "lowest_family_detection": min(
                ((f, float(pred[fam[te] == f].mean())) for f in sorted(set(fam[te][mal]))), key=lambda t: t[1]),
            "benign_p5_p50_p95": pct(x[y == 0]),
            "malware_p5_p50_p95": pct(x[y == 1]),
        })
    out["constant_features"] = [c for c in feature_columns(df) if df[c].nunique() == 1]
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
