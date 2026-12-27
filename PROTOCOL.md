# Evaluation protocol

Version 1.0, fixed on 2026-12-27, before any held-out result was computed.
Changes after this date are recorded at the bottom of this file, never made
silently.

## Question

A detector for malware in memory dumps reports near-perfect accuracy under
random cross-validation (Sujon et al., ICCIT 2025, DOI
10.1109/ICCIT68739.2025.11490479). Under random splitting, samples of the same
malware family appear in both the training and the test data. Attackers deploy
new families. **Does the detector still work on a malware family it has never
seen?**

## Data

CIC-MalMem-2022 (Canadian Institute for Cybersecurity): 58,596 memory-dump
feature vectors, 29,298 benign and 29,298 malicious, 55 Volatility-derived
features, 15 malware families in 3 categories. See `DATA_REGISTER.md` for
source, checksum and family counts. Exact duplicate rows are removed before
anything else, as in the paper.

## Detector

The AWV-ECC ensemble of the paper: Logistic Regression, Decision Tree,
K-Nearest Neighbours, Random Forest and XGBoost combined by adaptive weighted
soft voting with error-correlation correction. Hyper-parameters are the fixed
defaults in `src/famholdout/models.py`; nothing is tuned on test data. The
ensemble weights are derived from 5-fold out-of-fold errors on the training
data of each split only.

## Splits

Benign samples carry no family, so a single benign partition (80% train, 20%
test, seed 42) is shared by every scenario.

| Scenario | Training malware | Test malware |
|---|---|---|
| In-distribution (baseline) | 80% of every family | 20% of every family |
| Family held out (15 runs) | the 14 other families | every sample of the withheld family |
| Category held out (3 runs) | the 2 other categories | every sample of the withheld category |

## Measures (all fixed in advance)

1. **Detection rate on the held-out family**: share of its samples with
   P(malware) >= 0.5. The 0.5 threshold is the one used in the paper.
2. **False positives per 1,000 benign samples** on the benign test partition.
3. **Calibration**: expected calibration error (10 equal-width bins) and Brier
   score on the test set of each split.
4. **Explanation stability**: exact TreeSHAP attributions from the ensemble's
   XGBoost member. The mean |SHAP| vector over training malware is compared
   with the mean |SHAP| vector over the held-out family by Spearman rank
   correlation (all 55 features) and Jaccard overlap of the top 5 features.

## Decision rule

For each family the detector **holds up** if held-out detection is at least
0.95 **and** false positives are at most 5 per 1,000 benign samples. Overall
the detector holds up only if it does so for every one of the 15 families.
The same rule is applied to the three category-held-out runs.

## Reporting commitment

Every run is reported: all 15 families, all 3 categories and all 5 base models,
whether or not the result is favourable. `results/results.json` is the raw
output of `python -m famholdout.run`; `VALIDATION_REPORT.md` is generated from
it by `scripts/make_report.py` with no manual editing of numbers.

## Change log

- 2026-12-27: version 1.0.
