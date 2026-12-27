# malmem-family-holdout

A validation study with one question: **does an explainable ensemble malware
detector still work on malware families it has never seen?**

Detectors for malware in memory dumps are usually evaluated by random
cross-validation, and report accuracy close to 100%. Under a random split,
samples of the same malware family sit in both the training and the test data.
Attackers deploy new families. This repository tests the detector the way it
would be used: every sample of a family is removed from training, and the
detector is scored on that family.

The detector is the AWV-ECC ensemble (Sujon et al., ICCIT 2025, DOI
[10.1109/ICCIT68739.2025.11490479](https://doi.org/10.1109/ICCIT68739.2025.11490479)),
of which I am a co-author; its reference implementation is in the companion
repository `awv-ecc`. Under random cross-validation it reaches 0.9999 accuracy.

## What is in this repository

| File | Purpose |
|---|---|
| [PROTOCOL.md](PROTOCOL.md) | Splits, measures and decision rule, fixed before any held-out result was computed |
| [DATA_REGISTER.md](DATA_REGISTER.md) | The dataset, its source, checksum and known properties |
| [VALIDATION_REPORT.md](VALIDATION_REPORT.md) | The results, generated from `results/results.json` |
| `src/famholdout/` | Splits, the four measures, TreeSHAP attributions, the study runner |
| `results/` | Raw output of the run reported here |

## Measures, fixed in advance

1. Detection rate on the held-out family
2. False positives per 1,000 benign samples
3. Calibration (expected calibration error, Brier score)
4. Stability of explanations between training families and the held-out family

Decision rule: the detector holds up on a family if held-out detection is at
least 0.95 and false positives are at most 5 per 1,000 benign samples.

## Result in brief

CIC-MalMem-2022, 58,027 samples after de-duplication, 15 families. Full tables
are in [VALIDATION_REPORT.md](VALIDATION_REPORT.md).

| | In-distribution | Family held out (15 runs) | Category held out (3 runs) |
|---|---|---|---|
| Detection rate | 1.0000 | mean 0.9979, lowest 0.9754 (Transponder) | 1.0000 / 0.9939 / 0.9981 |
| False positives per 1,000 benign | 0.00 | 0.00 in every run | 0.00 in every run |
| Expected calibration error | | mean 0.0008, highest 0.0065 | highest 0.0045 |
| Explanation top-5 overlap | mean 0.80 | mean 0.93 | |

- **The pre-specified rule is met for 15 of 15 families.**
- Two families are partly missed when withheld: Transponder (59 of 2,403
  samples) and Reconyc (12 of 1,568). Random cross-validation detects both in
  full and so hides this.
- **The explanations show why the result should not be over-read.** The feature
  the detector leans on most is the total number of Windows services. A
  single rule, "fewer than 391 services means malware", scores 0.9970 accuracy
  on the test split by itself. Clean and infected snapshots in this dataset
  differ in system-wide counts, and an unseen family arrives with the same
  difference. Whether that difference comes from the malware or from how the
  snapshots were captured cannot be determined from this dataset.
- So passing a family-held-out test on CIC-MalMem-2022 is necessary but not
  sufficient evidence that a detector will recognise new malware in the field.
  The next test has to be across capture environments.

## Reproduce

```
pip install -e .
python scripts/download_data.py
python -m famholdout.run --data data/MalMem2022.csv        # about 15 minutes on a laptop
python scripts/single_feature_check.py --data data/MalMem2022.csv
python scripts/make_report.py
```

The run is seeded (42); the loader refuses a data file whose SHA-256 differs
from the registered one.

## Tests

```
pip install -e .[dev]
pytest
```

Seven tests, including that a withheld family never appears in training data,
that the benign test partition is identical across every run, and that each
measure matches a hand calculation.

## Status

Version 0.1: Stage 1 and 2 outputs (data register, protocol, baseline
reproduction, held-out validation). Not yet peer reviewed. Issues and
corrections are welcome.

## License

MIT. See [LICENSE](LICENSE).
