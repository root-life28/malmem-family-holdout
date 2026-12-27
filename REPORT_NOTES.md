## Interpretation

**The pre-specified rule is met, and the result should be read with the section above in mind.**

1. *Generalisation across families, within this dataset.* Removing a family from
   training costs little. Thirteen of fifteen families are detected in full when
   withheld. The two exceptions are Transponder and Reconyc, where a few
   percent of samples are missed, and they remain the weak points when their
   whole category is withheld. Random cross-validation hides this: in the
   in-distribution baseline both are detected in full.

2. *The ensemble adds little here.* AWV-ECC, the random forest and K-nearest
   neighbours are within a fraction of a percentage point of each other on
   held-out detection. The ensemble's advantage is on false positives: it
   produces none on the benign test partition, where logistic regression,
   K-nearest neighbours and XGBoost each produce some.

3. *Explanations are stable.* The features that drive the detector on training
   malware are the same ones that drive it on a withheld family. Rank
   correlation over all 55 features is close to 1 in both conditions partly
   because about half of the features carry almost no attribution in either;
   the top-5 overlap is the more informative of the two measures.

4. *What the explanations reveal is the main finding.* The most important
   feature is the total number of Windows services, and a rule on that feature
   alone comes close to the full ensemble. Clean and infected snapshots in this
   dataset differ by a handful of services, system-wide. That is a difference
   between two groups of snapshots. It may be caused by the malware, or by how
   and when the two groups were captured; the dataset cannot tell us which. A
   family the model has never seen still arrives in a snapshot with the
   "infected" service count, so withholding the family does not remove the cue.

   **Consequence:** a family-held-out test on CIC-MalMem-2022 is necessary but
   not sufficient evidence that a detector will recognise new malware in the
   field. A detector can pass it by learning the capture environment.

## Limits of this study

- One dataset. Benign and malicious snapshots each come from one laboratory
  set-up; there is no second environment against which to test the service-count
  cue.
- Families are withheld; individual malware binaries within a seen family are
  not. Several snapshots of the same binary can fall on both sides of the
  in-distribution split.
- One seed, one benign partition. The benign test partition has 5,847 samples,
  so an observed zero false positives is consistent with a true rate of up to
  about 0.5 per 1,000 (95% upper bound).
- Hyper-parameters were fixed defaults and not tuned.
- Fifteen families from 2022 and earlier, all Windows.

## What follows from this

The next test is across environments, not only across families: train on
snapshots from one environment and test on benign and infected snapshots
captured in another, and repeat the family-held-out design with
environment-level features (service, driver and module counts) removed or
normalised per machine. Both are needed before recommending a detector of this
kind to an organisation.
