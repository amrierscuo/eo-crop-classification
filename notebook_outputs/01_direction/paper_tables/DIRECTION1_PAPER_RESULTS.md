# Direction 1 — paper-ready results

## Scope

This fixed-oracle study evaluates **13,042 common matched parcels** from
**2,368 PASTIS-R patches** and all **18 crop-class IDs**.
The primary TempCNN experiment comprises **180 fitted models** and
**1,878,048 OOF prediction rows**, with exact one-time OOF coverage.

The non-oracle parcel geometries are **empirical Rwanda-calibrated proxy conditions**. They are
not direct U-Net inference on PASTIS-R. Results are conditional on the common cohort that can be
matched under every geometry condition.

## Main result: boundary quality affects crop classification

Geometry degradation reduced macro-F1 in **106/108**
factor cells; **70/108** paired cluster-bootstrap
intervals excluded zero. Single-date proxy geometry was negative in
**36/36** cells and significantly negative in
**35/36**.

In the prespecified 5 km/native/input-fusion focus, the macro-F1 effects were:

- teacher: -0.0082 [-0.0136, -0.0027];
- single-date: -0.0103 [-0.0154, -0.0048];
- two-date: -0.0059 [-0.0116, -0.0000].

## Multi-view contribution

At 5 km/native/oracle, macro-F1 was
**0.5731** for S2-only,
**0.5757** for S1-only,
**0.6504** for input fusion and
**0.6545** for feature fusion.
Both fusion variants beat S2-only in **72/72** matched comparisons and every IC95% was positive.
Feature fusion was below input fusion in **28/36**
cells, with **20** significantly negative; the more complex
dual encoder therefore did not provide a general advantage.

## Spatial and estimator sensitivity

The 5 km group-aware split changed macro-F1 by a mean
**+0.0037**
versus official folds across the 48 conditions: no systematic spatial-CV penalty was observed.
This is internal grouped CV, not evidence of external geographic transfer. The 1 km blocks are
singleton on the common cohort, so that regime is only a fold-assignment robustness check.

TempCNN beat RF for every S2-only comparison (mean delta
**+0.0646**) but lost for every S1-only comparison
(**-0.1091**) and every input-fusion comparison
(**-0.0213**). Thus the strong RF remains the better
headline fusion classifier, while TempCNN provides the explicit temporal/dual-encoder ablation.

## Interpretation constraints

- Bootstrap intervals are conditional on frozen fitted OOF predictions and do not include
  between-seed retraining variance.
- Grid and view contrasts compare independently fitted tasks and include training stochasticity.
  Geometry contrasts are cleaner: the same fitted model is evaluated across all geometries.
- No PASTIS-R crop labels were used to calibrate the Rwanda-derived proxy geometry conditions.
- Class names are intentionally not guessed; tables report the 18 official numeric semantic IDs.
