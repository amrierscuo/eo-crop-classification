# Direction 1 PASTIS100 geometry gate

## Decision

The frozen zero-shot geometry gate completed on all 100 PASTIS100 patches and returned
`fallback_required`. This is a scientific outcome, not an execution failure.

Every individual geometry condition passed its pre-registered support requirements. The common
support contained 202 reference parcels, just above the frozen minimum of 200, across all five
official folds. The gate failed only the crop-class coverage requirement: seven classes had at
least ten common matches, versus the frozen minimum of eight. The threshold is not relaxed after
observing the result.

The primary Direction 1 experiment must therefore use the declared empirically calibrated
boundary-perturbation fallback. These direct neural outputs remain useful as a clearly labelled
secondary zero-shot domain-transfer analysis.

## Frozen adapter

The Direction 2 input adapter was fixed before the full run:

- split each chronological PASTIS S2 series into two halves;
- rank observations with a transparent no-SCL spectral proxy that penalizes invalid/saturated,
  white/bright, dark and bright-low-NDVI pixels;
- break ties by distance to the 25% and 75% temporal anchors, then date and index;
- select `B04, B03, B02, B08` and stack late `R,G,B,NIR` before early `R,G,B,NIR`;
- divide reflectance by 3000;
- resize 128 x 128 inputs to 256 x 256 with bilinear interpolation and return logits to 128 x 128;
- use crop labels only after instance matching for coverage reporting, never for date selection or
  model tuning.

The median selected dates were 2019-02-16 and 2019-07-16. PASTIS-R does not distribute an SCL
layer with these arrays, so the spectral score is explicitly a quality proxy rather than a
validated cloud mask.

## Full-profile result

The reference set contained 3,894 valid crop parcels.

| Geometry condition | Matched parcels | Match rate | Aggregate object F1 | Boundary F1 at 1 px | 95% patch-bootstrap interval | Mean matched IoU |
|---|---:|---:|---:|---:|---:|---:|
| FTW teacher zero-shot | 1,331 | 0.3418 | 0.3347 | 0.7489 | [0.7256, 0.7706] | 0.7070 |
| Teacher + Rwanda one-date refiner | 555 | 0.1425 | 0.1824 | 0.6081 | [0.5712, 0.6426] | 0.6844 |
| Teacher + Rwanda two-date refiner | 439 | 0.1127 | 0.1525 | 0.5968 | [0.5631, 0.6283] | 0.6887 |

All three conditions exceeded 300 matches, a 0.10 match rate, 60 patches with a match and 20
matches in every fold. Their common matched support was:

- 202 parcels (5.19% of all reference parcels);
- fold counts 52, 20, 32, 56 and 42;
- 12 represented crop classes;
- seven classes with at least ten observations.

The Rwanda refiners reduce rather than improve PASTIS boundary and object scores. This is
consistent with a strong Rwanda-to-France domain shift and is exactly why the transfer gate was
required before interpreting any crop-classification result.

Failure is strongly area-dependent. For the FTW teacher, failure rates decrease from 0.872 in the
smallest-area quartile to 0.474 in the largest. For the one-date refiner they decrease from 0.931
to 0.799; for the two-date refiner they remain 0.953 and 0.855. Parcel area must therefore remain
a primary stratification variable in Direction 1.

## Reproducibility

Fresh float32 inference and a second cache-backed run produced byte-identical canonical tables:

| Artifact | SHA-256 |
|---|---|
| `METRICS_PER_PATCH.csv` | `2b1f18bd8a57bceb7d6312598dd471c18a327ab2c967539caa5a332df0da5a09` |
| `METRICS_SUMMARY.csv` | `27e11622906310234be5b2d18ae9b63ba0d32cc09b3256ef785055d5891c0d5e` |
| `INSTANCE_MATCHES.csv` | `f3785401202a907b267cdefd88320916c275fc8d484ff01d938c28ed0364991a` |
| `GATE_DECISION.json` | `6b878d5671165f78fd61f10e098f557d2bcb1e954d50d4c83da0ef8314e96eff` |

The cache contract now requires float32 probabilities. A preliminary float16 cache was rejected
because quantization moved one or two borderline IoU matches between fresh and cached runs.

Canonical outputs are under `notebook_outputs/01_direction/viability_gate/full/`:

- `GATE_DECISION.json` and `RUN_MANIFEST.json`;
- per-patch, summary, instance-match and area-stratified CSV tables;
- frozen temporal-selection table;
- geometry montage and summary figure;
- compact Markdown gate report.

## Next executable step

Estimate condition-specific geometry-error distributions from the seven frozen Rwanda test tiles,
then implement deterministic labelled perturbations of PASTIS reference instances. The fallback
must reproduce the empirical boundary/object error ranges without using PASTIS crop labels for
calibration. It must pass a new support and fidelity audit on PASTIS100 before the full 53.7 GB
PASTIS-R download is authorized.
