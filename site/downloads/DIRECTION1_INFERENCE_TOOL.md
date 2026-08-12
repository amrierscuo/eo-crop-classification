# Direction 1 TempCNN inference tool

`src/predict_direction1_tempcnn.py` applies a five-model fold ensemble to new parcel-level monthly
feature cubes. It loads every fold-specific normalizer and model state from the verified TempCNN
registry, averages class probabilities and exports uncertainty diagnostics.

## Input

The input is an NPZ file created without pickled objects and containing:

- `features`: `N × 16 × 16` numeric array, converted to `float32`;
- `presence`: `N × 16 × 3` binary array for S2, S1 ascending and S1 descending;
- `sample_id`: optional one-dimensional string array of length `N`.

The 16 feature channels are `B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12`, followed by
three S1 ascending and three S1 descending channels. Months run from September 2018 through
December 2019. Values are monthly parcel-mask means on the grid expected by the chosen ensemble.
All channels belonging to an absent sensor-month must be zero.

The exact schema is frozen in `configs/direction1_inference_tool_v1.json`.

## Command

From the project root:

```powershell
python src/predict_direction1_tempcnn.py input_features.npz `
  --output crop_probabilities.csv
```

The default ensemble is `spatial_5000m / native_reference / s1_s2_input_fusion`. A different
registered ensemble can be selected explicitly:

```powershell
python src/predict_direction1_tempcnn.py input_features.npz `
  --output crop_probabilities.csv `
  --split-regime spatial_5000m `
  --grid-condition native_reference `
  --view s1_s2_feature_fusion `
  --device auto
```

The output contains the predicted numeric semantic ID, confidence, entropy, normalized entropy,
fold-vote agreement, standard deviation of the selected-class probability and all 18 class
probabilities. A JSON manifest records input/output hashes and the five exact model hashes.

## Scientific scope

This is an inference core for already aggregated parcel time series. It does not yet download raw
Sentinel imagery, segment an AOI or derive parcel masks. Those geospatial steps should call the
frozen grid and feature-extraction modules before this CLI.

Do not evaluate PASTIS-R accuracy by averaging all five models: most benchmark parcels occur in
the training data of some ensemble members. The published benchmark metrics use strict OOF
predictions instead. The ensemble is intended for genuinely external parcels.

Class names are deliberately not guessed; outputs retain official integer IDs 1–18.

## Verification

`src/smoke_direction1_inference.py` extracts six unlabelled feature cubes and executes the CLI
twice on CPU plus once on CUDA. The verified smoke requires:

- byte-identical CPU CSV files;
- valid probabilities summing to one;
- identical CPU/GPU predicted classes;
- maximum CPU/GPU probability difference below `2e-4`;
- exact hashes for all five model checkpoints.

The audit is `notebook_outputs/01_direction/inference_tool_smoke/SMOKE_AUDIT.json`.
