# Direction 1 setup from the EO archive

## Outcome

The existing `crop_recovered_project` directory is the proposed Git working root. The suggested
GitHub repository name is `eo-crop-transferability`. This setup does not run `git init`, publish
anything, or copy material from the local Telegram export.

Direction 1 is now defined as a factorial experiment measuring how three upstream components
propagate into crop classification:

1. parcel geometry quality from Direction 2;
2. native versus reprojected/resampled grids from Direction 3;
3. optical, radar and radar-optical fusion models from the original multi-view idea.

The frozen machine-readable protocol is `configs/direction1_integrated_pastisr.json`.

## What the EO archive contributed

The read-only archive contains the original multi-view crop-classification papers, a CropHarvest
checkout, a multi-view implementation, BreizhCrops experiments, scripts 01-09, an early ISPRS
draft and notes on BreizhCrops, EuroCrops, PASTIS and Sen2Crop. Its useful scientific thread is
not the literal old code but the following question: can a crop model remain useful when spatial
support, geography and sensor views change?

The archive also exposed defects that must not be carried into the new experiment:

| Old element | Audit finding | Frozen replacement |
|---|---|---|
| `X_synthetic.npy` | It was an identical copy of the normalized original tensor. | Every geometry/grid condition must produce a measurable feature or support change. |
| Zero-shot and fine-tune scripts | They used random subsets of the same copied tensor. | Official folds plus 1 km and 5 km spatial groups; 2 km is a sensitivity analysis. |
| Geometry reprojection script | Geometry changed while the classifier still consumed unchanged `X` and `y`. | Recompute parcel support and features after every geometry/grid operation. |
| Result plotting | Expected filenames did not match the files produced by evaluation. | One configuration contract and tests validate all artifact paths. |
| Draft result table | The numbers are not supported by the recovered execution path. | No legacy result is treated as empirical evidence. |

The archive remains context only. Telegram HTML, private messages, downloaded papers, third-party
ZIP files and any material without a clear redistribution basis are excluded from the proposed
repository.

## Why PASTIS-R is the primary bridge

CropHarvest Rwanda and FTW Rwanda cannot be joined at pixel level: the local audit found 1,210
unique CropHarvest points, 70 FTW tiles and zero point-tile overlaps. CropHarvest is therefore
retained only for a later leave-country-out or leave-continent-out validation.

PASTIS-R is the primary bridge because the same released samples contain parcel-instance
annotations, semantic crop classes, Sentinel-2 time series and Sentinel-1 ascending/descending
time series. That makes the causal chain observable on common support:

`boundary model -> parcel instances -> grid/resampling -> parcel time series -> crop classifier`

The setup uses PASTIS100 through TorchGeo as a 100-series viability gate before any large data
download. The full PASTIS-R run remains explicit because the public archive is large.

## Frozen primary design

- Geometry: reference instances, FTW teacher, teacher plus the Rwanda one-date refiner, and teacher
  plus the Rwanda two-date refiner.
- Grid: native reference, Lambert-93 round trip with nearest-neighbour continuous resampling, and
  Lambert-93 round trip with bilinear continuous resampling. Masks always use nearest neighbour.
- Spatial evaluation: 1 km and 5 km primary blocks, with 2 km retained as a secondary sensitivity.
- Views: S2-only, S1-only, temporally aligned input fusion, and separate-encoder feature fusion.
- Models: a Random Forest parcel-summary sanity baseline, TempCNN as primary temporal encoder and
  GRU as secondary sensitivity.
- Evaluation: official five folds, fold-internal model selection, paired patch/block bootstrap,
  segmentation metrics, crop macro-F1/balanced accuracy, matched-parcel classification and an
  end-to-end panoptic crop score.

The core estimates are paired differences and interactions, not a universal model or CRS ranking.
Results will be stratified by crop, parcel area, boundary quality, fold and native Sentinel-2 tile.

## Viability gate and honest fallback

The Rwanda Direction 2 checkpoints are frozen in
`notebook_outputs/02_direction/full/DIRECTION1_MODEL_CONTRACT.json`. Their first PASTIS100 run is
a zero-shot domain-transfer test, not a claim that Rwanda-trained boundaries generalize to France.
The gate must report instance match rate, one-pixel boundary F1, IoU and failures by parcel area.

If too few instances can be matched, the fallback is an empirical error-transfer experiment:
estimate transparent boundary-error distributions from the Direction 2 Rwanda test tiles and apply
deterministic, labelled perturbations to the PASTIS reference masks. The paper must distinguish that
fallback from direct neural segmentation.

## Reproducibility layout

The Direction 1 work stays in the existing repository:

```text
crop_recovered_project/
  configs/direction1_integrated_pastisr.json
  environment-direction1.yml
  notebooks/01_Integrated_Crop_Classification_UNRUN.ipynb
  notebooks/01_Integrated_Crop_Classification_RUNNED.ipynb
  notebook_outputs/01_direction/
  notebook_outputs/02_direction/full/DIRECTION1_MODEL_CONTRACT.json
  src/validate_direction1_setup.py
  tests/test_direction1_setup.py
```

Large data, checkpoints and transient caches remain ignored. Contracts, metrics, compact tables,
figures, the source notebook and the verified executed notebook are intended for publication.

The planned public layer uses `docs/` for GitHub Pages and the ArcGIS Maps SDK for JavaScript for
the study areas, folds, parcel instances, prediction disagreements and spatial effect summaries.
The companion inference tool will be command-line first (`src/predict_direction1.py`) with a
reusable Python API, and will emit parcel raster/vector products, crop probabilities and a
provenance/quality-control JSON. Both are deliberately deferred until model selection is frozen.

Public availability does not automatically grant re-hosting rights. The repository will therefore
publish code, download instructions, source URLs, checksums and compact derived artifacts; raw
datasets will not be mirrored until their redistribution terms have been checked explicitly.

## Current execution status

The setup phase has now downloaded, checksummed and opened PASTIS100 in all four released views
(S2, S1 ascending, S1 descending and parcel instances). It has also downloaded and verified the
official five-fold U-TAE semantic and U-TAE+PAPs panoptic checkpoints. PASTIS-R remains deliberately
pending because its primary archive is 53.7 GB before extraction. The current executable checks are:

```powershell
. .\scripts\activate_direction1.ps1
python src\audit_direction1_environment.py
python src\validate_direction1_setup.py --require-smoke-data
python -m unittest discover -s tests
```

The next scientific step is to freeze the PASTIS100 temporal adapter and execute the geometry
viability gate. A full PASTIS-R transfer is authorized only after that gate produces usable parcel
matches and explicit failure statistics.
