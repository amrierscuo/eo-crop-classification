# Direction 2 — Rwanda field-boundary segmentation

## Status

The full reproducible run is complete. The clean UNRUN notebook and its executed RUNNED
counterpart are publishable. All numerical conclusions below come from the `full` profile;
the isolated `smoke` profile is diagnostic only.

## Research question

Does Rwanda-specific U-Net boundary refinement improve a transferable field-segmentation
teacher, and does using two Sentinel-2 dates improve over a single date? These geometry
conditions will be consumed by Direction 1 to measure their effect on parcel-level crop
classification.

## Public inputs and frozen split

- Fields of the World (FTW) Rwanda: 70 chips, CC-BY-4.0.
- Frozen FTW split: 57 train, 6 validation, 7 test chips.
- Two Sentinel-2 observation windows, each with RGB+NIR.
- Released FTW three-class U-Net / EfficientNet-B3 checkpoint, eight input channels, CC-BY.
- Exact input and checkpoint hashes are recorded in the data and run manifests.

Planet NICFI imagery remains disabled. It requires its separate participant licence and raw
imagery must not be redistributed by this project.

## Mandatory label correction

The Rwanda release is presence-only rather than exhaustive. Of 4,587,520 pixels, 3,458,232
(75.3835%) are class 3 (`unlabelled / ignore`) and only 1,129,288 are valid for evaluation.
There are zero supervised background pixels. Training a Rwanda-only three-class segmenter
would therefore silently teach an invalid background class.

The implemented design is instead:

1. train a binary boundary U-Net / ResNet-18 only on labelled pixels;
2. use the released FTW teacher for transferable background/field support;
3. calibrate the boundary threshold on the six validation chips;
4. fuse teacher background probability and refiner boundary probability;
5. evaluate exactly once on the seven frozen test chips.

## Full-profile results

Metrics are tile macro means. Parentheses are percentile 95% tile-bootstrap intervals. Class-3
pixels are excluded from every metric.

| Condition | Exact boundary F1 | Boundary F1@1 | Boundary F1@2 | Object-core F1 | Mean count error |
|---|---:|---:|---:|---:|---:|
| Released FTW teacher | 0.3712 | 0.6461 (0.5746–0.7298) | 0.7776 | 0.1608 (0.0254–0.3234) | +13.57 |
| Teacher + one-date refiner | 0.4399 | 0.7114 (0.6416–0.7807) | 0.8262 | 0.3076 (0.1327–0.5565) | −3.43 |
| Teacher + two-date refiner | 0.4132 | 0.6965 (0.6333–0.7591) | 0.8233 | 0.3293 (0.1610–0.5746) | −4.86 |

The local refiner improves the teacher by +0.0652 boundary F1@1 with one date and +0.0503 with
two dates. One date gives the strongest boundary score; two dates give the slightly stronger
object-core F1. Their intervals overlap, so the study does not claim temporal superiority from
seven test chips.

## Reproducibility controls

- deterministic seed `20260811`;
- exact FTW archive MD5 and model SHA-256 verification;
- strict checkpoint state-dictionary loading;
- official 57/6/7 split preserved;
- ignored-pixel loss and metrics tested;
- validation-only threshold selection;
- tile-level, not pixel-level, bootstrap;
- seven unit tests covering split, channels, loss masking, download ranges, fusion calibration,
  tolerance matching, and object matching;
- GeoTIFF/GeoJSON exports preserve the released EPSG:4326 transform;
- every path in the Direction-1 contract is project-relative.

Runtime for the verified full run: Python 3.12, PyTorch 2.12.1+cu126, CUDA 12.6, NVIDIA GeForce
RTX 3070. The conda specification is `environment-direction2.yml`.

## Outputs for Direction 1

For each of the seven test chips and each publishable condition, the pipeline writes:

- a three-band probability GeoTIFF (`background`, `interior`, `boundary`);
- a semantic GeoTIFF;
- an instance-core GeoTIFF;
- instance-core polygons as GeoJSON.

The machine-readable handoff is
`notebook_outputs/02_direction/full/DIRECTION1_INPUT_CONTRACT.json`. Direction 1 should compare
crop classification under reference parcels, teacher parcels, one-date refined parcels, and
two-date refined parcels, crossed with the Direction-3 CRS/resampling conditions.

## Limits

The results describe only the labelled support of seven frozen test chips. They do not identify
exhaustive field-mapping accuracy over Rwanda, and predictions outside labelled support remain
unvalidated. The instance output represents conservative field cores rather than a final
cadastral polygon product. Downstream relevance must therefore be established by the crop
classification experiment, not inferred solely from segmentation F1.

## Official references

- NASA/Radiant Rwanda documentation: <https://data.source.coop/nasa/rwanda-field-boundary-competition/Documentation.pdf>
- Fields of the World dataset registry: <https://github.com/fieldsoftheworld/ftw-datasets-list>
- Fields of the World baselines and released checkpoints: <https://github.com/fieldsoftheworld/ftw-baselines>
- Fields of the World paper: <https://arxiv.org/abs/2409.16252>
