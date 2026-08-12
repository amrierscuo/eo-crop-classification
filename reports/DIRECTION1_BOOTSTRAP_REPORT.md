# Direction 1 bootstrap report

## Outcome

The local bootstrap and PASTIS100 geometry gate are complete. The frozen decision is
`fallback_required`. No Git repository was initialized, no upstream checkout was edited, and the
53.7 GB full PASTIS-R archive was not downloaded.

## Ordered local layout

| Path | Purpose | Publication policy |
|---|---|---|
| `configs/` | Frozen experiment and input contracts | Track |
| `external/` | Read-only shallow upstream checkouts | Ignore clones; track lock file only |
| `data/direction1/pastis100/` | Official TorchGeo viability data | Ignore raw data |
| `models/direction1/upstream/` | Official U-TAE/PAPs archives and extracted weights | Ignore weights |
| `scripts/` | Reproducible environment activation | Track |
| `src/` | Audits, downloaders and experiment code | Track |
| `notebook_outputs/01_direction/setup/` | Compact JSON audits and the tutorial figure | Track compact outputs |
| `notebooks/` | Source and verified executed notebooks | Track both publication forms |
| `reports/` | Scientific decisions and execution hand-off | Track |

Local storage after setup:

- PASTIS100 archive plus extraction: 4.464 GiB, 507 files;
- official U-TAE/PAPs archives plus extraction: 0.243 GiB, 47 files;
- five frozen upstream working clones: 0.648 GiB;
- modern Direction 1 environment: 7.532 GiB;
- isolated legacy environment: 4.714 GiB;
- free space on drive C after setup: approximately 249 GiB.

## Frozen upstream repositories

Exact commits and clone policy are recorded in `external/REPOSITORIES.lock.json`:

| Repository | Commit |
|---|---|
| CropHarvest | `aa3c94a667a737bd14329b53da3b5475607bda5f` |
| MultiviewCropClassification | `5ef7817a365f49010047de87fbcda8327b4b0038` |
| PASTIS benchmark | `43a0eceb9f40a6e6b0863b1a591407877812efcc` |
| TorchGeo | `c1a045e785efd7ae4b4377d618a6e6cf1bbc4309` |
| U-TAE/PAPs | `987874e27a98bb399277f2d55eb010744d26f881` |

All five working trees were clean after the tutorial checks. TorchGeo uses a documented sparse
checkout because a full Windows checkout exceeded the legacy path-length limit.

## Runtime validation

The modern environment at `work/envs/direction1` passed:

- Python 3.12.13, PyTorch 2.12.1+cu126 and TorchGeo 0.9.0 imports;
- real CUDA matrix multiplication on the NVIDIA GeForce RTX 3070;
- combined PyTorch, NumPy linear algebra and Matplotlib execution;
- `pip check` with no broken requirements;
- all 32 project unit tests.

OpenBLAS is pinned in `environment-direction1.yml`. This avoids the fatal Intel/LLVM OpenMP
collision observed in the first Windows environment solve without using the unsafe
`KMP_DUPLICATE_LIB_OK` workaround.

The isolated legacy environment at `work/envs/direction1_legacy_minimal` reproduced the historical
imports, CLI entry points, CUDA execution, PASTIS GeoJSON loading and small encoder forwards. It
also exposed a frozen upstream defect: `EncoderRNN.forward` unpacks the GRU state as an LSTM tuple,
although the example configuration selects GRU for four views. The checkout remains unchanged;
the new implementation must correct and test this behavior.

## Download and tutorial audit

PASTIS100 was downloaded from TorchGeo's pinned source and verified with the official MD5
`6b4a428bd27cdbc2abda44973ba42892`. The local archive SHA-256 is
`3e96a395a7d204f2ed1713e23738f117f1fca22b16027d8a9ba824ae9d7c5c0d`. All 100 samples open in
S2 semantic, S2 instance, S1 ascending and S1 descending modes. The extracted inventory contains
505 files and no missing view files.

The following official checkpoint archives were also verified and extracted:

| Asset | Bytes | SHA-256 | Load test |
|---|---:|---|---|
| U-TAE+PAPs panoptic | 61,999,770 | `92ae7cb7b25c586d89e627d049e2b39ad4db9a63606343ec65e6c8ef4d987a90` | 5/5 folds |
| U-TAE semantic | 57,766,390 | `43a9db40ca002d9feac3a6b387838f24c3a7191b4257065d83206379f8ef957a` | 5/5 folds |

Every checkpoint loads with PyTorch's restricted `weights_only=True` mode. As an actual tutorial
smoke, the official semantic Fold 1 model ran on the GPU against one normalized PASTIS100 patch
from its Fold 5 test split. The state dictionary matched strictly and produced finite logits with
shape `1 x 20 x 128 x 128`. Its single-patch accuracy is stored only as a diagnostic and must not
be cited as an experiment result.

Compact evidence:

- `notebook_outputs/01_direction/setup/ENVIRONMENT_AUDIT.json`
- `notebook_outputs/01_direction/setup/PASTIS100_AUDIT.json`
- `notebook_outputs/01_direction/setup/UPSTREAM_WEIGHTS_AUDIT.json`
- `notebook_outputs/01_direction/setup/UTAE_SEMANTIC_SMOKE.json`
- `notebook_outputs/01_direction/setup/LEGACY_TUTORIAL_AUDIT.json`
- `notebook_outputs/01_direction/setup/INPUT_AUDIT.json`
- `notebook_outputs/01_direction/setup/pastis100_tutorial_sample.png`

The geometry-gate notebook pair is also complete:

- `notebooks/01_Integrated_Crop_Classification_UNRUN.ipynb`: 15 stable-ID cells, seven code
  cells, no output, SHA-256 `321f9e42cd5ba7f2ec81700629b185143c22c987e89127d2984d71558d37b520`;
- `notebooks/01_Integrated_Crop_Classification_RUNNED.ipynb`: all seven code cells completed,
  zero error outputs, SHA-256 `d736cd816d04c50aa4bc1259fbca529d4d826cf56c6ae0c8b12f12b076cc6f13`.

## Reproduction commands

Modern setup checks, including a network-free PASTIS100 re-audit:

```powershell
. .\scripts\activate_direction1.ps1
python src\audit_direction1_environment.py
python src\download_direction1_pastis100.py --no-download
python src\audit_direction1_upstream_weights.py
python src\smoke_utae_semantic_pastis100.py
python src\validate_direction1_setup.py --require-smoke-data
python -m pip check
python -m unittest discover -s tests -v
```

Historical implementation audit:

```powershell
. .\scripts\activate_direction1_legacy.ps1
python ..\..\src\audit_direction1_legacy.py
python train_multiview.py --help
python train_singleview.py --help
```

## Next scientific step

The PASTIS100 geometry gate has now completed and selected the empirical boundary-perturbation
fallback. See `reports/DIRECTION1_GEOMETRY_GATE_REPORT.md`. The next implementation must estimate
condition-specific geometry errors from the frozen Rwanda test tiles, reproduce those error ranges
on PASTIS100 without crop-label tuning, and only then authorize the full PASTIS-R download.
