# External repositories

This directory is reserved for read-only working clones of upstream projects. Nested repositories
are intentionally ignored by the parent project; only this file and `REPOSITORIES.lock.json` are
tracked.

Expected local clones:

| Directory | Upstream | Purpose |
|---|---|---|
| `pastis-benchmark/` | `VSainteuf/pastis-benchmark` | Official data loader, metadata, metrics and demo notebook. |
| `utae-paps/` | `VSainteuf/utae-paps` | Official PASTIS panoptic model and corrected metric implementation. |
| `cropharvest/` | `nasaharvest/cropharvest` | Auxiliary geographic-transfer benchmark and tutorial. |
| `MultiviewCropClassification/` | `fmenat/MultiviewCropClassification` | Original multi-view fusion implementation used as methodological context. |
| `torchgeo/` | `torchgeo/torchgeo` | PASTIS100 loader and maintained tutorials. |

Do not edit these checkouts to implement Direction 1. Project code belongs in `src/`, frozen
configuration in `configs/`, notebooks in `notebooks/`, and compact outputs in
`notebook_outputs/01_direction/`.
