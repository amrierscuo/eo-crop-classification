# Direction 1 results site

Static, reproducible publication package for the completed Direction 1 crop-classification experiment.

## Public scope

The site contains:

- the verified result summary and selected paper tables;
- four publication figures in SVG;
- the clean and executed Direction 1 notebooks;
- the inference-tool contract;
- lightweight WGS84 GeoJSON for 2,433 PASTIS-R patch footprints and the 1 km / 5 km spatial blocks;
- build provenance and SHA-256 records.

It deliberately excludes raw Sentinel rasters, parcel masks, caches, trained checkpoints, and other heavyweight data.

## Deterministic build

From the project root:

```powershell
& '..\..\work\envs\direction1\python.exe' 'src\build_direction1_site.py'
```

The builder first verifies the frozen hashes declared in
`configs/direction1_site_v1.json`. A mismatch stops the build. A successful run
writes `site/data/BUILD_AUDIT.json` and reproduces the same GeoJSON and result
JSON bytes for the same inputs.

## Local preview

```powershell
python -m http.server 4183 --directory site
```

Open `http://127.0.0.1:4183/`. Loading the page as a local file is unsupported
because the browser must fetch JSON and GeoJSON assets.

The map uses ArcGIS Maps SDK for JavaScript from the Esri CDN and a public Esri
imagery service. No API key or secret is embedded in the repository.

## Validation

```powershell
& '..\..\work\envs\direction1\python.exe' -m unittest discover -s tests -v
node --check site\app.js
```

The site tests validate feature counts, coordinate ranges, fold domains,
figure/notebook byte identity, public result contracts, absence of embedded API
keys, and the GitHub Pages artifact path.

## GitHub Pages

`.github/workflows/pages.yml` publishes the already built `site/` directory on
push to `main` or through manual dispatch. Before the first deployment, enable
GitHub Pages with **Source: GitHub Actions** in the repository settings.

The present package only prepares the workflow. Repository initialization,
remote selection, commit, push, and activation of Pages remain explicit release
steps.
