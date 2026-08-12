# Lane B — rerun controllato Belle-Île

> **Stato:** questo è il risultato v1, conservato per tracciabilità. Il risultato empirico corrente è in `LANE_B_V2_SPATIAL_REPORT.md` e usa 12 date, maschera SCL e cross-validation spaziale.

## Stato

Completato. Questo è un pilot empirico nuovo e riproducibile, non la ricostruzione delle tabelle storiche del manoscritto legacy.

## Dati

- 1.050 parcelle Belle-Île 2017 con ID presenti nell'indice L2A ufficiale BreizhCrops; 1.342 geometrie nella sorgente, 1.050 abbinate uno-a-uno.
- Sette classi osservate; distribuzione fortemente sbilanciata, con sole 4 parcelle `rapeseed` e 2 `orchards`.
- Tre acquisizioni Sentinel-2 L2A a copertura completa delle parcelle: 2017-04-12, 2017-07-16 e 2017-10-14.
- Bande B02, B03, B04 e B08, 10 m, EPSG:32630, digital number di riflettanza non scalati; fattore di scala `1e-4`.
- Copertura nuvolosa dichiarata a livello di tile: 0,415%, 4,410% e 0,028%. Nessuna maschera SCL aggiuntiva nel pilot.
- Ogni GeoTIFF è 1.468 × 1.109 pixel e circa 13,0 MB. STAC item, URL di richiesta, CRS, trasformazione, nodata e SHA-256 sono in `data/lane_b_pilot/source/sentinel2_l2a/SOURCE_MANIFEST.json`.

Fonti: [BreizhCrops ufficiale](https://github.com/dl4sits/BreizhCrops), [Planetary Computer Sentinel-2 L2A](https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-2-l2a), [Data API](https://planetarycomputer.microsoft.com/api/data/v1/docs).

## Disegno

| Condizione | CRS | Kernel | Risoluzione | Origine griglia | Aggregazione |
|---|---|---|---:|---|---|
| `utm30_nearest` | EPSG:32630 | nearest | 10 m | (0, 0) | media pixel-center |
| `utm30_bilinear` | EPSG:32630 | bilinear | 10 m | (0, 0) | media pixel-center |
| `lambert93_nearest` | EPSG:2154 | nearest | 10 m | (0, 0) | media pixel-center |
| `lambert93_bilinear` | EPSG:2154 | bilinear | 10 m | (0, 0) | media pixel-center |

Ogni condizione genera una tensor `1050 × 3 × 4`. Tutti i 12.600 valori sono finiti.

## Differenze nelle feature

| Alternativa − riferimento | MAE DN | MAE riflettanza | RMSE DN | Max abs DN |
|---|---:|---:|---:|---:|
| UTM30 bilinear − UTM30 nearest | 0,000 | 0,000000 | 0,000 | 0,000 |
| Lambert-93 nearest − UTM30 nearest | 6,895 | 0,000690 | 15,004 | 327,556 |
| Lambert-93 bilinear − UTM30 nearest | 6,637 | 0,000664 | 13,790 | 216,165 |
| Lambert-93 bilinear − Lambert-93 nearest | 4,798 | 0,000480 | 11,124 | 261,736 |

Il controllo nativo nearest/bilinear è identico bit per bit perché la griglia di output coincide con quella di sorgente. Le differenze non nulle in Lambert-93 confermano che Lane B modifica realmente gli input del classificatore.

## Random Forest esplorativa

Configurazione: 300 alberi, `max_features=sqrt`, `class_weight=balanced_subsample`, dieci semi fissi, split stratificato 70/30 identico tra condizioni, `n_jobs=1`.

| Condizione | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 | Kappa |
|---|---:|---:|---:|---:|---:|
| UTM30 nearest | 0,6498 | 0,5081 | 0,5151 | 0,6422 | 0,4246 |
| UTM30 bilinear | 0,6498 | 0,5081 | 0,5151 | 0,6422 | 0,4246 |
| Lambert-93 nearest | 0,6479 | 0,4969 | 0,4929 | 0,6392 | 0,4209 |
| Lambert-93 bilinear | 0,6498 | 0,4990 | 0,5012 | 0,6419 | 0,4241 |

Rispetto a UTM30 nearest:

- Lambert-93 nearest: Δ accuracy −0,0019; Δ macro F1 −0,0222; disaccordo predizioni medio 7,87%.
- Lambert-93 bilinear: Δ accuracy 0,0000; Δ macro F1 −0,0139; disaccordo predizioni medio 7,59%.
- UTM30 bilinear: tutte le differenze e il disaccordo sono esattamente zero.

Gli intervalli bootstrap al 95% della media sui dieci effetti appaiati includono zero per tutte le metriche. Il pilot mostra un effetto misurabile sulle feature e sulle singole predizioni, ma non un vantaggio o peggioramento medio stabile delle metriche.

## Artefatti principali

- `outputs/lane_b_pilot/LANE_B_PILOT_REPORT.json`: condizioni, griglie e confronti feature completi.
- `outputs/lane_b_pilot/LANE_B_CLASSIFIER_REPORT.json`: metriche per seme, medie, delta appaiati e intervalli bootstrap.
- `outputs/lane_b_pilot/features_*.npz`: quattro tensor con ID ordinati.
- `data/lane_b_pilot/prepared/belle_ile_2017_l2a_parcels.gpkg`: geometrie e label abbinate.
- `src/run_lane_b_pilot.py` e `src/evaluate_lane_b_classifier.py`: rerun riproducibile.

## Limiti e prossimo passo

Il pilot usa solo tre date e quattro bande, nessuna maschera nuvole esplicita, split casuali interni alla stessa isola e classi rare. Non sostituisce il benchmark SITS completo né recupera modelli, split o log storici. Il passo successivo è un rerun 2017 completo con più date/bande, maschera SCL, split spaziali, metriche per classe e ambiente esterno bloccato.
