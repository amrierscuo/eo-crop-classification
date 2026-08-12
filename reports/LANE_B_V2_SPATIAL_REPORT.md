# Lane B v2 — serie 2017 cloud-masked e cross-validation spaziale

## Esito

Lane B v2 è completata. Estende il pilot v1 da 3 a 12 date, applica una maschera Sentinel-2 SCL prima della riproiezione e sostituisce gli split casuali con una cross-validation a blocchi spaziali.

Il risultato resta un esperimento controllato nuovo, non la ricostruzione del benchmark storico.

## Selezione e preprocessing

- Catalogo: Sentinel-2 L2A, Planetary Computer STAC.
- Intervallo: tutto il 2017.
- Filtro: copertura di tutti i 1.342 punti rappresentativi delle geometrie Belle-Île e cloud cover di tile inferiore al 20%.
- Scene selezionate: 12, dal 2 aprile all'8 dicembre 2017.
- Bande: B02, B03, B04 e B08 a 10 m.
- Maschera: SCL 4/5/6/7 mantenute; SCL 0/1/2/3/8/9/10/11 trasformate in nodata=0.
- Radiometria: digital number L2A non scalati; fattore di scala `1e-4`.
- Griglia sorgente: EPSG:32630, 1.468 × 1.109 pixel, origine allineata a 10 m.

| Data | Cloud tile | Pixel validi nel bbox | Parcelle osservate UTM30 |
|---|---:|---:|---:|
| 2017-04-02 | 14,518% | 99,08% | 1.050 |
| 2017-04-12 | 0,415% | 99,46% | 1.050 |
| 2017-04-22 | 15,489% | 98,94% | 1.050 |
| 2017-07-16 | 4,410% | 99,52% | 1.050 |
| 2017-08-05 | 15,425% | 95,53% | 1.045 |
| 2017-09-14 | 7,336% | 94,36% | 1.042 |
| 2017-10-04 | 11,359% | 70,82% | 1.050 |
| 2017-10-14 | 0,028% | 98,91% | 1.050 |
| 2017-11-08 | 3,019% | 95,82% | 1.043 |
| 2017-11-13 | 0,144% | 98,06% | 1.050 |
| 2017-11-28 | 9,599% | 90,13% | 1.022 |
| 2017-12-08 | 19,620% | 50,39% | 732 |

Il tensore per condizione ha forma `1050 × 12 × 4`. Nel riferimento UTM30 sono osservate 12.234 combinazioni parcella-data su 12.600 (97,10%); 695 parcelle sono complete su tutte le date. Le celle mancanti non vengono riempite prima del salvataggio.

## Condizioni raster

| Condizione | CRS | Kernel | Risoluzione | Aggregazione |
|---|---|---|---:|---|
| `utm30_nearest` | EPSG:32630 | nearest | 10 m | media pixel-center |
| `utm30_bilinear` | EPSG:32630 | bilinear | 10 m | media pixel-center |
| `lambert93_nearest` | EPSG:2154 | nearest | 10 m | media pixel-center |
| `lambert93_bilinear` | EPSG:2154 | bilinear | 10 m | media pixel-center |

## Differenze nelle feature

| Alternativa − riferimento | MAE DN | MAE riflettanza | RMSE DN | Valori appaiati |
|---|---:|---:|---:|---:|
| UTM30 bilinear − UTM30 nearest | 0,000 | 0,000000 | 0,000 | 48.936 |
| Lambert-93 nearest − UTM30 nearest | 7,320 | 0,000732 | 16,772 | 48.920 |
| Lambert-93 bilinear − UTM30 nearest | 6,902 | 0,000690 | 15,498 | 48.920 |
| Lambert-93 bilinear − Lambert-93 nearest | 5,138 | 0,000514 | 12,362 | 48.948 |

Il controllo nativo nearest/bilinear resta identico bit per bit anche con maschera e 12 date. Il cambio di CRS modifica sia i valori sia, marginalmente, la disponibilità ai bordi delle maschere: 16 valori sono finiti solo nel riferimento e 28 solo nell'alternativa.

## Protocollo spaziale

- 2 km di lato per blocco, costruiti sui centroidi in EPSG:2154 e ancorati all'origine del CRS.
- 29 gruppi spaziali.
- 5 fold stratificati per gruppi × 5 semi: 25 partizioni.
- Ogni parcella riceve una predizione out-of-fold per seme.
- Nessun gruppo compare contemporaneamente in train e test.
- Imputazione mediante mediana per feature stimata esclusivamente sul fold di training.
- Random Forest: 250 alberi, `max_features=sqrt`, `class_weight=balanced_subsample`, `n_jobs=1`.
- Valutate 1.044 parcelle e cinque classi. Colza (4 parcelle) e frutteti (2) sono esclusi dalla valutazione perché sotto la soglia minima di 10, ma restano nelle tensor archiviate.

## Metriche spaziali

Medie sui cinque set completi di predizioni out-of-fold:

| Condizione | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 | Kappa |
|---|---:|---:|---:|---:|---:|
| UTM30 nearest | 0,6565 | 0,6020 | 0,6117 | 0,6487 | 0,4330 |
| UTM30 bilinear | 0,6565 | 0,6020 | 0,6117 | 0,6487 | 0,4330 |
| Lambert-93 nearest | 0,6496 | 0,5895 | 0,5945 | 0,6411 | 0,4217 |
| Lambert-93 bilinear | 0,6552 | 0,5919 | 0,5955 | 0,6459 | 0,4304 |

Delta medi rispetto a UTM30 nearest:

| Alternativa | Δ accuracy | Δ balanced accuracy | Δ macro F1 | Disaccordo predizioni |
|---|---:|---:|---:|---:|
| UTM30 bilinear | 0,0000 | 0,0000 | 0,0000 | 0,00% |
| Lambert-93 nearest | −0,0069 | −0,0126 | −0,0172 | 9,18% |
| Lambert-93 bilinear | −0,0013 | −0,0101 | −0,0162 | 9,21% |

Intervalli bootstrap descrittivi al 95% della media sui cinque effetti per seme:

- Lambert-93 nearest: accuracy `[−0,0146; 0,0008]`, balanced accuracy `[−0,0171; −0,0062]`, macro F1 `[−0,0244; −0,0087]`.
- Lambert-93 bilinear: accuracy `[−0,0056; 0,0025]`, balanced accuracy `[−0,0164; −0,0038]`, macro F1 `[−0,0275; −0,0049]`.

Per balanced accuracy e macro F1 gli intervalli non includono zero in questo protocollo. L'accuracy e le metriche pesate, invece, non mostrano una separazione stabile.

## Prestazioni per classe del riferimento UTM30

| Classe | Parcelle | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Barley | 41 | 0,8107 | 0,7512 | 0,7797 |
| Wheat | 20 | 0,4667 | 0,0600 | 0,1059 |
| Corn | 82 | 0,9143 | 0,9366 | 0,9253 |
| Permanent meadows | 489 | 0,6547 | 0,7342 | 0,6921 |
| Temporary meadows | 412 | 0,5858 | 0,5282 | 0,5555 |

La classe wheat rimane troppo piccola e spazialmente difficile; macro-F1 va quindi letta insieme alle metriche per classe.

## Interpretazione

La v2 rafforza tre conclusioni limitate:

1. Lane A rimane un'identità quando le feature non cambiano.
2. Una riproiezione reale modifica feature e predizioni anche con la stessa risoluzione nominale.
3. In questo dataset, griglia e kernel nativi producono balanced accuracy e macro-F1 leggermente superiori alle alternative Lambert-93, ma il risultato non dimostra che UTM sia universalmente migliore.

Fenologia incompleta prima di aprile, una sola isola, sole quattro bande, class imbalance, imputazione e dipendenza dal disegno dei blocchi restano limiti sostanziali.

## Artefatti

- `data/lane_b_v2/source/sentinel2_l2a_masked/SOURCE_MANIFEST.json`
- `outputs/lane_b_v2/LANE_B_V2_FEATURE_REPORT.json`
- `outputs/lane_b_v2/LANE_B_V2_SPATIAL_CV_REPORT.json`
- `outputs/lane_b_v2/features_*.npz`
- `src/fetch_lane_b_v2_timeseries.py`
- `src/run_lane_b_v2.py`
- `src/evaluate_lane_b_spatial_cv.py`
