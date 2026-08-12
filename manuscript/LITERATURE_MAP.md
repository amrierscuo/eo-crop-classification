# Mappa della letteratura collegata

## Dataset e benchmark

- [BreizhCrops: A Time Series Dataset for Crop Type Mapping](https://isprs-archives.copernicus.org/articles/XLIII-B2-2020/1545/2020/) — benchmark principale, dataset e implementazioni di riferimento.
- [Sen4AgriNet](https://arxiv.org/abs/2204.00951) — benchmark Sentinel-2 multi-anno e multi-paese per classificazione e segmentazione.
- [EuroCropsML](https://arxiv.org/abs/2407.17458) — benchmark recente per few-shot crop type classification transnazionale.

## Transfer temporale e spaziale

- [Crop Mapping without Labels](https://www.mdpi.com/2072-4292/15/13/3414) — domain generalisation multi-anno e multi-regione; utile per metriche per classe e variabilità stagionale.
- [Spatial Transferability of Random Forest Models](https://www.mdpi.com/2072-4292/14/6/1493) — trasferibilità RF con Sentinel-1 e Sentinel-2 e selezione spaziale delle feature.
- [Transferability of Machine Learning Models for Crop Classification](https://www.mdpi.com/2072-4292/16/9/1493) — metodologia di test che separa fattori fenologici, temporali e spaziali.
- [On the Generalizability of Foundation Models for Crop Type Mapping](https://arxiv.org/abs/2409.09451) — valutazione geografica out-of-distribution su più continenti.

## Reprojection e resampling

- [Resiliency of land change monitoring efforts to input data resampling](https://www.frontiersin.org/journals/remote-sensing/articles/10.3389/frsen.2025.1570580/full) — evidenza empirica recente che l'effetto del resampling dipende da dati e modello; riferimento diretto per Lane B.
- John P. Snyder, *Map Projections: A Working Manual*, USGS Professional Paper 1395 — riferimento classico sulle proprietà delle proiezioni, già presente nella bibliografia.

## Lettura dei tre PDF locali

- Beyond_Coordinates_Geometry_Reprojection_and_Spectral_Temporal_Factors.pdf — prima bozza compatta.
- DraftBeyond_Coordinates_Geometry_Reprojection_and_Spectral_Temporal.pdf — bozza manoscritta più avanzata.
- PaperQ_A.pdf — revisione successiva con richieste su due lane, terminologia, tabelle e valutazione.

La letteratura supporta lo studio della trasferibilità e degli effetti di resampling, ma non trasforma Lane A in un esperimento geografico: senza feature ricalcolate, il modello riceve gli stessi input.

