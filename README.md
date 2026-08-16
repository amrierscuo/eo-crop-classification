# EO crop classification — progetto recuperato e riproducibile

[Risultati interattivi](https://amrierscuo.github.io/eo-crop-classification/) ·
[Repository](https://github.com/amrierscuo/eo-crop-classification)

Questa cartella ricostruisce il vecchio lavoro su BreizhCrops senza alterare gli originali trovati in Download, Notion e negli ZIP. Il risultato non ripristina i benchmark storici non verificabili: li sostituisce con una sequenza di calcolo controllata, dati tracciati e nuovi esperimenti riproducibili.

## Esito

- **Lane A** è risolta come controllo d'identità: se cambiano soltanto le geometrie e il modello non usa coordinate, feature, predizioni e metriche devono restare identiche.
- **Lane B v2** usa 1.050 parcelle Belle-Île, 12 date Sentinel-2 L2A, quattro bande e quattro condizioni CRS/kernel.
- La sensitivity v2 a **1, 2 e 5 km** mostra che il segno del delta macro-F1 cambia con la scala: il vantaggio UTM osservato a 2 km non è robusto alla dimensione dei blocchi.
- **Lane B v3** estende le stesse date a dieci bande, usa registri degli split congelati e ripete la valutazione a 1/2/5 km.
- La **replica esterna** usa 1.183 parcelle di un sottoinsieme mainland FRH04 2017, dodici scene selezionate con qualità SCL locale e lo stesso protocollo a dieci bande.
- Il controllo sulla griglia nativa è bit-identico in tutti i run. La riproiezione cambia invece feature e predizioni, ma segno e grandezza dell'effetto classificativo dipendono da regione, bande, blocchi e kernel: non emerge una graduatoria universale dei CRS.

Il resoconto numerico completo è in `reports/LANE_B_V3_EXTERNAL_REPORT.md`.

## Direzione 2 · segmentazione dei confini in Rwanda

La seconda direzione è ora eseguibile end-to-end con i 70 chip pubblici Fields of the World
Rwanda e il checkpoint FTW CC-BY. Il protocollo non tratta i pixel non annotati come sfondo:
nel dataset Rwanda il 75,38% dei pixel è `ignore` e non esistono pixel di sfondo supervisionati.
Per questo il modello locale impara soltanto **confine contro non-confine** sui pixel validi;
la separazione campo/sfondo arriva dal teacher FTW e le probabilità vengono fuse prima della
polygonizzazione.

Sul test congelato di sette tile, il boundary F1 con tolleranza di un pixel passa da 0,6461
del teacher a 0,7114 con il refiner a una data e 0,6965 con quello a due date. L'object-core F1
passa da 0,1608 a 0,3076 e 0,3293. Gli intervalli bootstrap per tile si sovrappongono: i risultati
supportano l'utilità del raffinamento locale, ma non una superiorità generale di una o due date.
Il resoconto completo è in `reports/DIRECTION2_FULL_REPORT.md`.

## Risultati integrati

Macro-F1 media, con UTM30 nearest come riferimento:

| Dataset | Bande | Blocco | UTM30 | Lambert nearest | Lambert bilinear |
|---|---:|---:|---:|---:|---:|
| Belle-Île v2 | 4 | 1 km | 0,5936 | 0,6128 | 0,6080 |
| Belle-Île v2 | 4 | 2 km | 0,6117 | 0,5945 | 0,5955 |
| Belle-Île v2 | 4 | 5 km | 0,5524 | 0,5459 | 0,5430 |
| Belle-Île v3 | 10 | 1 km | 0,6357 | 0,6349 | 0,6274 |
| Belle-Île v3 | 10 | 2 km | 0,6224 | 0,6214 | 0,6193 |
| Belle-Île v3 | 10 | 5 km | 0,5529 | 0,5523 | 0,5604 |
| FRH04 mainland | 10 | 1 km | 0,8003 | 0,7969 | 0,7985 |
| FRH04 mainland | 10 | 2 km | 0,7869 | 0,7869 | 0,7857 |
| FRH04 mainland | 10 | 5 km | 0,7918 | 0,7860 | 0,7893 |

Nella v3 Belle-Île cinque intervalli descrittivi su sei del delta macro-F1 includono zero. Nella replica mainland entrambi gli intervalli restano sotto zero soltanto a 5 km, dove però sono disponibili appena sette gruppi spaziali. Sono evidenze locali, non una legge sulla scelta del CRS.

## Struttura essenziale

- `manuscript/main.tex`: manoscritto metodologico aggiornato ai risultati v3 ed esterni.
- `output/pdf/Crop_Reprojection_Manuscript.pdf`: PDF compilato e verificato visivamente.
- `notebooks/03_CRS_Reprojection_Crop_Classification_UNRUN.ipynb`: notebook sorgente della direzione 3.
- `notebooks/03_CRS_Reprojection_Crop_Classification_RUNNED.ipynb`: esecuzione pubblicabile e verificata.
- `notebooks/02_Rwanda_Field_Boundary_UNet_CNN_UNRUN.ipynb`: notebook sorgente della direzione 2, senza output.
- `notebooks/02_Rwanda_Field_Boundary_UNet_CNN_RUNNED.ipynb`: run completo verificato, con tabelle e figure incorporate.
- `notebook_outputs/02_direction/`: audit, checkpoint isolati, metriche, GeoTIFF/GeoJSON e contratto per la direzione 1.
- `notebook_outputs/03_direction/`: checkpoint isolati, tabelle, figure, GeoJSON e visualizzazione HTML.
- `manuscript/main_legacy.tex`: sorgente Overleaf originale preservata.
- `manuscript/REVISION_NOTES.md` e `manuscript/LITERATURE_MAP.md`: revisione e letteratura collegata.
- `legacy/notion_scripts/`: prototipo e script 01–09 recuperati da Notion, non modificati.
- `data/lane_b_pilot/`, `data/lane_b_v2/`, `data/lane_b_v3/`: dati Belle-Île, manifest STAC e registri degli split.
- `data/lane_b_external/`: sorgenti ufficiali FRH04, sottoinsieme preparato, selezione SCL e raster esterni.
- `outputs/lane_b_pilot/`, `outputs/lane_b_v2/`, `outputs/lane_b_v3/`, `outputs/lane_b_external/`: tensor, confronti feature e valutazioni.
- `reports/LANE_B_PILOT_REPORT.md`, `reports/LANE_B_V2_SPATIAL_REPORT.md`, `reports/LANE_B_V3_EXTERNAL_REPORT.md`: rapporti progressivi.
- `configs/`: protocolli JSON eseguiti.
- `src/`: download, preparazione, selezione scene, registri, feature e valutazione.
- `tests/test_core.py`: test automatici.
- `PROVENANCE.csv`: identificatori e hash SHA-256 delle sorgenti storiche recuperate.
- `SOURCE_MANIFEST.csv`: hash SHA-256 dei file inclusi nella release pubblica.

## Direzione 1 · integrazione crop classification

La direzione 1 usa PASTIS-R come ponte comune tra istanze di parcella, classi colturali
e serie temporali Sentinel-1/Sentinel-2. Il protocollo combina il riferimento e tre
condizioni geometriche empiriche, tre condizioni di griglia, blocchi spaziali primari
da 1 e 5 km e quattro condizioni multi-view. Il primo gate neurale diretto su PASTIS100
è conservato come risultato secondario di domain transfer ed ha richiesto il fallback.

Il fallback è ora validato: 32 repliche leave-one-tile-out sui sette tile Rwanda
riproducono recall, precision, IoU, rapporto degli oggetti, boundary F1 e recall per
fascia d'area entro tutte le soglie congelate. Sui 100 patch PASTIS produce 1.147, 797
e 726 match nelle tre condizioni, con 576 parcelle comuni e dieci classi aventi almeno
dieci match. I 312 artefatti del run indipendente sono byte-identici al canonico.

Il contratto eseguibile è `configs/direction1_integrated_pastisr.json`; la motivazione,
l'audit del vecchio materiale EO e la proposta Git originaria sono in
`reports/DIRECTION1_SETUP_FROM_EO_EXPORT.md`.

Il setup locale della direzione 1 include due ambienti separati: quello moderno per il nuovo
esperimento e quello legacy per verificare senza modifiche il repository multiview recuperato.
PASTIS100 e i checkpoint ufficiali U-TAE/U-TAE+PAPs sono scaricati e verificati. Il download
PASTIS-R completo è quindi autorizzato dal protocollo, ma resta un'operazione esplicita separata.
I risultati sono in `reports/DIRECTION1_GEOMETRY_GATE_REPORT.md` e
`reports/DIRECTION1_EMPIRICAL_FALLBACK_REPORT.md`; i notebook pubblicabili sono
`notebooks/01_Integrated_Crop_Classification_UNRUN.ipynb` e
`notebooks/01_Integrated_Crop_Classification_RUNNED.ipynb`.

~~~powershell
. .\scripts\activate_direction1.ps1
python src\audit_direction1_environment.py
python src\run_direction1_viability_gate.py --profile full
python src\run_direction1_empirical_fallback.py --profile full
python src\validate_direction1_setup.py --require-smoke-data
python -m unittest discover -s tests
~~~

Download completo riprendibile (archivio e poi estrazione):

~~~powershell
python src\download_direction1_pastis_r.py --download-only
python src\download_direction1_pastis_r.py --status
python src\download_direction1_pastis_r.py --extract-only
~~~

Per rieseguire l'audit storico isolato:

~~~powershell
. .\scripts\activate_direction1_legacy.ps1
python ..\..\src\audit_direction1_legacy.py
~~~

### Aggiornamento finale Direction 1

Il run completo PASTIS-R è concluso: 13.042 parcelle comuni, 180 TempCNN, 1.878.048 predizioni
OOF e tre bootstrap paired da 2.000 repliche. La degradazione geometrica riduce il macro-F1 in
106/108 confronti; entrambe le fusioni S1+S2 superano S2-only in 72/72 confronti. Il baseline RF
resta più forte su S1 e input fusion, mentre TempCNN è migliore su S2-only.

Le tabelle e figure paper-ready sono in `notebook_outputs/01_direction/paper_tables/`; il report
è `notebook_outputs/01_direction/paper_tables/DIRECTION1_PAPER_RESULTS.md`. Il notebook unico è
pubblicato nelle versioni UNRUN/RUNNED sotto `notebooks/`.

Il tool di inferenza su nuove serie parcel-level è `src/predict_direction1_tempcnn.py`; schema,
uso e limiti sono documentati in `reports/DIRECTION1_INFERENCE_TOOL.md`. Lo smoke CPU/GPU è
verificato e non modifica gli input originali.

La verifica esterna diretta su Belle-Île è conclusa e resta separata dal risultato principale.
I tre modelli dei confini hanno riconosciuto 22, 19 e 42 delle 1.044 parcelle ammissibili; una
sola parcella è comune alle tre condizioni, contro il minimo preregistrato di 100. Il gate non
autorizza quindi una crop classification diretta su Belle-Île. Codice, soglie e risultato sono in
`src/run_direction1_belle_ile_direct_gate.py`,
`configs/direction1_belle_ile_direct_gate_v1.json` e
`reports/DIRECTION1_BELLE_ILE_DIRECT_GATE_REPORT.md`.

## Sito risultati Direction 1

La dashboard statica in `site/` pubblica i risultati verificati, i notebook
UNRUN/RUNNED, quattro figure scientifiche e una mappa ArcGIS dei 2.433 patch e
dei blocchi spaziali a 1/5 km. Gli input sono bloccati tramite SHA-256 in
`configs/direction1_site_v1.json`; la build riproducibile è in
`src/build_direction1_site.py` e il workflow GitHub Pages è in
`.github/workflows/pages.yml`.

Istruzioni complete: `reports/DIRECTION1_RESULTS_SITE.md`.

## Installazione

~~~powershell
conda env create -f environment-lane-b.yml
conda activate crop-reprojection-lane-b
~~~

Oppure:

~~~powershell
python -m pip install -r requirements.txt
~~~

Per la direzione 2 con GPU NVIDIA/CUDA 12.6:

~~~powershell
conda env create -f environment-direction2.yml
conda activate crop-direction2
python src/download_direction2_data.py
python src/download_direction2_checkpoint.py
python src/run_direction2_experiment.py --profile full
~~~

## Riproduzione

Lane A:

~~~powershell
python src/translate_parcels_utm.py --source data/belle_ile_original.geojson --output outputs/synthetic_sardinia.gpkg --id-column parcel_id --target-crs EPSG:32632 --target-lon 9.035858 --target-lat 39.385763
python src/verify_geometry_only.py --reference-x data/timeseries/X_original.npy --alternative-x data/timeseries/X_synthetic.npy --reference-y data/timeseries/y_original.npy --alternative-y data/timeseries/y_synthetic.npy --json-output reports/lane_a_identity.json
~~~

Sensitivity v2 e v3 Belle-Île:

~~~powershell
python src/run_lane_b_block_sensitivity.py --prepare-registries-only
python src/run_lane_b_block_sensitivity.py --block-size-metres 1000 2000 5000
python src/fetch_lane_b_v3_extended_bands.py --config configs/lane_b_v3_extended_bands.json
python src/run_lane_b_configured_experiment.py --config configs/lane_b_v3_protocol.json --require-existing-registries
~~~

Replica esterna FRH04:

~~~powershell
python src/download_frh04_official.py
python src/prepare_lane_b_compact_subset.py --config configs/lane_b_external_frh04_mainland_subset.json
python src/select_lane_b_scenes_by_local_scl.py --config configs/lane_b_external_frh04_mainland_scl_selection.json
python src/fetch_lane_b_v3_extended_bands.py --config configs/lane_b_external_frh04_mainland_extended_bands.json
python src/run_lane_b_configured_experiment.py --config configs/lane_b_external_frh04_mainland_protocol.json --require-existing-registries
~~~

La selezione SCL esterna è deterministica rispetto al catalogo archiviato, ma le dodici date non coincidono esattamente con Belle-Île: lo scostamento massimo è 27 giorni. I comandi dettagliati e i controlli anti-leakage sono documentati in `reports/LANE_B_NEXT_STEPS_CODE.md`.

## Pacchetto di rilascio

Il manifest e lo ZIP possono essere rigenerati in modo deterministico:

~~~powershell
python src/build_release_package.py --archive ../crop_recovered_project.zip
~~~
