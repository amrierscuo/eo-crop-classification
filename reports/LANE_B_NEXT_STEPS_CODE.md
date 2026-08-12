# Lane B — piano eseguito e comandi di riproduzione

## Stato

I tre punti previsti sono stati eseguiti: sensitivity 1/2/5 km, Belle-Île a dieci bande e replica esterna FRH04 mainland. I risultati sono in `LANE_B_V3_EXTERNAL_REPORT.md`; questo documento conserva la struttura operativa e i vincoli del protocollo.

## A. Sensitivity dei blocchi spaziali

`configs/lane_b_block_sensitivity.json` mantiene fissi parcelle, classi, quattro condizioni raster, semi `101, 203, 307, 409, 503`, cinque fold, soglia minima di dieci parcelle per classe e Random Forest da 250 alberi.

~~~powershell
python src/run_lane_b_block_sensitivity.py --prepare-registries-only
python src/run_lane_b_block_sensitivity.py --block-size-metres 1000 2000 5000
~~~

I registri degli split includono hash di ordine degli ID, label, gruppi e geometrie. La valutazione rifiuta registri incompatibili e non li sovrascrive silenziosamente. L'imputazione è stimata soltanto sul training fold.

## B. Belle-Île a dieci bande

`src/fetch_lane_b_v3_extended_bands.py` riusa i 12 item STAC della v2 e prepara `B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12`:

- bande native a 10 m: nearest sulla griglia sorgente;
- bande native a 20 m: bilinear verso la griglia sorgente a 10 m;
- SCL: nearest, classi valide 4–7;
- output L2A `uint16`, nodata 0 e SHA-256.

~~~powershell
python src/fetch_lane_b_v3_extended_bands.py --config configs/lane_b_v3_extended_bands.json
python src/run_lane_b_configured_experiment.py --config configs/lane_b_v3_protocol.json --require-existing-registries
~~~

Il risultato contiene quattro tensor `1050 × 12 × 10` e tre valutazioni spaziali sugli stessi registri congelati.

## C. Replica esterna FRH04 mainland

La replica usa le fonti ufficiali FRH04 2017 L2A. Una cella assoluta da 15 km in EPSG:2154 è stata scelta deterministicamente per limitare l'estensione raster. Due parcelle di bordo fuori dalla footprint comune sono escluse, lasciando 1.183 parcelle.

Le finestre temporali rigide producevano scene quasi completamente mascherate. `src/select_lane_b_scenes_by_local_scl.py` valuta quindi la qualità locale SCL e assegna dodici scene in ordine monotono alle date target. La frazione valida media è 90,34% e lo scostamento massimo è 27 giorni.

~~~powershell
python src/download_frh04_official.py
python src/prepare_lane_b_compact_subset.py --config configs/lane_b_external_frh04_mainland_subset.json
python src/select_lane_b_scenes_by_local_scl.py --config configs/lane_b_external_frh04_mainland_scl_selection.json
python src/fetch_lane_b_v3_extended_bands.py --config configs/lane_b_external_frh04_mainland_extended_bands.json
python src/run_lane_b_configured_experiment.py --config configs/lane_b_external_frh04_mainland_protocol.json --require-existing-registries
~~~

Questa è una replica spaziale nello stesso anno, non una replica cross-year né un confronto di transfer diretto tra le accuratezze assolute delle due regioni.

## Verifiche

- controllo nativo nearest/bilinear esatto in tutti i run;
- allineamento di ID e label tra le quattro condizioni;
- hash dei raster e dei registri verificati;
- assenza di group leakage nei fold;
- ordine monotono della selezione temporale SCL;
- 18 test automatici superati;
- parsing AST riuscito per 33 sorgenti Python.
