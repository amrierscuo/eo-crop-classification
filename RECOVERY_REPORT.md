# Rapporto di recupero locale

## Materiale utile trovato

| Artefatto | Esito |
|---|---|
| ZIP Beyond Coordinates in Download | Sorgente canonica: la cronologia Chrome conferma il download diretto dal progetto Overleaf 68977e11eecd06d415e6dfaf. |
| ZIP Paper Q&A | Sorgente del documento di revisione, non del paper. |
| Beyond Coordinates PDF | Prima esportazione, 6 pagine. |
| DraftBeyond PDF | Esportazione manoscritta più avanzata, 8 pagine; duplicato identico in StreetView_exports. |
| PaperQ_A PDF | Revisione successiva, 13 pagine. |
| quick.py | Prototipo iniziale, 2.5 KB. |
| Script 01–09 | Recuperati da Notion in sola lettura, salvati e verificati sintatticamente. |

## Verifiche senza ritrovamenti aggiuntivi

- I vecchi percorsi Desktop/BreizhCrops, breizhcrops_dataset, data e logs non esistono più.
- Il Cestino non contiene nomi collegati a BreizhCrops, crop mapping, reprojection o paper.
- Non risultano VM VirtualBox o file VDI, VHD, VMDK e VBOX nelle posizioni utente standard.
- Gli ambienti Conda presenti sono base, mlsantagilla e mlsantagilla_stable; nessuno contiene breizhcrops, geopandas o rasterio.
- I dischi D: ed E: non hanno restituito contenuti utili.
- La cronologia comandi non contiene una pipeline recuperabile.
- Gli export chat e le sessioni Codex locali non contengono una seconda copia del progetto.
- WSL non è enumerabile per un diniego del servizio Windows; non sono emersi altri indizi di una distribuzione usata dal progetto.

## Cronologia ricostruita

1. Prototipo di traslazione geometrica con quick.py.
2. Espansione negli script 01–09 e bozza Beyond Coordinates.
3. Revisione DraftBeyond con appendice teorica e tabelle benchmark.
4. PaperQ_A con richiesta di separare Lane A e Lane B, migliorare valutazione, terminologia e stile.
5. Arresto prima del vero rerun raster e prima dell'archiviazione di dati, modelli e log.

## Diagnosi tecnica

- Gli script 01–03 lavorano in EPSG:3857, in contrasto con EPSG:32630→32632 dichiarato nel paper.
- Gli array X_original e X_synthetic sono salvati dallo stesso oggetto X normalizzato; Lane A è quindi identica per costruzione.
- Lo script 09 calcola una GeoDataFrame trasformata ma non la usa nel modello. Tutti gli scenari classificano lo stesso X con lo stesso split e seme.
- Il fine-tuning storico addestra un nuovo Random Forest su un sottoinsieme sintetico; non è fine-tuning del modello sorgente nel senso usuale.
- La disuguaglianza che impone un gap non negativo dopo resampling è falsa in generale.
- Le tabelle FRH04 non sono verificabili senza output, checkpoint e ambiente.

## Pulizia eseguita

Nessun originale è stato cancellato. La pulizia consiste in:

- separazione tra materiale legacy e codice corretto;
- sorgente Overleaf originale preservata con hash;
- nuova bozza senza risultati non verificabili;
- nuova Lane A in UTM 32N;
- nuova Lane B con griglia e kernel espliciti;
- test automatici;
- bibliografia aggiornata;
- manifest SHA-256 della consegna.

## Rerun Lane B v1 e v2 aggiunto

La ricerca locale estesa non ha trovato raster storici, GeoTIFF/JP2/SAFE o archivi che li contenessero. Per concludere la parte risolvibile è stato quindi costruito un primo pilot e poi un rerun esteso da fonti ufficiali:

- geometrie e indice Belle-Île 2017 L2A dal bucket indicato dal repository BreizhCrops;
- 12 item Sentinel-2 L2A a copertura completa delle 1.050 parcelle, ritagliati tramite Planetary Computer tra il 2 aprile e l'8 dicembre 2017;
- bande B02/B03/B04/B08 e SCL a 10 m; le classi SCL 4--7 sono mantenute e le altre convertite in nodata;
- quattro condizioni: EPSG:32630 ed EPSG:2154 × nearest e bilinear;
- feature tensor appaiate `1050 × 12 × 4`, con 12.234 coppie parcella-data osservate su 12.600 nel riferimento;
- validazione spaziale StratifiedGroupKFold su 29 blocchi da 2 km, cinque fold e cinque semi, con imputazione mediana stimata soltanto sul training fold.

Il controllo UTM30 nearest/bilinear è identico bit per bit. Lambert-93 modifica le feature e circa il 9,2% delle predizioni out-of-fold. Le medie di macro-F1 sono 0,6117 per UTM30 e 0,5945--0,5955 per Lambert-93; gli intervalli descrittivi sull'accuracy includono zero, mentre quelli su balanced accuracy e macro-F1 sono negativi in questo protocollo. Questo conclude il rerun controllato senza attribuirgli i risultati storici mancanti o generalizzarlo oltre l'isola, le date e le bande valutate.

## Estensione v3 e replica esterna

Il risultato v2 a 2 km è stato sottoposto ai controlli pianificati:

- registri immutabili per blocchi da 1, 2 e 5 km;
- sensitivity della v2 a quattro bande sulle tre scale;
- riacquisizione delle stesse dodici scene Belle-Île con dieci bande, incluse red-edge e SWIR;
- quattro tensor v3 `1050 × 12 × 10` e valutazione sugli split congelati;
- replica su una cella mainland FRH04 2017 con 1.183 parcelle, dodici scene selezionate mediante qualità SCL locale e lo stesso protocollo a dieci bande.

La sensitivity a quattro bande cambia segno: a 1 km Lambert-93 ottiene macro-F1 maggiore del riferimento, mentre a 2 e 5 km è minore. Nella v3 Belle-Île gli effetti sono più piccoli e cinque intervalli descrittivi su sei includono zero. Nella replica mainland UTM30 mostra un vantaggio piccolo e più coerente, ma entrambi gli intervalli di macro-F1 rimangono sotto zero soltanto a 5 km, con appena sette gruppi.

Il recupero è quindi concluso per i task risolvibili. La conclusione difendibile non è che un CRS vinca sempre, ma che la riproiezione altera realmente gli input e che il suo effetto modellistico va stimato insieme a griglia, kernel, bande, regione e schema di validazione. Il benchmark storico rimane non ricostruibile senza i suoi dati e log originali.
