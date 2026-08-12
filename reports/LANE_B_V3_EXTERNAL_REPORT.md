# Lane B v3 — bande estese, sensitivity spaziale e replica FRH04

## Esito

I tre step pianificati sono completati:

1. sensitivity dei blocchi a 1, 2 e 5 km;
2. stack Sentinel-2 L2A esteso a dieci bande e split congelati;
3. replica spaziale su un sottoinsieme mainland di FRH04 2017.

Il controllo sulla griglia nativa `utm30_nearest`/`utm30_bilinear` è identico bit per bit in ogni run. Gli effetti classificativi del passaggio a Lambert-93 sono piccoli e dipendono da band set, scala dei blocchi, regione e kernel. Non emerge una graduatoria universale dei CRS.

## 1. Sensitivity della v2 a quattro bande

Le tensor v2 `1050 × 12 × 4` sono state rivalutate usando registri immutabili degli split. I registri contengono hash di ID, label, gruppi e geometrie.

| Blocco | Gruppi | Macro-F1 UTM30 | Lambert nearest | Δ | Lambert bilinear | Δ |
|---:|---:|---:|---:|---:|---:|---:|
| 1 km | 97 | 0,5936 | 0,6128 | +0,0193 | 0,6080 | +0,0144 |
| 2 km | 29 | 0,6117 | 0,5945 | −0,0172 | 0,5955 | −0,0162 |
| 5 km | 11 | 0,5524 | 0,5459 | −0,0065 | 0,5430 | −0,0094 |

Il segno cambia a 1 km. La precedente conclusione limitata a 2 km non è quindi robusta alla dimensione dei blocchi.

## 2. Belle-Île v3 a dieci bande

### Dati e feature

- Stesse 1.050 parcelle e stessi 12 item STAC della v2.
- Bande: `B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12`.
- Bande native 10 m: nearest sulla griglia UTM30 a 10 m.
- Bande native 20 m: bilinear verso 10 m.
- SCL: nearest; classi valide 4, 5, 6 e 7.
- Tensor per condizione: `1050 × 12 × 10`.
- Coppie parcella-data osservate: 12.234/12.600; parcelle complete: 695.

| Confronto feature | MAE DN | MAE riflettanza | RMSE DN |
|---|---:|---:|---:|
| UTM30 bilinear − UTM30 nearest | 0,000 | 0,000000 | 0,000 |
| Lambert nearest − UTM30 nearest | 7,688 | 0,000769 | 15,479 |
| Lambert bilinear − UTM30 nearest | 6,858 | 0,000686 | 13,752 |
| Lambert bilinear − Lambert nearest | 5,243 | 0,000524 | 10,964 |

### Cross-validation spaziale

| Blocco | Condizione | Accuracy | Balanced accuracy | Macro-F1 | Disaccordo vs UTM |
|---:|---|---:|---:|---:|---:|
| 1 km | UTM30 | 0,6667 | 0,6179 | 0,6357 | 0,00% |
| 1 km | Lambert nearest | 0,6667 | 0,6136 | 0,6349 | 8,07% |
| 1 km | Lambert bilinear | 0,6676 | 0,6089 | 0,6274 | 7,85% |
| 2 km | UTM30 | 0,6454 | 0,6055 | 0,6224 | 0,00% |
| 2 km | Lambert nearest | 0,6452 | 0,6059 | 0,6214 | 8,08% |
| 2 km | Lambert bilinear | 0,6446 | 0,6038 | 0,6193 | 7,30% |
| 5 km | UTM30 | 0,5952 | 0,5345 | 0,5529 | 0,00% |
| 5 km | Lambert nearest | 0,5925 | 0,5347 | 0,5523 | 8,05% |
| 5 km | Lambert bilinear | 0,5927 | 0,5406 | 0,5604 | 7,62% |

Intervalli bootstrap descrittivi al 95% del delta di macro-F1 sui cinque semi:

| Blocco | Lambert nearest | Lambert bilinear |
|---:|---:|---:|
| 1 km | −0,0008 [−0,0214; 0,0164] | −0,0083 [−0,0141; −0,0023] |
| 2 km | −0,0010 [−0,0100; 0,0077] | −0,0031 [−0,0095; 0,0026] |
| 5 km | −0,0006 [−0,0160; 0,0124] | +0,0075 [−0,0044; 0,0229] |

Con le bande estese, cinque confronti su sei includono zero. L'eccezione è Lambert bilinear a 1 km.

## 3. Replica esterna FRH04 mainland

### Selezione delle parcelle

Le fonti ufficiali sono la geometria FRH04 2017, l'indice L2A e `classmapping.csv` pubblicati dal progetto BreizhCrops. Per mantenere gestibile l'estensione raster è stata scelta deterministicamente la cella assoluta `(17,453)` di una griglia da 15 km in EPSG:2154.

- Parcelle iniziali nella cella: 1.185.
- Una geometria ufficiale con `nested shells` riparata mediante `make_valid`; nessuna geometria invalida dopo la riparazione.
- Due ID sul bordo di un secondo tile esclusi dall'intersezione comune delle footprint: `6058219`, `6058221`.
- Parcelle finali: 1.183.
- Classi con almeno dieci parcelle: barley 104, wheat 279, rapeseed 32, corn 288, permanent meadows 127, temporary meadows 352.
- Orchards: tre parcelle, escluse soltanto dalle metriche.

### Selezione delle scene

Le finestre rigide iniziali producevano due scene quasi interamente mascherate. Tutte le acquisizioni 2017 con copertura del tile dominante sono state quindi valutate tramite SCL nell'AOI. Una assegnazione monotona a costo minimo ha bilanciato qualità locale e distanza dalle 12 date target Belle-Île.

- Scansioni candidate SCL valutate: 80 (su 200 item STAC restituiti; le altre footprint non raggiungevano la copertura richiesta).
- Scene selezionate: 12, dal 13 marzo al 28 dicembre 2017.
- Frazione SCL valida media nel bbox: 90,34%; minimo: 53,31%.
- Scostamento massimo dalla data target: 27 giorni.
- Coppie parcella-data osservate nella tensor UTM: 13.425/14.196; parcelle complete: 473.

La selezione esterna non è quindi un confronto a date identiche: è una replica spaziale con target fenologici approssimati e qualità locale esplicitamente ottimizzata.

### Feature e classificazione

Il cambio UTM30 → Lambert nearest produce MAE 9,542 DN (riflettanza 0,000954) e RMSE 29,299 DN. Il controllo nativo rimane esattamente zero.

| Blocco | Gruppi | Condizione | Accuracy | Balanced accuracy | Macro-F1 | Disaccordo |
|---:|---:|---|---:|---:|---:|---:|
| 1 km | 89 | UTM30 | 0,8442 | 0,7812 | 0,8003 | 0,00% |
| 1 km | 89 | Lambert nearest | 0,8402 | 0,7784 | 0,7969 | 3,42% |
| 1 km | 89 | Lambert bilinear | 0,8412 | 0,7803 | 0,7985 | 2,78% |
| 2 km | 31 | UTM30 | 0,8407 | 0,7650 | 0,7869 | 0,00% |
| 2 km | 31 | Lambert nearest | 0,8373 | 0,7650 | 0,7869 | 2,92% |
| 2 km | 31 | Lambert bilinear | 0,8376 | 0,7631 | 0,7857 | 2,92% |
| 5 km | 7 | UTM30 | 0,8420 | 0,7721 | 0,7918 | 0,00% |
| 5 km | 7 | Lambert nearest | 0,8361 | 0,7665 | 0,7860 | 3,29% |
| 5 km | 7 | Lambert bilinear | 0,8381 | 0,7691 | 0,7893 | 2,83% |

Delta macro-F1 con intervalli descrittivi al 95%:

| Blocco | Lambert nearest | Lambert bilinear |
|---:|---:|---:|
| 1 km | −0,0034 [−0,0104; 0,0025] | −0,0018 [−0,0096; 0,0059] |
| 2 km | −0,0000 [−0,0030; 0,0030] | −0,0012 [−0,0045; 0,0020] |
| 5 km | −0,0059 [−0,0103; −0,0014] | −0,0025 [−0,0055; −0,0005] |

Solo a 5 km entrambi gli intervalli di macro-F1 restano sotto zero. Con appena sette gruppi, questo risultato va interpretato come evidenza locale e non come inferenza generale.

## Conclusione integrata

- La riproiezione modifica sempre le feature e una quota delle predizioni.
- Un grid-aligned identity control può restare esatto anche con dieci bande.
- Il segno e la grandezza dell'effetto classificativo non sono proprietà del solo codice EPSG.
- A Belle-Île l'effetto cambia con band set, blocco e kernel.
- Nella replica mainland UTM30 mostra un vantaggio piccolo e più coerente, ma statisticamente separato sul macro-F1 soltanto a 5 km.
- Le differenze regionali di accuratezza assoluta non misurano transfer: cambiano classi, fenologia, disponibilità e difficoltà del campione.

## Artefatti principali

- `outputs/lane_b_v3/block_sensitivity/LANE_B_BLOCK_SENSITIVITY_REPORT.json`
- `outputs/lane_b_v3/extended_bands/features/LANE_B_FEATURE_REPORT.json`
- `outputs/lane_b_v3/extended_bands/spatial_cv/LANE_B_PROTOCOL_REPORT.json`
- `data/lane_b_external/source/selected_items/*SCL*`
- `outputs/lane_b_external/frh04_mainland_cell_17_453_2017/features/LANE_B_FEATURE_REPORT.json`
- `outputs/lane_b_external/frh04_mainland_cell_17_453_2017/spatial_cv/LANE_B_PROTOCOL_REPORT.json`
