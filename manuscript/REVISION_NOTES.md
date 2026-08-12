# Note di revisione

## Versione canonica

La sorgente canonica recuperata è lo ZIP scaricato direttamente dal progetto Overleaf. `main_legacy.tex` conserva il `main.tex` originale con lo stesso SHA-256. I PDF locali sono esportazioni successive; `PaperQ_A.pdf` è una revisione posteriore, non una diversa sorgente del manoscritto.

## Correzioni materiali

1. **Lane A ridimensionata.** La precedente geometry reprojection è ora synthetic coordinate translation. Con feature congelate e modello privo di coordinate, il delta nullo è un'identità.
2. **CRS allineato.** Il codice corretto usa EPSG:32632 per la traslazione metrica; gli script storici usavano EPSG:3857.
3. **Lane B separata.** Lo script storico 09 trasformava una GeoDataFrame ma allenava sempre sullo stesso array. La pipeline nuova riproietta i raster e ricalcola le feature.
4. **Rimossa la falsa proprietà di lower bound.** Il resampling può aumentare o diminuire una metrica; vengono riportati delta appaiati e incertezza.
5. **Tabelle legacy non rivendicate.** Mancano log, checkpoint, ambiente e output; i numeri storici restano soltanto nella sorgente legacy.
6. **Preprocessing esplicito.** Prodotto L2A, bande, SCL, nodata, target grid, kernel e aggregazione sono congelati nei protocolli JSON.
7. **Validazione anti-leakage.** Blocchi 1/2/5 km, fold e semi sono registrati con hash di ID, label, gruppi e geometrie; l'imputazione usa solo il training fold.
8. **Validazione esterna aggiunta.** Il protocollo a dieci bande è stato ripetuto su 1.183 parcelle mainland FRH04 2017.

## Stato editoriale

`main.tex` ora riporta tre livelli di evidenza:

- Belle-Île v2, quattro bande, sensitivity 1/2/5 km;
- Belle-Île v3, dieci bande, split congelati;
- FRH04 mainland, dieci bande, replica spaziale nello stesso anno.

Il risultato a 2 km non viene più presentato come vantaggio stabile di UTM: nella sensitivity a quattro bande il segno cambia a 1 km. Con dieci bande Belle-Île cinque intervalli descrittivi su sei includono zero. Nel campione mainland gli effetti sono piccoli; entrambi gli intervalli di macro-F1 sono negativi soltanto a 5 km, dove ci sono sette gruppi.

La bozza è quindi utilizzabile come articolo metodologico/reproducibility study, non come ricostruzione del benchmark storico né come dimostrazione di superiorità universale di un CRS. Prima di una submission restano da definire autori, affiliazioni, contributi, licenze e deposito pubblico; una vera generalizzazione temporale richiederebbe inoltre un'altra annata L2A comparabile.
