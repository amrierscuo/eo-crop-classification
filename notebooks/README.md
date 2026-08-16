# Research notebooks

Il progetto segue la sequenza 3 → 2 → 1: CRS/resampling, segmentazione dei confini e infine
impatto congiunto sulla crop classification. Per ogni direzione vengono pubblicate le versioni
`UNRUN` e `RUNNED`.

## 01 · integrazione per la crop classification

- `01_Integrated_Crop_Classification_UNRUN.ipynb`: sorgente unica e riproducibile per geometrie,
  griglie, viste S1/S2, RF, TempCNN e bootstrap paired.
- `01_Integrated_Crop_Classification_RUNNED.ipynb`: esecuzione verificata e network-free che legge
  gli artefatti congelati e incorpora tabelle e figure finali.
- `build_direction1_notebook.py`: generatore deterministico dell'UNRUN.

La modalità predefinita verifica hash e risultati senza ripetere i 180 fit. Per rieseguire
l'intera sequenza con salvataggi intermedi usare `CROP_DIRECTION1_RUN_LONG=1`; il download dell'archivio
PASTIS-R richiede separatamente `CROP_DIRECTION1_ALLOW_DOWNLOAD=1`.

Il notebook include anche il gate esterno diretto su Belle-Île. Il gate è fallito con una sola
parcella comune alle tre segmentazioni, perciò il notebook riporta il risultato ma non calcola una
crop classification esterna su un supporto insufficiente.

```powershell
python -m nbconvert --to notebook --execute `
  01_Integrated_Crop_Classification_UNRUN.ipynb `
  --output 01_Integrated_Crop_Classification_RUNNED.ipynb `
  --ExecutePreprocessor.timeout=3600
```

## 02 · U-Net/CNN e confini dei campi in Rwanda

- `02_Rwanda_Field_Boundary_UNet_CNN_UNRUN.ipynb`: sorgente pulita e validata.
- `02_Rwanda_Field_Boundary_UNet_CNN_RUNNED.ipynb`: profilo completo eseguito su GPU.
- `build_direction2_notebook.py`: generatore deterministico dell'UNRUN.

Il notebook scarica dati e checkpoint soltanto con `CROP_DIRECTION2_ALLOW_DOWNLOAD=1`. Il profilo
`full` riusa i checkpoint validati, mentre `CROP_DIRECTION2_FORCE_RERUN=1` forza il fit. Il profilo
`smoke` è esclusivamente diagnostico.

```powershell
$env:CROP_DIRECTION2_PROFILE = "full"
$env:CROP_DIRECTION2_ALLOW_DOWNLOAD = "0"
python -m nbconvert --to notebook --execute `
  02_Rwanda_Field_Boundary_UNet_CNN_UNRUN.ipynb `
  --output 02_Rwanda_Field_Boundary_UNet_CNN_RUNNED.ipynb `
  --ExecutePreprocessor.timeout=7200
```

Gli output separano teacher FTW, fusione a una data e fusione a due date. Ogni condizione esporta
probabilità, semantica, instance core e poligoni; il contratto portabile per la direzione 1 è
`notebook_outputs/02_direction/full/DIRECTION1_INPUT_CONTRACT.json`.

## 03 · CRS, resampling e crop classification

- `03_CRS_Reprojection_Crop_Classification_UNRUN.ipynb`: sorgente pulita.
- `03_CRS_Reprojection_Crop_Classification_RUNNED.ipynb`: profilo completo verificato.
- `build_direction3_notebook.py`: generatore deterministico dell'UNRUN.

```powershell
$env:CROP_DIRECTION3_PROFILE = "full"
jupyter nbconvert --to notebook --execute `
  03_CRS_Reprojection_Crop_Classification_UNRUN.ipynb `
  --output 03_CRS_Reprojection_Crop_Classification_RUNNED.ipynb `
  --ExecutePreprocessor.timeout=3600
```

Il profilo `verify` controlla integrità, report, figure ed export senza rifare i fit. Gli artefatti
includono CSV, LaTeX, PNG/SVG, HTML Plotly self-contained, GeoJSON WGS84 e record JSON con hash.
