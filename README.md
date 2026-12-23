# EO crop classification

Which crop grows in a field, seen from a satellite? Three studies on real fields, and a page to try the idea.

**[A year of fields](https://amrierscuo.github.io/eo-crop-classification/live/)** · [Maps and results of the first study](https://amrierscuo.github.io/eo-crop-classification/) · [Manuscript (PDF)](output/pdf/Crop_Reprojection_Manuscript.pdf)

[![2,233 real fields coloured by the answers of the model, mistakes in red](site/live/preview.png)](https://amrierscuo.github.io/eo-crop-classification/live/)

## The page

2,233 real fields in Brittany and the 12 satellite passes of 2017. Pick a date and watch them change, or let a model learn in the browser and see where it is wrong. English and Italian, works offline: open `site/live/index.html`.

**How early can the crop be recognised?** Meadows, cereals or maize, on the mainland, with Random Forest:

| Passes used | Fields recognised |
|---|---:|
| 13 March only | 49% |
| up to 22 April | 82% |
| up to 6 July | 91% |
| up to 31 July | 94% |
| the whole year | 96% |

Always answering "meadows" gives 42%.

**Does it work elsewhere?** Only in part. Trained on the island of Belle-Île, the model recognises 84% of the mainland fields. In the other direction it gets 87%, but most fields of the island are meadows: always answering "meadows" already gives 86%.

Averages of 5 runs. A field is always judged by a model that never saw its neighbours, and never with images taken after the chosen date. One year only: another year could give different results.

## The three studies

| Question | Answer | Details |
|---|---|---|
| Do wrong field borders hurt the classification? | A little: 0.6 to 1.0 points of macro F1. Using optical and radar together matters more: 0.650, against 0.573 and 0.576 alone. | [Results](notebook_outputs/01_direction/paper_tables/DIRECTION1_PAPER_RESULTS.md) · [Notebook](notebooks/01_Integrated_Crop_Classification_RUNNED.ipynb) |
| Can a network draw the borders? | Local examples help: from 0.646 to 0.711 on Rwanda, but on 7 test images only. | [Report](reports/DIRECTION2_FULL_REPORT.md) · [Notebook](notebooks/02_Rwanda_Field_Boundary_UNet_CNN_RUNNED.ipynb) |
| Does the map grid matter? | Hardly: less than 1 point of macro F1 in every test with ten bands. | [Report](reports/LANE_B_V3_EXTERNAL_REPORT.md) · [Notebook](notebooks/03_CRS_Reprojection_Crop_Classification_RUNNED.ipynb) |

## Run it again

The page needs nothing but a browser. To rebuild its data and its results (Python and Node.js, no packages):

```
python src/build_live_page_data.py
node scripts/evaluate_live_page.js
```

Environments, commands and full tables of the three studies are in the [detailed README, in Italian](README.it.md).

## Data

- Fields and crops of Brittany: [BreizhCrops](https://github.com/dl4sits/BreizhCrops), 2017
- Satellite images: contains modified Copernicus Sentinel data 2017
- First study: PASTIS-R · Second study: Fields of the World, Rwanda
