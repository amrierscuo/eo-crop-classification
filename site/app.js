const formatInteger = new Intl.NumberFormat("it-IT");
const formatDelta = (value, digits = 3) => `${value >= 0 ? "+" : "−"}${Math.abs(value).toFixed(digits).replace(".", ",")}`;
const labels = {
  s1_only: "Solo radar (S1)",
  s2_only: "Solo ottico (S2)",
  s1_s2_input_fusion: "Radar + ottico · dati uniti all’ingresso",
  s1_s2_feature_fusion: "Radar + ottico · caratteristiche unite",
};

function setStat(name, value) {
  document.querySelectorAll(`[data-stat="${name}"]`).forEach((element) => { element.textContent = value; });
}

async function hydrateResults() {
  const response = await fetch("data/results.json");
  if (!response.ok) throw new Error(`Risultati non disponibili (${response.status})`);
  const payload = await response.json();
  if (payload.status !== "verified_direction1_results") throw new Error("Stato dei risultati non verificato");
  const summary = payload.summary;
  setStat("parcels", formatInteger.format(summary.study_population.common_matched_parcels));
  setStat("classes", formatInteger.format(summary.study_population.crop_classes));
  setStat("fits", formatInteger.format(summary.primary_experiment.fits));

  const viewEffects = payload.tables.view_5km_native_oracle;
  const inputFusion = viewEffects.find((row) => row.alternative_view === "s1_s2_input_fusion" && row.contrast === "alternative_vs_s2");
  const geometry = payload.tables.geometry_5km_native_fusion.find((row) => row.reference_view === "s1_s2_input_fusion" && row.alternative_geometry === "empirical_rwanda_single_date");
  setStat("fusion-delta", formatDelta(inputFusion.point_delta));
  setStat("geometry-delta", formatDelta(geometry.point_delta));
  setStat("estimator-s2", formatDelta(summary.estimator.tempcnn_minus_rf_mean_s2));
  setStat("spatial-5km", formatDelta(summary.spatial_split.spatial_5000m.mean_delta_vs_official, 4));

  const rows = payload.tables.primary_5km_native_scores
    .filter((row) => row.geometry_condition === "oracle_reference_instances")
    .sort((a, b) => b.macro_f1 - a.macro_f1);
  const body = document.getElementById("primary-score-body");
  body.replaceChildren(...rows.map((row, index) => {
    const tr = document.createElement("tr");
    if (index === 0) tr.className = "best";
    tr.innerHTML = `<td>${labels[row.view] ?? row.view}</td><td>${row.macro_f1.toFixed(3)}</td><td>${row.balanced_accuracy.toFixed(3)}</td>`;
    return tr;
  }));
  document.getElementById("data-status").textContent = "Analisi completata · risultati verificati";
}

const foldColors = ["#68d7b6", "#f0c85a", "#e57955", "#7aa8f4", "#bf8be8"];

function renderer(field) {
  return {
    type: "unique-value",
    field,
    uniqueValueInfos: foldColors.map((color, index) => ({
      value: index + 1,
      label: `Gruppo ${index + 1}`,
      symbol: {
        type: "simple-fill",
        color: `${color}c4`,
        outline: { color: `${color}ff`, width: 1.4 },
      },
    })),
  };
}

async function createMap() {
  const moduleNames = [
    "@arcgis/core/Map.js",
    "@arcgis/core/views/MapView.js",
    "@arcgis/core/layers/GeoJSONLayer.js",
    "@arcgis/core/layers/TileLayer.js",
    "@arcgis/core/Basemap.js",
  ];
  const [ArcGISMap, MapView, GeoJSONLayer, TileLayer, Basemap] = await Promise.all(moduleNames.map((name) => globalThis.$arcgis.import(name)));

  const imagery = new TileLayer({
    url: "https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer",
    title: "World Imagery",
  });
  const labelsLayer = new TileLayer({
    url: "https://services.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer",
    title: "Boundaries and places",
    isReference: true,
  });
  const basemap = new Basemap({ baseLayers: [imagery], referenceLayers: [labelsLayer], title: "Imagery" });
  const map = new ArcGISMap({ basemap });
  const view = new MapView({
    container: "map",
    map,
    center: [2.4, 46.6],
    zoom: 5,
    constraints: { minZoom: 4, maxZoom: 15 },
    popup: { dockEnabled: true, dockOptions: { buttonEnabled: false, position: "bottom-right" } },
  });

  const layers = {
    official: new GeoJSONLayer({
      url: "data/patch_footprints.geojson",
      title: "Suddivisione originale · parcelle PASTIS-R",
      renderer: renderer("official_fold"),
      outFields: ["*"],
      popupTemplate: {
        title: "Patch {patch_id} · {tile}",
        content: [{ type: "fields", fieldInfos: [
          { fieldName: "official_fold", label: "Gruppo originale" },
          { fieldName: "spatial_fold_1000m", label: "Gruppo geografico 1 km" },
          { fieldName: "spatial_fold_5000m", label: "Gruppo geografico 5 km" },
          { fieldName: "block_5000m_id", label: "Blocco 5 km" },
        ] }],
      },
    }),
    spatial_1000m: new GeoJSONLayer({
      url: "data/blocks_1000m.geojson",
      title: "Aree geografiche · 1 km",
      renderer: renderer("fold"),
      outFields: ["*"],
      popupTemplate: {
        title: "{block_id}",
        content: [{ type: "fields", fieldInfos: [
          { fieldName: "fold", label: "Gruppo di test" },
          { fieldName: "patch_count", label: "Patch" },
          { fieldName: "official_folds", label: "Gruppi originali presenti" },
        ] }],
      },
    }),
    spatial_5000m: new GeoJSONLayer({
      url: "data/blocks_5000m.geojson",
      title: "Aree geografiche · 5 km",
      renderer: renderer("fold"),
      outFields: ["*"],
      popupTemplate: {
        title: "{block_id}",
        content: [{ type: "fields", fieldInfos: [
          { fieldName: "fold", label: "Gruppo di test" },
          { fieldName: "patch_count", label: "Patch" },
          { fieldName: "official_fold_count", label: "Numero di gruppi originali" },
          { fieldName: "official_folds", label: "Gruppi originali presenti" },
        ] }],
      },
    }),
  };

  Object.values(layers).forEach((layer) => { layer.visible = false; map.add(layer); });

  const schemeControl = document.getElementById("map-scheme");
  const foldControl = document.getElementById("map-fold");
  const tileControl = document.getElementById("map-tile");
  const count = document.getElementById("map-count");
  let currentKey = "spatial_5000m";
  let currentLayer = layers[currentKey];

  async function update({ zoom = false } = {}) {
    currentKey = schemeControl.value;
    Object.entries(layers).forEach(([key, layer]) => { layer.visible = key === currentKey; });
    currentLayer = layers[currentKey];
    const field = currentKey === "official" ? "official_fold" : "fold";
    const selectedFold = foldControl.value;
    const selectedTile = tileControl.value;
    const clauses = [];
    if (selectedFold !== "all") clauses.push(`${field} = ${Number(selectedFold)}`);
    if (selectedTile !== "all") clauses.push(`tile = '${selectedTile}'`);
    const where = clauses.length ? clauses.join(" AND ") : "1=1";
    await currentLayer.load();
    const layerView = await view.whenLayerView(currentLayer);
    layerView.filter = clauses.length ? { where } : null;
    const query = currentLayer.createQuery();
    query.where = where;
    count.textContent = `${formatInteger.format(await currentLayer.queryFeatureCount(query))} aree visibili`;
    if (zoom) {
      const extentResult = await currentLayer.queryExtent(query);
      if (extentResult.extent) await view.goTo(extentResult.extent.expand(1.18), { duration: 700 });
    }
  }

  schemeControl.addEventListener("change", () => update({ zoom: true }).catch(showMapError));
  foldControl.addEventListener("change", () => update({ zoom: false }).catch(showMapError));
  tileControl.addEventListener("change", () => update({ zoom: true }).catch(showMapError));
  await view.when();
  await update({ zoom: true });
}

function showMapError(error) {
  const message = document.getElementById("map-message");
  message.hidden = false;
  message.textContent = `La mappa ArcGIS non è disponibile: ${error.message}. I risultati e gli export GeoJSON restano accessibili.`;
  console.error(error);
}

hydrateResults().catch((error) => {
  document.getElementById("data-status").textContent = `Errore dati: ${error.message}`;
  console.error(error);
});
createMap().catch(showMapError);
