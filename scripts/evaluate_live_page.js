// Measures every combination offered by site/live and writes site/live/results.js.
// node scripts/evaluate_live_page.js        (about two minutes)
"use strict";
const { Worker, isMainThread, parentPort, workerData } = require("node:worker_threads");
const fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const live = path.join(__dirname, "..", "site", "live");
const Models = require(path.join(live, "models.js"));
const SEEDS = [1, 2, 3, 4, 5];

if (!isMainThread) {
  const DATA = require(path.join(live, "data.js")), sets = {};
  for (const [name, area] of Object.entries(DATA)) {
    const bytes = Buffer.from(area.values, "base64");
    sets[name] = Models.prepare({ ...area, values: new Int16Array(new Uint8Array(bytes).buffer) });
  }
  const jobs = new Int32Array(workerData.next);
  for (let k; (k = Atomics.add(jobs, 0, 1)) < workerData.list.length;) {
    const job = workerData.list[k];
    const scores = SEEDS.map(seed => {
      const trial = Models.trial({ ...job, learn: sets[job.learn], test: sets[job.test], seed });
      while (!trial.done) trial.step();
      return trial.score();
    });
    const mean = pick => scores.reduce((s, score) => s + pick(score), 0) / scores.length;
    const all = scores.map(score => score.accuracy), round = v => Math.round(v * 1000) / 1000;
    parentPort.postMessage([k, { a: round(mean(s => s.accuracy)), low: round(Math.min(...all)), high: round(Math.max(...all)), f1: round(mean(s => s.f1)), found: scores[0].found.map((_, c) => round(mean(s => s.found[c]))) }]);
  }
} else {
  const list = [];
  for (const test of ["mainland", "island"]) for (const learn of ["mainland", "island"]) for (const classes of [3, 5]) for (const model of ["forest", "network", "logistic"])
    for (let passes = 1; passes <= Models.PASSES; passes++) list.push({ learn, test, classes, model, passes });
  const next = new SharedArrayBuffer(4), done = [];
  const workers = Math.max(1, Math.min(10, os.cpus().length - 2));
  let running = workers;
  for (let k = 0; k < workers; k++) new Worker(__filename, { workerData: { next, list } })
    .on("message", ([at, result]) => done[at] = result)
    .on("error", error => { throw error; })
    .on("exit", () => {
      if (--running) return;
      const results = {};
      list.forEach((job, at) => (results[[job.learn, job.test, job.classes, job.model].join("-")] ||= []).push(done[at]));
      const lines = Object.entries(results).map(([key, rows]) => `  ${JSON.stringify(key)}: ${JSON.stringify(rows)}`);
      fs.writeFileSync(path.join(live, "results.js"), `// Written by scripts/evaluate_live_page.js: ${SEEDS.length} runs each. Key: learned on - tested on - crops - model; one entry for each number of passes.\nconst RESULTS = {\n${lines.join(",\n")}\n};\n`);
      for (const [key, rows] of Object.entries(results)) console.log(key.padEnd(34), rows.map(r => (100 * r.a).toFixed(0)).join(" "), " f1", rows[11].f1, rows[11].found.map(v => Math.round(100 * v)).join("/"));
    });
}
