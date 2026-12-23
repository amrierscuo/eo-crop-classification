"use strict";
// Three classifiers written from scratch, trained one step at a time while the page draws the map.
// The same file is used by scripts/evaluate_live_page.js to measure the results shown in the page.

const Models = (() => {
  const PASSES = 12, BANDS = 10, MISSING = -32768;
  const EXTRA = 3; // NDVI, NDMI and a red-edge index, computed from the bands
  const WIDTH = BANDS + EXTRA;
  // Crop number in the data -> class to recognise, -1 = not judged (too few fields)
  const GROUPS = { 3: [0, 0, 1, 1, 2, -1, -1], 5: [0, 1, 2, 3, 4, -1, -1] };

  // Repeatable random numbers (mulberry32)
  function random(seed) {
    return () => {
      seed = seed + 0x6D2B79F5 | 0;
      let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
  }

  function shuffle(values, rnd) {
    for (let i = values.length - 1; i > 0; i--) {
      const j = Math.floor(rnd() * (i + 1));
      [values[i], values[j]] = [values[j], values[i]];
    }
    return values;
  }

  // What the satellite measured, field by field. A pass hidden by clouds keeps the last clear one before it.
  // Nothing is ever taken from a later pass: with no clear pass yet the value stays NaN.
  function prepare(area) {
    const n = area.fields.length, X = new Float32Array(n * PASSES * WIDTH), ratio = (a, b) => (a - b) / (a + b);
    for (let i = 0; i < n; i++) for (let t = 0; t < PASSES; t++) {
      const from = (i * PASSES + t) * BANDS, to = (i * PASSES + t) * WIDTH;
      if (area.values[from] === MISSING) {
        for (let k = 0; k < WIDTH; k++) X[to + k] = t ? X[to - WIDTH + k] : NaN;
        continue;
      }
      const v = area.values.subarray(from, from + BANDS);
      for (let k = 0; k < BANDS; k++) X[to + k] = v[k] / 1e4;
      X[to + BANDS] = ratio(v[6], v[2]);
      X[to + BANDS + 1] = ratio(v[7], v[8]);
      X[to + BANDS + 2] = ratio(v[6], v[3]);
    }
    const crop = area.fields.map(field => field[0]);
    // Square zones of 2 km: neighbouring fields are never split between learning and test
    const zone = area.fields.map(field => {
      const ring = field[2][0];
      let x = 0, y = 0, sx = 0, sy = 0;
      for (let k = 0; k < ring.length; k += 2) { x += ring[k]; y += ring[k + 1]; sx += x; sy += y; }
      const points = ring.length / 2;
      return Math.floor(sx / points / 2000) + 100 * Math.floor(sy / points / 2000);
    });
    return { n, X, crop, zone };
  }

  // Five groups of zones with about the same number of fields
  function folds(set, rows, rnd) {
    const size = new Map();
    for (const i of rows) size.set(set.zone[i], (size.get(set.zone[i]) || 0) + 1);
    const load = [0, 0, 0, 0, 0], where = new Map();
    for (const zone of shuffle([...size.keys()].sort((a, b) => a - b), rnd).sort((a, b) => size.get(b) - size.get(a))) {
      const k = load.indexOf(Math.min(...load));
      where.set(zone, k);
      load[k] += size.get(zone);
    }
    return rows.map(i => where.get(set.zone[i]));
  }

  // Every class counts the same, however many fields it has
  function weights(y, classes) {
    const count = Array(classes).fill(0);
    for (const c of y) count[c]++;
    const present = count.filter(Boolean).length;
    return count.map(c => c ? y.length / (present * c) : 0);
  }

  // ---- random forest: one more tree at each step, sqrt(columns) columns tried at each split ----
  const BINS = 48;
  function forest(train, test, classes, rnd) {
    const { rows, y } = train, n = rows.length, d = train.columns, tries = Math.max(1, Math.round(Math.sqrt(d)));
    // Values become the number of the interval they fall in: the limits come from the learning fields only
    const A = new Uint8Array(n * d), B = new Uint8Array(test.rows.length * d);
    for (let j = 0; j < d; j++) {
      const known = [];
      for (const i of rows) { const v = train.value(i, j); if (v === v) known.push(v); }
      const sorted = Float32Array.from(known).sort(), limits = [];
      for (let b = 1; b < BINS; b++) { const v = sorted[Math.floor(b * sorted.length / BINS)]; if (v !== undefined && v !== limits[limits.length - 1]) limits.push(v); }
      const place = v => {
        if (v !== v) return limits.length >> 1;
        let low = 0, high = limits.length;
        while (low < high) { const m = low + high >> 1; if (v < limits[m]) high = m; else low = m + 1; }
        return low;
      };
      for (let r = 0; r < n; r++) A[r * d + j] = place(train.value(rows[r], j));
      for (let r = 0; r < test.rows.length; r++) B[r * d + j] = place(test.value(test.rows[r], j));
    }
    const votes = new Float32Array(test.rows.length * classes);
    // Every tree sees as many fields of each class, so the rare crops are not ignored
    const members = Array.from({ length: classes }, () => []);
    y.forEach((c, r) => members[c].push(r));
    const present = members.filter(list => list.length), draw = () => { const list = present[Math.floor(rnd() * present.length)]; return list[Math.floor(rnd() * list.length)]; };
    const box = new Float32Array(BINS * classes), columns = [...Array(d).keys()];
    function grow(list, start, end) {
      const total = Array(classes).fill(0);
      let all = 0;
      for (let k = start; k < end; k++) { total[y[list[k]]]++; all++; }
      const leaf = { p: total.map(v => v / all) };
      if (end - start < 2 || total.filter(Boolean).length < 2) return leaf;
      let best = 0, column = -1, cut = 0;
      for (let q = 0; q < d && (q < tries || column < 0); q++) {
        const other = q + Math.floor(rnd() * (d - q)), j = columns[other];
        columns[other] = columns[q];
        columns[q] = j;
        box.fill(0);
        for (let k = start; k < end; k++) box[A[list[k] * d + j] * classes + y[list[k]]]++;
        const left = Array(classes).fill(0);
        let sum = 0;
        for (let b = 0; b < BINS - 1; b++) {
          let here = 0;
          for (let c = 0; c < classes; c++) { const v = box[b * classes + c]; left[c] += v; here += v; }
          sum += here;
          if (!here || sum === all) continue;
          let score = 0, rest = 0;
          for (let c = 0; c < classes; c++) { score += left[c] * left[c]; rest += (total[c] - left[c]) ** 2; }
          score = score / sum + rest / (all - sum);
          if (score > best + 1e-9) { best = score; column = j; cut = b; }
        }
      }
      if (column < 0) return leaf;
      let middle = start;
      for (let k = start; k < end; k++) if (A[list[k] * d + column] <= cut) { const v = list[k]; list[k] = list[middle]; list[middle++] = v; }
      if (middle === start || middle === end) return leaf;
      return { column, cut, low: grow(list, start, middle), high: grow(list, middle, end) };
    }
    return {
      total: 100, count: 0, done: false, votes,
      step() {
        const tree = grow(Int32Array.from({ length: n }, draw), 0, n);
        for (let r = 0; r < test.rows.length; r++) {
          let node = tree;
          while (!node.p) node = B[r * d + node.column] <= node.cut ? node.low : node.high;
          for (let c = 0; c < classes; c++) votes[r * classes + c] += node.p[c];
        }
        this.done = ++this.count === this.total;
      },
    };
  }

  // ---- neural network with 32 hidden units; with none it is a logistic regression ----
  function network(train, test, classes, rnd, hidden) {
    const n = train.rows.length, d = train.columns, K = classes;
    const mean = new Float64Array(d), scale = new Float64Array(d);
    for (let j = 0; j < d; j++) {
      let s = 0, q = 0, m = 0;
      for (const i of train.rows) { const v = train.value(i, j); if (v === v) { s += v; q += v * v; m++; } }
      mean[j] = m ? s / m : 0;
      scale[j] = 1 / Math.max(1e-6, Math.sqrt(Math.max(0, m ? q / m - mean[j] ** 2 : 0)));
    }
    const table = part => {
      const T = new Float32Array(part.rows.length * d);
      part.rows.forEach((i, r) => { for (let j = 0; j < d; j++) { const v = part.value(i, j); T[r * d + j] = v === v ? Math.max(-5, Math.min(5, (v - mean[j]) * scale[j])) : 0; } });
      return T;
    };
    const A = table(train), B = table(test), weight = weights(train.y, K);
    const H = hidden, inner = H || d; // columns seen by the last layer
    const size = H * (d + 1) + K * (inner + 1), last = H * (d + 1);
    const w = new Float32Array(size), g = new Float32Array(size), m = new Float32Array(size), v = new Float32Array(size);
    for (let k = 0; k < last; k++) w[k] = k % (d + 1) < d ? (2 * rnd() - 1) * Math.sqrt(6 / (d + H)) : 0;
    if (H) for (let k = last; k < size; k++) w[k] = (k - last) % (H + 1) < H ? (2 * rnd() - 1) * Math.sqrt(6 / (H + K)) : 0;
    const h = new Float32Array(inner), out = new Float64Array(K), votes = new Float32Array(test.rows.length * K);
    const order = [...Array(n).keys()], batch = 32, rate = H ? 0.002 : 0.004, decay = 1e-3;
    let updates = 0;
    function forward(T, r) {
      const at = r * d;
      if (H) for (let k = 0; k < H; k++) {
        const o = k * (d + 1);
        let s = w[o + d];
        for (let j = 0; j < d; j++) s += w[o + j] * T[at + j];
        h[k] = s > 0 ? s : 0;
      } else for (let j = 0; j < d; j++) h[j] = T[at + j];
      let top = -Infinity, sum = 0;
      for (let c = 0; c < K; c++) {
        const o = last + c * (inner + 1);
        let s = w[o + inner];
        for (let j = 0; j < inner; j++) s += w[o + j] * h[j];
        out[c] = s;
        if (s > top) top = s;
      }
      for (let c = 0; c < K; c++) sum += out[c] = Math.exp(out[c] - top);
      for (let c = 0; c < K; c++) out[c] /= sum;
    }
    return {
      total: H ? 40 : 60, count: 0, done: false, votes,
      step() {
        shuffle(order, rnd);
        for (let start = 0; start < n; start += batch) {
          const end = Math.min(n, start + batch);
          g.fill(0);
          for (let q = start; q < end; q++) {
            const r = order[q], c0 = train.y[r];
            forward(A, r);
            const back = H ? new Float32Array(H) : null;
            for (let c = 0; c < K; c++) {
              const e = (out[c] - (c === c0 ? 1 : 0)) * weight[c0], o = last + c * (inner + 1);
              for (let j = 0; j < inner; j++) { g[o + j] += e * h[j]; if (H) back[j] += e * w[o + j]; }
              g[o + inner] += e;
            }
            for (let k = 0; k < H; k++) if (h[k] > 0) {
              const o = k * (d + 1), e = back[k], at = r * d;
              for (let j = 0; j < d; j++) g[o + j] += e * A[at + j];
              g[o + d] += e;
            }
          }
          updates++;
          const speed = rate * Math.sqrt(1 - 0.999 ** updates) / (1 - 0.9 ** updates);
          for (let k = 0; k < size; k++) {
            const slope = g[k] / (end - start) + decay * w[k];
            m[k] = 0.9 * m[k] + 0.1 * slope;
            v[k] = 0.999 * v[k] + 0.001 * slope * slope;
            w[k] -= speed * m[k] / (Math.sqrt(v[k]) + 1e-8);
          }
        }
        for (let r = 0; r < test.rows.length; r++) { forward(B, r); for (let c = 0; c < K; c++) votes[r * K + c] = out[c]; }
        this.done = ++this.count === this.total;
      },
    };
  }

  // One trial. learn = test: every zone is judged by a model that has only seen the other zones.
  // learn != test: one model, trained on all the fields of the other area.
  function trial({ learn, test, classes, passes, model, seed }) {
    const rnd = random(seed), group = GROUPS[classes], columns = passes * WIDTH;
    const usable = set => [...Array(set.n).keys()].filter(i => group[set.crop[i]] >= 0);
    const part = (set, rows) => ({ rows, columns, y: rows.map(i => group[set.crop[i]]), value: (i, j) => set.X[i * PASSES * WIDTH + j] });
    const rows = usable(test), jobs = [];
    if (learn === test) {
      const fold = folds(test, rows, rnd);
      for (let k = 0; k < 5; k++) jobs.push([part(test, rows.filter((_, r) => fold[r] !== k)), part(test, rows.filter((_, r) => fold[r] === k))]);
    } else jobs.push([part(learn, usable(learn)), part(test, rows)]);
    const make = { forest, network: (a, b, c, r) => network(a, b, c, r, 32), logistic: (a, b, c, r) => network(a, b, c, r, 0) }[model];
    const models = jobs.map(([a, b]) => ({ test: b, machine: make(a, b, classes, rnd) }));
    const answer = new Int8Array(test.n).fill(-1);
    return {
      answer, truth: i => group[test.crop[i]], learned: jobs.reduce((s, [a]) => s + a.rows.length, 0) / jobs.length,
      total: models[0].machine.total, get count() { return models[0].machine.count; }, get done() { return models[0].machine.done; },
      step() {
        for (const { test: part, machine } of models) {
          machine.step();
          part.rows.forEach((i, r) => {
            let best = 0;
            for (let c = 1; c < classes; c++) if (machine.votes[r * classes + c] > machine.votes[r * classes + best]) best = c;
            answer[i] = best;
          });
        }
      },
      // table[true class][answer]
      score() {
        const table = Array.from({ length: classes }, () => Array(classes).fill(0));
        for (const i of rows) if (answer[i] >= 0) table[group[test.crop[i]]][answer[i]]++;
        const right = table.reduce((s, row, c) => s + row[c], 0), found = table.map((row, c) => row[c] / Math.max(1, row.reduce((a, b) => a + b)));
        const f1 = table.map((row, c) => 2 * row[c] / Math.max(1, row.reduce((a, b) => a + b) + table.reduce((s, r) => s + r[c], 0)));
        return { table, fields: rows.length, right, accuracy: right / rows.length, found, f1: f1.reduce((a, b) => a + b) / classes };
      },
    };
  }

  return { PASSES, BANDS, MISSING, GROUPS, prepare, trial };
})();

if (typeof module !== "undefined") module.exports = Models;
