"use strict";
// DATA comes from src/build_live_page_data.py, RESULTS from scripts/evaluate_live_page.js.
// The training is live: models.js trains while the page draws the answers on the map.

const $ = id => document.getElementById(id);
const REPO = "https://github.com/amrierscuo/eo-crop-classification/blob/main/";
const PASSES = Models.PASSES, NONE = Models.MISSING;
const COLOURS = { 3: ["#2e8b57", "#e0a100", "#7a4bd0"], 5: ["#2e8b57", "#7cc49a", "#e0a100", "#f3d26b", "#7a4bd0"] };
const CROPS = ["#2e8b57", "#7cc49a", "#e0a100", "#f3d26b", "#7a4bd0", "#a9b3aa", "#a9b3aa"];
const WRONG = "#e01e37", GREY = "#c3cac2", INK = "#18211a", MUTED = "#4f6054";
const calm = matchMedia("(prefers-reduced-motion: reduce)");

const state = { tab: "year", place: "mainland", look: "space", learn: "same", model: "forest", classes: 3, pass: 1, field: -1, mistakes: false, lang: "en", playing: false };
let trial = null, base = null, score = null, retrain = 0, playTimer = 0;
const T = () => TEXT[state.lang];
const percent = v => (100 * v).toFixed(0) + "%";

function el(tag, attributes = {}, text = "") {
  const svg = ["svg", "line", "circle", "path", "text", "rect", "g"].includes(tag);
  const node = svg ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  node.textContent = text;
  return node;
}

/* ---- data ---- */

const AREAS = {};
for (const [name, area] of Object.entries(DATA)) {
  const bytes = Uint8Array.from(atob(area.values), c => c.charCodeAt(0));
  const values = new Int16Array(bytes.buffer), n = area.fields.length;
  const view = { ...area, name, n, values, set: null, time: area.dates.map(d => Date.parse(d)) };
  view.set = Models.prepare(view);
  view.boxes = area.fields.map(([, , rings]) => {
    let left = Infinity, top = Infinity, right = -Infinity, bottom = -Infinity;
    for (const ring of rings) {
      let x = 0, y = 0;
      for (let k = 0; k < ring.length; k += 2) { x += ring[k]; y += ring[k + 1]; left = Math.min(left, x); right = Math.max(right, x); top = Math.min(top, y); bottom = Math.max(bottom, y); }
    }
    return [left, top, right, bottom];
  });
  view.paths = area.fields.map(([, , rings]) => {
    const path = new Path2D();
    for (const ring of rings) {
      let x = 0, y = 0;
      for (let k = 0; k < ring.length; k += 2) { x += ring[k]; y += ring[k + 1]; k ? path.lineTo(x, y) : path.moveTo(x, y); }
      path.closePath();
    }
    return path;
  });
  view.ndvi = (i, t) => { const k = (i * PASSES + t) * 10, red = values[k + 2]; return red === NONE ? NaN : (values[k + 6] - red) / (values[k + 6] + red); };
  view.hidden = area.dates.map((_, t) => { let s = 0; for (let i = 0; i < n; i++) s += values[(i * PASSES + t) * 10] === NONE; return s; });
  // Average greenness of the three groups at each pass
  view.average = [0, 1, 2].map(c => area.dates.map((_, t) => {
    let s = 0, m = 0;
    for (let i = 0; i < n; i++) if (Models.GROUPS[3][area.fields[i][0]] === c) { const v = view.ndvi(i, t); if (v === v) { s += v; m++; } }
    return s / m;
  }));
  AREAS[name] = view;
}
const here = () => AREAS[state.place];
const dateText = (t, long) => new Date(here().time[t]).toLocaleDateString(state.lang === "it" ? "it-IT" : "en-GB", { day: "numeric", month: long ? "long" : "short", timeZone: "UTC" });

/* ---- colours of the fields ---- */

const mix = (a, b, k) => a.map((v, i) => v + (b[i] - v) * k);
const css = c => `rgb(${c.map(Math.round).join()})`;
const hex = h => [1, 3, 5].map(k => parseInt(h.slice(k, k + 2), 16));
const RAMP = [[243, 236, 201], [169, 207, 124], [27, 106, 51]];
const stretch = (v, low, high) => 255 * Math.min(1, Math.max(0, (v - low) / (high - low))) ** 0.75;

// null = hidden by clouds
function yearColour(area, i, t) {
  if (state.look === "crop") return hex(CROPS[area.fields[i][0]]);
  const k = (i * PASSES + t) * 10, v = area.values;
  if (v[k] === NONE) return null;
  if (state.look === "space") return [stretch(v[k + 2], 100, 2100), stretch(v[k + 1], 150, 1900), stretch(v[k], 60, 1700)];
  const g = Math.min(1, Math.max(0, (area.ndvi(i, t) - 0.15) / 0.7)) * 2;
  return g < 1 ? mix(RAMP[0], RAMP[1], g) : mix(RAMP[1], RAMP[2], g - 1);
}

function guessColour(i) {
  const truth = trial.truth(i), answer = trial.answer[i];
  if (truth < 0) return GREY;
  if (answer < 0) return "#e9eee6";
  if (answer !== truth) return WRONG;
  return state.mistakes ? "#dfe8dc" : COLOURS[state.classes][truth];
}

/* ---- map ---- */

const map = $("map"), pen = map.getContext("2d");
const view = { zoom: 1, x: 0, y: 0, width: 0, height: 0, scale: 1 };
let blend = null, frame = 0;

function cloudPattern(ratio) {
  const tile = document.createElement("canvas"), size = Math.round(6 * ratio), p = tile.getContext("2d");
  tile.width = tile.height = size;
  p.fillStyle = "#fff"; p.fillRect(0, 0, size, size);
  p.strokeStyle = "#b0bcbe"; p.lineWidth = size / 4;
  p.beginPath();
  for (const s of [-size, 0, size]) { p.moveTo(s, size); p.lineTo(s + size, 0); }
  p.stroke();
  return pen.createPattern(tile, "repeat");
}

function sizeMap() {
  const width = $("map").parentNode.clientWidth;
  if (!width) return;
  const small = innerWidth <= 640, ratio = Math.min(3, devicePixelRatio || 1);
  const height = Math.round(Math.max(230, Math.min(width * 0.62, small ? 380 : Math.max(330, innerHeight - 370), innerHeight * 0.72)));
  if (view.width === width && view.height === height && view.ratio === ratio) return;
  Object.assign(view, { width, height, ratio });
  map.style.height = height + "px";
  map.width = width * ratio;
  map.height = height * ratio;
  view.clouds = null;
  view.clouds = cloudPattern(ratio);
  limitView();
}

// Keeps the fields inside the frame
function limitView() {
  const [w, h] = here().size, pad = 14;
  const fit = Math.min((view.width - 2 * pad) / w, (view.height - 2 * pad) / h);
  view.scale = fit * view.zoom;
  const keep = (value, size, frameSize) => {
    const drawn = size * view.scale;
    return drawn <= frameSize - 2 * pad ? (frameSize - drawn) / 2 : Math.min(pad, Math.max(frameSize - pad - drawn, value));
  };
  view.x = keep(view.x, w, view.width);
  view.y = keep(view.y, h, view.height);
  map.classList.toggle("near", view.zoom > 1);
  $("out").disabled = view.zoom <= 1;
  $("in").disabled = view.zoom >= 12;
  const metres = [100, 200, 500, 1000, 2000, 5000].reverse().find(m => m * view.scale <= 110) || 100;
  $("bar").style.width = metres * view.scale + "px";
  $("barText").textContent = metres < 1000 ? metres + " m" : metres / 1000 + " km";
}

function zoomAt(factor, x = view.width / 2, y = view.height / 2) {
  const zoom = Math.min(12, Math.max(1, view.zoom * factor)), k = zoom / view.zoom;
  view.x = x - (x - view.x) * k;
  view.y = y - (y - view.y) * k;
  view.zoom = zoom;
  limitView();
  draw();
}

const draw = () => { if (!frame) frame = requestAnimationFrame(paint); };

function paint(now) {
  frame = 0;
  if (!view.width) return;
  const area = here(), r = view.ratio, s = view.scale * r;
  let k = 1;
  if (blend) { blend.start ??= now; k = Math.min(1, (now - blend.start) / 380); }
  pen.setTransform(1, 0, 0, 1, 0, 0);
  pen.fillStyle = "#dfe8d8";
  pen.fillRect(0, 0, map.width, map.height);
  const place = () => pen.setTransform(s, 0, 0, s, view.x * r, view.y * r);
  place();
  pen.lineWidth = 0.7 / view.scale;
  pen.strokeStyle = "rgba(30,50,34,.45)";
  view.clouds.setTransform(new DOMMatrix().scale(1 / s));
  const wrong = [];
  let chosen = null;
  for (let i = 0; i < area.n; i++) {
    const [left, top, right, bottom] = area.boxes[i];
    if (right * view.scale + view.x < 0 || bottom * view.scale + view.y < 0 || left * view.scale + view.x > view.width || top * view.scale + view.y > view.height) continue;
    let fill;
    if (state.tab === "guess") { fill = trial ? guessColour(i) : GREY; if (fill === WRONG) wrong.push(i); } else {
      const after = yearColour(area, i, state.pass), before = blend && k < 1 ? yearColour(area, i, blend.from) : null;
      fill = after ? css(before ? mix(before, after, k) : after) : view.clouds;
    }
    if (i === state.field) chosen = fill;
    pen.fillStyle = fill;
    pen.fill(area.paths[i], "evenodd");
    pen.stroke(area.paths[i]);
  }
  // Mistakes on top. The outlines stay outside the fields, so that small ones can be seen
  if (wrong.length) { pen.strokeStyle = "#fff"; pen.lineWidth = 1.6 / view.scale; pen.fillStyle = WRONG; for (const i of wrong) pen.stroke(area.paths[i]); for (const i of wrong) pen.fill(area.paths[i], "evenodd"); }
  if (chosen) {
    pen.lineJoin = "round";
    pen.strokeStyle = "#fff"; pen.lineWidth = 8 / view.scale; pen.stroke(area.paths[state.field]);
    pen.strokeStyle = "#000"; pen.lineWidth = 4.5 / view.scale; pen.stroke(area.paths[state.field]);
    pen.fillStyle = chosen; pen.fill(area.paths[state.field], "evenodd");
  }
  if (blend) { if (k < 1) draw(); else blend = null; }
}

function fieldAt(x, y) {
  const area = here(), mx = (x - view.x) / view.scale, my = (y - view.y) / view.scale;
  const probe = document.createElement("canvas").getContext("2d"), near = 9 / view.scale;
  let best = -1, distance = Infinity;
  area.boxes.forEach(([left, top, right, bottom], i) => {
    if (mx < left - near || mx > right + near || my < top - near || my > bottom + near) return;
    if (probe.isPointInPath(area.paths[i], mx, my, "evenodd")) { if (distance > 0) { best = i; distance = 0; } return; }
    // A finger is larger than a small field: the nearest one counts
    let x0 = 0, y0 = 0;
    for (const ring of area.fields[i][2]) { x0 = y0 = 0; for (let q = 0; q < ring.length; q += 2) { x0 += ring[q]; y0 += ring[q + 1]; const d = Math.hypot(x0 - mx, y0 - my); if (d < near && d < distance) { best = i; distance = d; } } }
  });
  return best;
}

const fingers = new Map();
let moved = 0;
const at = event => { const box = map.getBoundingClientRect(); return [event.clientX - box.left, event.clientY - box.top]; };
map.addEventListener("pointerdown", event => {
  if (event.button) return;
  if (!fingers.size) moved = 0;
  fingers.set(event.pointerId, at(event));
  map.setPointerCapture(event.pointerId);
});
map.addEventListener("pointermove", event => {
  const old = fingers.get(event.pointerId);
  if (!old) return;
  const [x, y] = at(event), others = [...fingers].filter(([id]) => id !== event.pointerId).map(([, p]) => p);
  moved += Math.hypot(x - old[0], y - old[1]);
  if (others.length) {
    const [ox, oy] = others[0], before = Math.hypot(old[0] - ox, old[1] - oy), after = Math.hypot(x - ox, y - oy);
    fingers.set(event.pointerId, [x, y]);
    moved += 20;
    if (before > 10) zoomAt(after / before, (x + ox) / 2, (y + oy) / 2);
    return;
  }
  fingers.set(event.pointerId, [x, y]);
  if (view.zoom > 1 && moved > 5) { view.x += x - old[0]; view.y += y - old[1]; limitView(); draw(); }
});
map.addEventListener("pointerup", event => {
  if (!fingers.delete(event.pointerId) || fingers.size || moved > 8) return;
  const found = fieldAt(...at(event));
  choose(found === state.field ? -1 : found);
});
map.addEventListener("pointercancel", event => fingers.delete(event.pointerId));
map.addEventListener("wheel", event => { if (event.ctrlKey) { event.preventDefault(); zoomAt(Math.exp(-event.deltaY / 200), ...at(event)); } }, { passive: false });
map.addEventListener("keydown", event => {
  const move = { ArrowLeft: [1, 0], ArrowRight: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[event.key];
  if (event.key === "+" || event.key === "=") zoomAt(1.5);
  else if (event.key === "-") zoomAt(1 / 1.5);
  else if (event.key === "Escape") choose(-1);
  else if (event.key === "Enter" || event.key === " ") nextField(event.shiftKey ? -1 : 1);
  else if (move && view.zoom > 1) { view.x += move[0] * 60; view.y += move[1] * 60; limitView(); draw(); }
  else return;
  event.preventDefault();
});

// Keyboard: Enter goes from field to field, from west to east
function nextField(step) {
  const area = here(), order = area.order ||= area.boxes.map((_, i) => i).sort((a, b) => area.boxes[a][0] - area.boxes[b][0]);
  const place = order.indexOf(state.field);
  choose(order[(place + step + order.length) % order.length]);
  const [left, top, right, bottom] = area.boxes[state.field];
  if (view.zoom > 1) { view.x = view.width / 2 - (left + right) / 2 * view.scale; view.y = view.height / 2 - (top + bottom) / 2 * view.scale; limitView(); }
}

function choose(i) {
  state.field = i;
  drawChart();
  showField();
  draw();
}

/* ---- chart, which is also the command for the date ---- */

const chart = $("chart");
const START = Date.parse("2017-03-01"), END = Date.parse("2017-12-31");
let plot = null;

function drawChart() {
  const width = chart.clientWidth, height = 150, t = T(), area = here();
  if (!width) return;
  const left = 34, right = 10, top = 8, bottom = 20, guess = state.tab === "guess";
  const x = time => left + (time - START) / (END - START) * (width - left - right);
  const low = guess ? 0.2 : 0.1, high = guess ? 1 : 0.9, y = v => top + (high - Math.min(high, Math.max(low, v))) / (high - low) * (height - top - bottom);
  plot = { x, area };
  chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
  chart.replaceChildren();
  const add = (tag, attributes, text) => chart.appendChild(el(tag, attributes, text));
  if (guess) add("rect", { x: left, y: top, width: Math.max(0, x(area.time[state.pass]) - left), height: height - top - bottom, fill: "#dcecd6" });
  for (const v of guess ? [0.25, 0.5, 0.75, 1] : [0.2, 0.4, 0.6, 0.8]) {
    add("line", { x1: left, x2: width - right, y1: y(v), y2: y(v), stroke: "#d5dfd1" });
    add("text", { x: left - 5, y: y(v) + 4, "text-anchor": "end" }, guess ? percent(v) : state.lang === "it" ? String(v).replace(".", ",") : String(v));
  }
  const wide = width > 520;
  for (let m = 2; m < 12; m++) {
    const from = Date.UTC(2017, m, 1), name = new Date(from).toLocaleDateString(state.lang === "it" ? "it-IT" : "en-GB", { month: wide ? "short" : "narrow", timeZone: "UTC" });
    if (m > 2) add("line", { x1: x(from), x2: x(from), y1: height - bottom, y2: height - bottom + 4, stroke: "#8fa391" });
    add("text", { x: x(from + 15 * 864e5), y: height - 4, "text-anchor": "middle" }, name);
  }
  const line = (values, colour, thick, dash) => {
    let d = "", open = false;
    values.forEach((v, k) => { if (v !== v) return; d += (open ? "L" : "M") + x(area.time[k]).toFixed(1) + " " + y(v).toFixed(1); open = true; });
    if (d) add("path", { d, fill: "none", stroke: colour, "stroke-width": thick, "stroke-linejoin": "round", "stroke-linecap": "round", ...(dash && { "stroke-dasharray": dash }) });
  };
  add("line", { x1: x(area.time[state.pass]), x2: x(area.time[state.pass]), y1: top, y2: height - bottom, stroke: INK, "stroke-width": 1.5 });
  if (guess) {
    const always = baseline().share, rows = results(state.learn);
    line(area.time.map(() => always), MUTED, 1.5, "5 4");
    add("text", { x: width - right - 2, y: y(always) + (always > 0.7 || always < 0.35 ? 14 : -6), "text-anchor": "end", class: "name" }, t.baseline);
    if (state.learn === "other") {
      const same = results("same").map(r => r.a);
      line(same, "#8aa88d", 2);
      add("text", { x: width - right - 2, y: y(same[PASSES - 1]) + (same[PASSES - 1] > 0.8 ? 14 : -7), "text-anchor": "end", class: "name" }, t.learnedHere);
    }
    line(rows.map(r => r.a), "#28762e", 2.5);
    rows.forEach((r, k) => add("circle", { cx: x(area.time[k]), cy: y(r.a), r: k === state.pass ? 5.5 : 3.5, fill: k <= state.pass ? "#28762e" : "#fff", stroke: "#28762e", "stroke-width": 1.5 }));
  } else {
    area.average.forEach((values, c) => {
      line(values, "#fff", 5);
      line(values, COLOURS[3][c], 2.5);
      add("circle", { cx: x(area.time[state.pass]), cy: y(values[state.pass]), r: 5, fill: COLOURS[3][c], stroke: "#fff", "stroke-width": 2 });
    });
    if (state.field >= 0) {
      const own = area.dates.map((_, k) => area.ndvi(state.field, k));
      line(own, INK, 2, "2 4");
      own.forEach((v, k) => v === v && add("circle", { cx: x(area.time[k]), cy: y(v), r: k === state.pass ? 4.5 : 2.5, fill: INK, stroke: "#fff" }));
    }
  }
  $("chartTitle").textContent = guess ? t.chartGuess : t.chartYear;
  if (!guess) $("chartTitle").append(...t.groups[3].map((name, c) => { const key = el("span", { class: "key" }), dash = el("i"); dash.style.background = COLOURS[3][c]; key.append(dash, name); return key; }));
  const attributes = { "aria-label": guess ? t.chartGuess : t.chartYear, "aria-valuemin": 1, "aria-valuemax": PASSES, "aria-valuenow": state.pass + 1, "aria-valuetext": t.passOf(state.pass + 1, dateText(state.pass, true)) };
  for (const [name, value] of Object.entries(attributes)) chart.setAttribute(name, value);
}

function passAt(clientX) {
  const x = clientX - chart.getBoundingClientRect().left;
  let best = 0;
  here().time.forEach((time, k) => { if (Math.abs(plot.x(time) - x) < Math.abs(plot.x(here().time[best]) - x)) best = k; });
  return best;
}
let dragging = false;
chart.addEventListener("pointerdown", event => { if (event.button) return; dragging = true; chart.setPointerCapture(event.pointerId); stop(); setPass(passAt(event.clientX)); });
chart.addEventListener("pointermove", event => {
  if (dragging) setPass(passAt(event.clientX));
  if (event.pointerType === "mouse") showTip(event);
});
for (const name of ["pointerup", "pointercancel"]) chart.addEventListener(name, () => dragging = false);
chart.addEventListener("pointerleave", () => $("tip").hidden = true);
chart.addEventListener("keydown", event => {
  const to = { ArrowLeft: state.pass - 1, ArrowDown: state.pass - 1, ArrowRight: state.pass + 1, ArrowUp: state.pass + 1, Home: 0, End: PASSES - 1 }[event.key];
  if (to === undefined) return;
  event.preventDefault();
  stop();
  setPass(Math.min(PASSES - 1, Math.max(0, to)));
});

const decimals = v => (state.lang === "it" ? v.toFixed(2).replace(".", ",") : v.toFixed(2));
function showTip(event) {
  const k = passAt(event.clientX), t = T(), tip = $("tip");
  const rows = state.tab === "guess"
    ? [percent(results(state.learn)[k].a) + " " + t.recognised]
    : [...here().average.map((v, c) => `${t.groups[3][c]}: ${decimals(v[k])}`)];
  tip.textContent = [dateText(k, true), ...rows].join("\n");
  tip.hidden = false;
  tip.style.left = Math.max(4, Math.min(event.clientX + 14, innerWidth - tip.offsetWidth - 4)) + "px";
  tip.style.top = Math.max(4, event.clientY - tip.offsetHeight - 14) + "px";
}

function setPass(pass) {
  if (pass === state.pass) return;
  if (state.tab === "year" && state.look !== "crop" && !calm.matches) blend = { from: state.pass };
  state.pass = pass;
  if (state.tab === "guess") train(dragging ? 220 : 0);
  refresh();
}

/* ---- play ---- */

function stop() {
  state.playing = false;
  clearTimeout(playTimer);
  playButton();
}
function playButton() {
  $("play").textContent = state.playing ? "❚❚" : "▶";
  $("play").setAttribute("aria-label", state.playing ? T().pause : T().play);
}
function next() {
  if (!state.playing) return;
  if (state.pass === PASSES - 1) return stop();
  setPass(state.pass + 1);
  if (state.tab === "year") playTimer = setTimeout(next, 1700);
}
$("play").addEventListener("click", () => {
  if (state.playing) return stop();
  state.playing = true;
  playButton();
  if (state.pass === PASSES - 1) setPass(0);
  if (state.tab === "year") playTimer = setTimeout(next, 900);
  else if (trial && trial.done) next(); // otherwise the training calls next() when it ends
});

/* ---- training ---- */

const results = learn => RESULTS[[learn === "same" ? state.place : state.place === "island" ? "mainland" : "island", state.place, state.classes, state.model].join("-")];

// Share of the most common crop: what one gets without looking at the satellite
function baseline() {
  const area = here(), count = Array(state.classes).fill(0);
  for (const [crop] of area.fields) { const c = Models.GROUPS[state.classes][crop]; if (c >= 0) count[c]++; }
  const most = Math.max(...count);
  return { crop: count.indexOf(most), share: most / count.reduce((a, b) => a + b) };
}

function train(delay = 0) {
  const area = here(), learn = state.learn === "same" ? area : AREAS[state.place === "island" ? "mainland" : "island"];
  trial = null;
  score = null;
  clearTimeout(retrain);
  const mine = retrain = setTimeout(() => {
    const seed = Math.floor(Math.random() * 1e9);
    const current = trial = Models.trial({ learn: learn.set, test: area.set, classes: state.classes, passes: state.pass + 1, model: state.model, seed });
    const each = calm.matches ? 0 : 2600 / current.total;
    let begin = 0;
    const work = now => {
      if (trial !== current || state.tab !== "guess") return;
      begin ||= now;
      const until = performance.now() + 24;
      while (!current.done && performance.now() < until && current.count * each <= now - begin) current.step();
      score = current.score();
      showScore();
      draw();
      if (!current.done) return requestAnimationFrame(work);
      showField();
      if (state.playing) playTimer = setTimeout(next, 700);
    };
    requestAnimationFrame(work);
  }, delay);
  return mine;
}

function showScore() {
  const t = T(), names = t.groups[state.classes];
  if (!score) return;
  $("percent").textContent = percent(score.accuracy);
  $("percentText").textContent = t.recognised;
  $("done").style.width = 100 * trial.count / trial.total + "%";
  $("progressText").textContent = trial.done ? t.finished(Math.round(trial.learned)) : t.working(trial.count, trial.total) + " " + t.steps[state.model];
  const box = $("found");
  if (box.dataset.key !== state.classes + state.lang) {
    box.dataset.key = state.classes + state.lang;
    box.replaceChildren(el("h3", {}, t.foundTitle), ...names.map((name, c) => {
      const row = el("div", { class: "found" }), bar = el("i"), fill = el("b");
      fill.style.background = COLOURS[state.classes][c];
      bar.append(fill);
      row.append(el("span", {}, name), el("span"), bar, el("small"));
      return row;
    }));
  }
  box.querySelectorAll(".found").forEach((row, c) => {
    const line = score.table[c], all = line.reduce((a, b) => a + b, 0);
    let worst = -1;
    line.forEach((v, k) => { if (k !== c && v && (worst < 0 || v > line[worst])) worst = k; });
    row.children[1].textContent = `${line[c]} / ${all}`;
    row.querySelector("b").style.width = 100 * score.found[c] + "%";
    row.children[3].textContent = worst < 0 ? "\u00a0" : t.confused(line[worst], names[worst]);
  });
  const { crop, share } = baseline();
  $("verdict").textContent = state.learn === "same" ? t.verdictSame(names[crop], percent(share)) : t.verdictOther(names[crop], percent(share), percent(results("same")[state.pass].a));
}

/* ---- side panel ---- */

function season() {
  const [, month, day] = here().dates[state.pass].split("-").map(Number), t = T().caption;
  if (state.place === "island" && month < 5) return T().islandSpring;
  if (month < 4 || month === 4 && day < 20) return t.spring;
  if (month === 4) return t.april;
  if (month < 8 || month === 8 && day < 15) return t.summer + (state.place === "island" ? " " + T().islandSummer : "");
  if (month < 10) return t.late;
  return month === 10 ? t.october : t.winter;
}

function showLegend() {
  const t = T(), items = [];
  const add = (colour, text) => { const span = el("span"), i = el("i"); if (colour.startsWith("#")) i.style.background = colour; else i.className = colour; span.append(i, text); items.push(span); };
  if (state.tab === "guess") {
    t.groups[state.classes].forEach((name, c) => { if (!state.mistakes) add(COLOURS[state.classes][c], name); });
    if (state.mistakes) add("#dfe8dc", t.right);
    add(WRONG, t.wrong);
    add(GREY, t.unjudged);
  } else {
    if (state.look === "crop") { t.groups[5].forEach((name, c) => add(COLOURS[5][c], name)); add("#a9b3aa", t.other); }
    if (state.look === "green") { const span = el("span"), i = el("i", { class: "ramp" }); span.append(t.bare, i, t.lush); items.push(span); }
    if (state.look !== "crop" && here().hidden[state.pass]) add("cloud", t.clouds);
  }
  $("legend").replaceChildren(...items);
  $("legend").parentNode.hidden = !items.length;
}

function showField() {
  const box = $("field"), t = T(), i = state.field, guess = state.tab === "guess";
  if (i < 0) return box.replaceChildren(el("p", { class: "small" }, guess ? t.tapGuess : t.tapField));
  const [crop, size] = here().fields[i], value = here().ndvi(i, state.pass), list = el("dl");
  const add = (name, text) => list.append(el("dt", {}, name), el("dd", {}, text));
  add(t.size, t.hectares(size));
  if (guess) {
    const truth = trial ? trial.truth(i) : -1;
    if (truth < 0) { if (trial) add(t.answer, t.few); } else if (trial.done) {
      const answer = trial.answer[i];
      add(t.answer, `${t.groups[state.classes][answer]} (${(answer === truth ? t.right : t.wrong).toLowerCase()})`);
    } else add(t.answer, "…");
  } else add(t.greenness, value === value ? decimals(value) : t.noValue);
  box.replaceChildren(el("h2", {}, t.crops[crop]), list);
  if (!guess) { const p = el("p", { class: "small" }, t.fieldLine); p.style.marginTop = "6px"; box.append(p); }
}

function refresh() {
  const t = T(), guess = state.tab === "guess";
  document.querySelectorAll("[data-set]").forEach(button => button.setAttribute("aria-pressed", String(state[button.dataset.set]) === button.dataset.value));
  $("other").textContent = state.place === "island" ? t.mainland : t.island;
  $("date").textContent = t.passOf(state.pass + 1, dateText(state.pass, true));
  $("caption").textContent = [season(), t.hidden(here().hidden[state.pass])].filter(Boolean).join(" ");
  map.setAttribute("aria-label", guess ? t.mapGuess(t[state.place]) : t.mapYear(t[state.place], dateText(state.pass, true)));
  const few = here().fields.filter(([crop]) => crop > 4).length;
  $("how").replaceChildren(...[state.learn === "same" ? t.how.same : t.how.other, t.how.clouds, t.how.few(few)].map(text => el("p", {}, text)));
  sizeMap();
  limitView();
  drawChart();
  showLegend();
  showField();
  if (guess) showScore();
  draw();
}

/* ---- the three studies ---- */

function showStudies() {
  const t = T();
  const number = v => state.lang === "it" ? v.toFixed(3).replace(".", ",") : v.toFixed(3);
  $("studies").replaceChildren(...t.studies.map(study => {
    const box = el("section"), title = el("h2", {}, study.title);
    title.append(el("small", {}, study.sub));
    const rows = study.bars.length, svg = el("svg", { viewBox: `0 0 340 ${rows * 38 + 22}`, role: "img", "aria-label": `${study.chart}: ${study.bars.map(([name, v]) => `${name} ${number(v)}`).join(", ")}` });
    svg.append(el("text", { x: 0, y: 12, class: "dim" }, study.chart));
    study.bars.forEach(([name, v], k) => {
      const y = 22 + k * 38;
      svg.append(el("text", { x: 0, y: y + 12 }, name), el("rect", { x: 0, y: y + 17, width: 290, height: 11, rx: 2, fill: "#e4ebe1" }), el("rect", { x: 0, y: y + 17, width: 290 * v, height: 11, rx: 2, fill: "#2f8a35" }), el("text", { x: 298, y: y + 27 }, number(v)));
    });
    const limit = el("p", { class: "small" }), list = el("ul");
    limit.append(el("b", {}, t.limits + " "), study.limits);
    for (const [name, to] of study.links) { const li = el("li"); li.append(el("a", { href: to.startsWith("..") ? to : REPO + to }, name)); list.append(li); }
    box.append(title, svg, el("p", {}, study.text), limit, list);
    return box;
  }), el("p", { class: "note" }, t.studiesNote));
}

/* ---- language, tabs, commands ---- */

function speak() {
  const t = T();
  document.documentElement.lang = state.lang;
  document.title = t.title;
  document.querySelectorAll("[data-t]").forEach(node => node.textContent = t[node.dataset.t]);
  document.querySelectorAll("[data-aria]").forEach(node => node.setAttribute("aria-label", t[node.dataset.aria]));
  $("lang").textContent = t.lang;
  $("lang").setAttribute("aria-label", t.langName);
  $("note").innerHTML = t.note;
  playButton();
  showStudies();
  refresh();
}

function remember() {
  const { tab, place, lang } = state;
  history.replaceState(null, "", `#${tab}-${place}-${lang}`);
}

function open(tab) {
  stop();
  state.tab = tab;
  for (const name of ["year", "guess", "studies"]) { $("tab-" + name).setAttribute("aria-selected", name === tab); $("tab-" + name).tabIndex = name === tab ? 0 : -1; }
  $("lab").hidden = tab === "studies";
  $("studies").hidden = tab !== "studies";
  $("lab").setAttribute("aria-labelledby", "tab-" + (tab === "guess" ? "guess" : "year"));
  $("studies").setAttribute("aria-labelledby", "tab-studies");
  document.querySelectorAll(".year").forEach(node => node.hidden = tab !== "year");
  document.querySelectorAll(".guess").forEach(node => node.hidden = tab !== "guess");
  if (tab === "guess") train();
  if (tab !== "studies") refresh();
  remember();
}

const TABS = ["year", "guess", "studies"];
for (const name of TABS) {
  $("tab-" + name).addEventListener("click", () => { if (name === "guess" && state.tab === "year") state.pass = 3; open(name); });
  $("tab-" + name).addEventListener("keydown", event => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (!step) return;
    const to = $("tab-" + TABS[(TABS.indexOf(name) + step + 3) % 3]);
    to.focus();
    to.click();
  });
}
document.querySelectorAll("[data-set]").forEach(button => button.addEventListener("click", () => {
  const name = button.dataset.set;
  if (state[name] === button.dataset.value) return;
  state[name] = button.dataset.value;
  blend = null;
  if (name === "place") { state.field = -1; view.zoom = 1; $("found").dataset.key = ""; remember(); }
  if (state.tab === "guess") train();
  refresh();
}));
$("model").addEventListener("change", () => { state.model = $("model").value; train(); refresh(); });
$("classes").addEventListener("change", () => { state.classes = +$("classes").value; train(); refresh(); });
$("again").addEventListener("click", () => { stop(); train(); });
$("mistakes").addEventListener("change", () => { state.mistakes = $("mistakes").checked; showLegend(); draw(); });
$("lang").addEventListener("click", () => { state.lang = state.lang === "en" ? "it" : "en"; $("found").dataset.key = ""; speak(); remember(); });
$("in").addEventListener("click", () => zoomAt(1.6));
$("out").addEventListener("click", () => zoomAt(1 / 1.6));

/* ---- the real fields drawn behind the window ---- */

function background() {
  const canvas = $("back"), p = canvas.getContext("2d"), ratio = Math.min(2, devicePixelRatio || 1), area = AREAS.mainland;
  canvas.width = innerWidth * ratio;
  canvas.height = innerHeight * ratio;
  const s = Math.max(innerWidth / area.size[0], innerHeight / area.size[1]) * ratio * 1.5;
  p.setTransform(s, 0, 0, s, -area.size[0] * s * 0.18, -area.size[1] * s * 0.16);
  p.strokeStyle = "rgba(255,255,255,.45)";
  p.lineWidth = 1.2 * ratio / s;
  area.paths.forEach((path, i) => { p.fillStyle = `rgba(255,255,255,${0.05 + 0.05 * (i % 4)})`; p.fill(path); p.stroke(path); });
}

new ResizeObserver(() => { if (state.tab !== "studies") { sizeMap(); limitView(); drawChart(); draw(); } }).observe(document.querySelector(".left"));
addEventListener("resize", background);
const [tab, place, lang] = location.hash.slice(1).split("-");
if (AREAS[place]) state.place = place;
if (TEXT[lang]) state.lang = lang;
if (tab === "guess") state.pass = 3;
background();
open(TABS.includes(tab) ? tab : "year");
speak();
