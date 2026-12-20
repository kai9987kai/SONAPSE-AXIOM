"use strict";

const byId = id => document.getElementById(id);
const text = (id, value) => { byId(id).textContent = value; };
const pct = (value, places = 1) => (100 * value).toFixed(places) + "%";
const digits = ["Add", "XOR", "Min", "Max"];
const methods = {
  short_information: "Gain · 4", information: "Gain · 512", short_count: "Distinct · 4",
  random: "Random", cycle: "Cycle", fixed: "Fixed", manual: "Your choices",
  one_extra: "Extra · first", second: "Extra · second", wide: "Distinct · 4 bits", gain_wide: "Gain · 4 bits"
};
const descriptions = {
  short_information: "AXIOM compares four triples and chooses the one expected to reveal the most about the rule.",
  information: "AXIOM searches all 512 triples for the greatest expected information gain.",
  short_count: "Using its best digit guesses, AXIOM favours distinct replies, then fewer pairs of similar rules left unresolved.",
  one_extra: "Use four bits on the first question if the digit guesses differ. The exact optimality result assumes perfect perception and noiseless replies.",
  second: "Delay the optional fourth bit until question two. All other questions use three bits.",
  wide: "Choose among three four-bit questions at every step, favouring distinct replies and fewer similar rules left unresolved.",
  gain_wide: "Compare three four-bit questions by expected reduction in uncertainty.",
  fixed: "The same three numbers are used every time. The handwriting can still change.",
  random: "A seeded random choice from 512 triples. Replaying this episode reuses the same numbers.",
  manual: "Try 0, 0, 0. Every operation gives zero, so even a perfect answer tells you nothing."
};
const model = {
  episode: 0, count: 0, policy: "short_information", corrupt: false, reveal: false,
  custom: Array.from({length: 8}, () => [3, 4, 1])
};
let live, record, sequence = 0, stroke = 0;
function node(type, value, cls) {
  const el = document.createElement(type);
  if (value !== undefined) el.textContent = value;
  if (cls) el.className = cls;
  return el;
}
function options(id, values, format = String) {
  for (const value of values) byId(id).add(new Option(format(value), value));
}
async function api(endpoint, payload) {
  const response = await fetch("/api/lab/" + endpoint, payload ? {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)
  } : {});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed");
  return data;
}
function error(message) {
  byId("error").hidden = false;
  text("error", message);
}
function bar(container, label, ratio, value = pct(ratio), highlight = false) {
  const row = node("div", undefined, highlight ? "bar highlight" : "bar");
  const fill = node("progress");
  fill.setAttribute("aria-label", label);
  fill.value = ratio;
  row.append(node("span", label), fill, node("span", value));
  container.append(row);
}
function rows(id, items) {
  const target = byId(id).tBodies[0];
  target.replaceChildren();
  for (const item of items) {
    const row = target.insertRow();
    for (const value of item) row.insertCell().textContent = value;
  }
  return target;
}
function paint(canvas, pixels) {
  const ctx = canvas.getContext("2d");
  const size = canvas.width / 8;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  pixels.forEach((amount, idx) => {
    ctx.fillStyle = "rgba(223,212,255," + (.055 + .945 * amount / 16) + ")";
    ctx.fillRect((idx % 8) * size + 1, Math.floor(idx / 8) * size + 1, size - 2, size - 2);
  });
}
function renderQuestion(data) {
  const {count, policy, events, pair} = data;
  const done = count === 8;
  const event = events.at(-1);
  text("round", done ? "Last question" : "Question " + (count + 1) + " of 8");
  const previous = events[count - 1];
  byId("last").classList.toggle("answered", !!previous);
  text("last", previous ? "Reply " + count + " was " + previous.answer +
    (previous.corrupted ? " (altered)" : "") + "    ·    Uncertainty changed from " +
    previous.entropy_before.toFixed(2) + " to " + previous.entropy_after.toFixed(2) + " bits." :
    "Read left to right. Addition wraps within the reply range.");
  for (const [i, value] of event.operands.entries()) {
    text("op" + i, value);
    byId("abc"[i]).value = value;
  }
  pair.forEach(({pixels, digit, confidence}, i) => {
    const el = byId(i ? "right" : "left");
    paint(el, pixels);
    el.setAttribute("aria-label", "Digit read as " + digit + " with " + pct(confidence) + " probability");
    text(i ? "rprob" : "lprob", digit + " · " + pct(confidence, 0));
  });
  text("reply", done ? event.answer : "?");
  byId("manual").hidden = policy !== "manual" || done;
  text("gain", (done ? "Last expected gain " : "Expected gain ") + event.expected_gain_bits.toFixed(2) + " bits");
  text("progress", count + " / 8 replies");
  byId("steps").replaceChildren(...Array.from({length: 8}, (_, i) => node("span", "", i < count ? "filled" : "")));
  text("description", done ? "All eight replies recorded. Reveal the rule or try another strategy on the same episode." :
    "Reply range 0–" + (2 ** event.width - 1) + ". " + descriptions[policy]);
  byId("warning").hidden = !data.corrupt;
  byId("predicted").replaceChildren();
  event.predicted_answers.forEach((p, i) => bar(byId("predicted"), String(i), p));
  text("ask", done ? "Complete" : "Ask for an answer →");
}
function renderBeliefs(data) {
  const target = byId("matrix").tBodies[0];
  target.replaceChildren();
  data.matrix.forEach((row, i) => {
    const tr = target.insertRow();
    const digit = node("th", i);
    digit.scope = "row";
    tr.append(digit);
    row.forEach((p, j) => {
      const cell = tr.insertCell();
      cell.className = "p" + Math.min(5, Math.floor(6 * p));
      cell.textContent = p > .995 ? ">99%" : p < .005 ? "<1%" : pct(p, 0);
      cell.title = i + " → " + digits[j] + " · " + pct(p, 4);
      if (data.rule && data.rule[i] === j) cell.classList.add("true");
    });
  });
  text("confidence", pct(data.confidence));
  text("bits", data.uncertainty_bits.toFixed(2) + " bits");
  byId("reveal").setAttribute("aria-pressed", String(!!data.rule));
  text("reveal", data.rule ? "Hide rule" : "Reveal rule");
  byId("truth").hidden = !data.rule;
  text("truth", data.rule ? data.rule.map((op, i) => i + " → " + digits[op]).join("   ·   ") : "");
}
function renderDetails(data) {
  const past = data.events.slice(0, data.count);
  byId("history").hidden = !data.count;
  byId("history-note").hidden = !!data.count;
  const log = rows("history", past.map((e, i) => [i + 1, e.images.join(" · "), e.operands.join(", "),
    e.answer + " / " + e.width + "b" + (e.corrupted ? " (altered)" : ""), e.entropy_after.toFixed(2)]));
  if (past[0]?.corrupted) log.rows[0].className = "fail";
  const chart = byId("score");
  chart.replaceChildren();
  const delta = data.correct - data.control_correct;
  text("difference", delta ? (delta > 0 ? "+" : "−") + Math.abs(delta) + " correct" : "Tied");
  byId("difference").classList.toggle("negative", delta < 0);
  bar(chart, methods[data.policy], data.correct / data.cases, data.correct + " / " + data.cases, true);
  bar(chart, methods[data.control], data.control_correct / data.cases, data.control_correct + " / " + data.cases);
  text("reply-budget", "Raw reply bits used · " + data.reply_bits + " for " + methods[data.policy] + ", " +
    data.control_bits + " for " + methods[data.control] + ". The two strategies get the same number of replies.");
  const tests = rows("tests", data.tests.map((t, i) => [i + 1, t.digits.join(" · "), t.prediction, t.expected,
    t.prediction === t.expected ? "Correct" : "Miss"]));
  for (const row of tests.rows) row.cells[4].className = row.cells[4].textContent === "Correct" ? "good" : "fail";
}
async function refresh() {
  const current = ++sequence;
  for (const id of ["ask", "undo", "finish", "export"]) byId(id).disabled = true;
  byId("live").setAttribute("aria-busy", "true");
  text("connection", "Calculating…");
  byId("episode").value = model.episode;
  try {
    const data = await api("trial", model);
    if (current !== sequence) return;
    renderQuestion(data);
    renderBeliefs(data);
    renderDetails(data);
    live = data;
    byId("ask").disabled = byId("finish").disabled = data.count === 8;
    byId("undo").disabled = !data.count;
    byId("export").disabled = false;
    text("connection", "Local CPU online");
    byId("connection").classList.add("ready");
    if (byId("error").dataset.failed === "trial") byId("error").hidden = true;
  } catch (e) {
    if (current !== sequence) return;
    text("connection", "Check runtime");
    byId("connection").classList.remove("ready");
    byId("error").dataset.failed = "trial";
    error("Live calculation failed. Restart to retry. " + e.message);
  } finally {
    if (current === sequence) byId("live").setAttribute("aria-busy", "false");
  }
}
function advance(count) {
  model.count = count;
  refresh();
}
function episode(index) {
  model.episode = (index + 96) % 96;
  model.reveal = false;
  advance(0);
}
options("episode", Array.from({length: 96}, (_, i) => i), i => (i + 1) + " / 96");
byId("episode").onchange = e => episode(+e.target.value);
byId("next").onclick = () => episode(model.episode + 1);
byId("previous").onclick = () => episode(model.episode - 1);
byId("ask").onclick = () => advance(model.count + 1);
byId("finish").onclick = () => advance(8);
byId("undo").onclick = () => advance(model.count - 1);
byId("reset").onclick = () => episode(model.episode);
byId("policy").onchange = e => { model.policy = e.target.value; refresh(); };
byId("corrupt").onchange = e => { model.corrupt = e.target.checked; refresh(); };
byId("reveal").onclick = () => { model.reveal = !model.reveal; refresh(); };
for (const [i, id] of [..."abc"].entries()) {
  options(id, [0,1,2,3,4,5,6,7]);
  byId(id).onchange = e => {
    if (model.count < 8) model.custom[model.count][i] = +e.target.value;
    refresh();
  };
}
byId("export").onclick = () => {
  const el = node("a");
  const blob = new Blob([JSON.stringify(live, null, 2)], {type: "application/json"});
  el.href = URL.createObjectURL(blob);
  el.download = "axiom-" + live.episode + "-" + live.count + "-" + live.policy + ".json";
  el.click();
  setTimeout(() => URL.revokeObjectURL(el.href), 5000);
};
function compare() {
  if (!record) return;
  const alphabet = byId("alphabet").value, mode = byId("noise").value;
  const chart = byId("comparison");
  chart.replaceChildren();
  for (const name of ["short_information","information","short_count","fixed","cycle","random"]) {
    const score = record.metrics[alphabet][[mode, name, byId("budget").value].join("-")];
    bar(chart, methods[name], score.mean, pct(score.mean, 2), name === "short_information");
    if (name === "short_information") text("interval", "Gain · 4 has a 95% interval of " +
      score.ci95.map(v => pct(v, 2)).join(" to ") + " across paired seeds. Each seed has 96 episodes.");
  }
  const time = record.timings[alphabet];
  text("timing", "Choosing a question took " + time.short_information.toFixed(1) + " µs with four options and " +
    time.information.toFixed(1) + " µs with all 512. Timings cover selection only, using truthful replies and batches of 96.");
}
async function loadHistory() {
  try {
    record = await api("evidence");
    options("budget", record.queries);
    byId("budget").value = 2;
    for (const id of ["alphabet", "noise", "budget"]) byId(id).onchange = compare;
    compare();
    byId("menu").replaceChildren(...record.menu.map(t => node("code", t.join(" · "))));
    rows("ideal", record.horizons.filter(x => [0,1,2,3,4,8].includes(x.queries)).map(x => [
      x.queries, pct(x.four_probe_correct / x.denominator, 3), pct(x.accuracy, 3),
      pct(x.without_tie_break_correct / x.denominator, 3)]));
    const p = record.primary;
    text("negative", "At 128 answers on digits 0–3, targeted questions changed recognition by " +
      (p.mean * 100).toFixed(3) + " percentage points relative to random ones. Across " + p.n + " seeds, targeted training won " +
      p.wins + ", tied " + p.ties + " and lost " + p.losses + ".");
    const s = record.shift;
    text("sensor", "On the separate synthetic sensor task, removing the original vote raised shifted accuracy from " +
      pct(s.before.mean, 2) + " to " + pct(s.same_memory.mean, 2) +
      ". A bank of separate contexts retained " + pct(s.bank.mean, 2) + " on that shift after two more changes.");
  } catch (e) { error("Saved evidence unavailable. " + e.message); }
}

const pad = byId("pad");
const ink = document.createElement("canvas");
ink.width = ink.height = 32;
const pen = ink.getContext("2d", {willReadFrequently:true});
pen.lineCap = "round";
pen.lineJoin = "round";
pen.lineWidth = 4;
let active = null;
function bitmap() {
  const data = pen.getImageData(0, 0, 32, 32).data;
  const values = Array(64).fill(0);
  for (let i = 0; i < 1024; ++i) values[Math.floor(i/128)*8 + Math.floor((i%32)/4)] += data[4*i+3] / 255;
  return values.map(Math.round);
}
function clearPad() {
  stroke++;
  active = null;
  pen.clearRect(0, 0, 32, 32);
  paint(pad, bitmap());
  text("readout", "Draw a 0, 1, 2 or 3");
  byId("ink").replaceChildren();
}
async function recognise(image) {
  const request = ++stroke;
  if (!image.some(Boolean)) return clearPad();
  paint(pad, image);
  try {
    const result = await api("classify", {image});
    if (stroke !== request) return;
    text("readout", "Model reads " + result.digit);
    byId("ink").replaceChildren();
    result.probabilities.forEach((p,i) => bar(byId("ink"), String(i), p, pct(p), i === result.digit));
  } catch (e) { if (stroke === request) error(e.message); }
}
function draw(e) {
  if (e.pointerId !== active) return;
  const rect = pad.getBoundingClientRect();
  const x = (e.clientX - rect.left)*32/rect.width, y = (e.clientY - rect.top)*32/rect.height;
  pen.lineTo(x, y);
  pen.stroke();
  pen.beginPath();
  pen.moveTo(x, y);
  paint(pad, bitmap());
}
pad.onpointerdown = e => {
  active = e.pointerId;
  stroke++;
  pad.setPointerCapture(active);
  pen.beginPath();
  const rect = pad.getBoundingClientRect();
  pen.moveTo((e.clientX - rect.left)*32/rect.width + .01, (e.clientY - rect.top)*32/rect.height);
  draw(e);
};
pad.onpointermove = draw;
pad.onpointerup = pad.onpointercancel = e => {
  if (active !== e.pointerId) return;
  active = null;
  recognise(bitmap());
};
byId("clear").onclick = clearPad;
byId("sample").onclick = () => {
  if (live) {
    clearPad();
    recognise(live.pair[0].pixels);
  }
};
clearPad();
refresh();
loadHistory();
