// Model lab: 4 views (ablations, A vs B, models, leaderboard), one page per model, and the editor of a fork.

import { breakdownHtml, compareLossCharts, forecastChart, lossCharts, sparkline } from "./charts.js";
import { Diagram } from "./diagram.js";
import { KIND_LABEL, configJson, copyText, esc, fixed, hideTip, num, params, share, showTip, toast, wait, whole } from "./util.js";

const view = document.getElementById("view");
const STATIC_SITE = Boolean(window.__STATIC_SITE__);
const STATE_URL = STATIC_SITE ? "./api/state.json" : "/api/state";
const FORECASTS_URL = STATIC_SITE ? "./api/forecasts.json" : "/api/forecasts";
const DRAFTS = "model-lab.drafts";
const MODELS_VIEW = "model-lab.models";
const BOARD_VIEW = "model-lab.board";
const COMPARE = "model-lab.compare";
const store = {
  server: null,
  online: true,
  drafts: JSON.parse(localStorage.getItem(DRAFTS) || "{}"),
  boardView: loadSaved(BOARD_VIEW, { rows: "milestones", slice: "", metric: "crps", sort: "" }),
  modelsView: loadSaved(MODELS_VIEW, { layout: "matrix", sort: "", dir: 1, filters: ["trained"] }),
  compare: loadSaved(COMPARE, { a: null, b: null }),
};
if (store.boardView.metric !== "crps" && store.boardView.metric !== "mase") store.boardView.metric = "crps";
if (store.modelsView.sort === "msis") store.modelsView.sort = "";
let mounted = { update() {}, dispose() {} };

const BASELINE_NAMES = {
  naive: "Naive",
  seasonal_naive: "Seasonal naive",
  regression: "Regression",
  regression_arima: "Regression + ARIMA",
  sarima: "SARIMA",
  ets: "ETS",
};

const ACTIONS = {
  save: {
    label: "Save the config",
    hint: "so that it shows here",
    text: (id) => `Please save this config as model/configs/${id}.json, so that it shows in the model lab.`,
  },
  implement: {
    label: "Implement it",
    hint: "PyTorch module + parameter check",
    text: (id, count) =>
      `Please save this config as model/configs/${id}.json, build it in learn/model.py from the config, ` +
      `and check that the PyTorch parameter count is ${whole(count)}.`,
  },
  train: {
    label: "Implement, train, score",
    hint: "losses to data/runs, scores to data/results",
    text: (id, count) =>
      `Please save this config as model/configs/${id}.json, build it in learn/model.py (PyTorch parameter ` +
      `count ${whole(count)}), train it, log the losses to data/runs/${id}/train.jsonl, and score it like ` +
      `the baselines into data/results/.`,
  },
};

const ICON = {
  fork: `<svg class="icon" viewBox="0 0 16 16" aria-hidden="true"><circle cx="4" cy="3.2" r="1.7"/><circle cx="4" cy="12.8" r="1.7"/><circle cx="12" cy="5" r="1.7"/><path d="M4 5v6.1M12 6.8c0 3.4-4.4 2.6-7.2 4.4"/></svg>`,
  copy: `<svg class="icon" viewBox="0 0 16 16" aria-hidden="true"><rect x="5.5" y="5.5" width="8.5" height="8.5" rx="2"/><path d="M10.5 5.5V3.6A1.6 1.6 0 0 0 8.9 2H3.6A1.6 1.6 0 0 0 2 3.6v5.3a1.6 1.6 0 0 0 1.6 1.6h1.9"/></svg>`,
  theme: `<svg class="icon" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6"/><path d="M8 2a6 6 0 0 0 0 12z" class="fill"/></svg>`,
};

// ---------- data ----------

const models = () => store.server?.models ?? [];
const findModel = (id) => models().find((model) => model.id === id);
const nameOf = (id) => findModel(id)?.name ?? BASELINE_NAMES[id] ?? id;
const blockType = (type) => store.server.schema.blocks.find((block) => block.type === type);
// The validation CRPS on the windows that the runs share: a run with its own windows was validated again.
const valOf = (model) => model.features?.val_shared ?? model.run?.best_val_loss ?? null;
// The GIFT-Eval rows are sorted by CRPS: the first of a model, ensembles aside, is its best inference.
const bestRow = (model) => store.server.gift_eval.find((row) => row.config === model.id && !row.inference.startsWith("ensemble"));
const inferenceName = (row) => (!row ? "—" : !row.inference ? "raw" : row.inference.startsWith("Q-Path") ? "Q-Path" : row.inference);

function inferenceLabel(row) {
  const ensemble = /^ensemble with Model (\d+)/.exec(row.inference);
  if (ensemble) return `Ens. M${ensemble[1]} · Q-Path`;
  return !row.inference ? "Raw" : row.inference.startsWith("Q-Path") ? "Q-Path" : "Tricks";
}

function saveDrafts() {
  localStorage.setItem(DRAFTS, JSON.stringify(store.drafts));
}

function loadSaved(key, defaults) {
  try {
    return { ...defaults, ...JSON.parse(localStorage.getItem(key) || "{}") };
  } catch {
    return { ...defaults };
  }
}

function status(model) {
  if (!model.arch.graph) return ["invalid", "invalid config"];
  if (model.run?.live) return ["training", "training"];
  if (model.gift_eval || model.scores) return ["scored", "scored"];
  if (model.run) return ["trained", "trained"];
  return ["config", "config only"];
}

const pill = ([kind, label]) => `<span class="pill ${kind}">${esc(label)}</span>`;

function sizesLine(config, features = null) {
  const layers = (config.blocks ?? [])
    .filter((block) => block.type === "transformer")
    .reduce((sum, block) => sum + (block.layers ?? 4), 0);
  const parts = [
    `ctx ${config.context_length ?? "—"}`,
    `p ${config.patch_length ?? "—"}`,
    `d ${config.d_model ?? "—"}`,
    `${layers}L`,
  ];
  if (features?.run) {
    parts.push(`synth ${features.synth ?? "0 %"}`);
    if (features.mixup === 0) parts.push("mixup 0");
    if (features.temperature != null && features.temperature !== 0.5) parts.push(`temp ${features.temperature}`);
    if (features.short_boost) parts.push("crop 25 %");
  }
  return parts.join(" · ");
}

function detailSpecsHtml(model) {
  const f = model.features;
  const c = model.config;
  const items = [
    ["ctx", c.context_length],
    ["H", c.max_horizon],
    ["patch", f ? patchText(f) : c.patch_length],
    ["d", c.d_model],
    ["layers", f?.layers],
    ...(f?.run
      ? [
          ["synth", f.synth ?? "0 %"],
          ["mixup", f.mixup ?? 0.2],
          ["temp", f.temperature ?? 0.5],
          ...(f.short_boost ? [["crop", "25 %"]] : []),
          ...(f.loss ? [["loss", f.loss]] : []),
        ]
      : []),
    ["steps", model.run ? kSteps(model.run.steps) : null],
  ].filter(([, value]) => value != null);
  return `<div class="spec-strip">${items.map(([k, v]) => `<span class="spec-chip"><small>${esc(k)}</small><b>${esc(String(v))}</b></span>`).join("")}</div>`;
}

function pickerLabel(model) {
  const f = model.features;
  if (!f) return model.name;
  const tags = [`p${model.config.patch_length ?? "—"}`, `ctx${f.context}`];
  if (f.d_model > 256) tags.push(`d${f.d_model}`);
  if (f.synth) tags.push(`synth ${f.synth}`);
  else if (f.run) tags.push("synth 0 %");
  if (f.mixup === 0) tags.push("mixup 0");
  if (f.temperature != null && f.temperature !== 0.5) tags.push(`temp ${f.temperature}`);
  if (f.short_boost) tags.push("crop+front-loss");
  if (model.run?.steps && model.run.steps > 8500) tags.push(kSteps(model.run.steps));
  return `${model.name} (${tags.join(", ")})`;
}

// The top-level blocks as a small tower of coloured bars.
function thumb(graph) {
  if (!graph) return "";
  let y = 2;
  const parts = [];
  for (const node of graph.rows.flat()) {
    const layers = node.kind === "attention" ? Math.min(node.graph?.rows[0]?.[0]?.repeat ?? 1, 8) : 0;
    const tall = layers ? 8 + 6 * layers : 11;
    parts.push(`<rect class="t k-${node.kind}" x="2" y="${y}" width="50" height="${tall}" rx="4"><title>${esc(node.label)}</title></rect>`);
    for (let index = 1; index < layers; index += 1) {
      const lineY = y + 4 + 6 * index;
      parts.push(`<line class="tl k-${node.kind}" x1="9" x2="45" y1="${lineY}" y2="${lineY}"/>`);
    }
    y += tall + 5;
  }
  return `<svg viewBox="0 0 54 ${y}" width="54" height="${y}" aria-hidden="true">${parts.join("")}</svg>`;
}

function timeAgo(time) {
  const seconds = Math.max(0, (Date.now() - time) / 1000);
  if (seconds < 60) return "just now";
  if (seconds < 3600) return `${Math.round(seconds / 60)} min ago`;
  if (seconds < 86400) return `${Math.round(seconds / 3600)} h ago`;
  return new Date(time).toLocaleDateString("en-GB", { day: "numeric", month: "short" });
}

// New models are numbered after the highest number in the repo and in the drafts: model-7, "Model 7".
function nextModelNumber() {
  const ids = [...models().map((model) => model.id), ...Object.keys(store.drafts)];
  return Math.max(0, ...ids.map((id) => Number(/^model-(\d+)$/.exec(id)?.[1] ?? 0))) + 1;
}

function forkModel(model) {
  if (!model) return;
  const number = nextModelNumber();
  const id = `model-${number}`;
  const { description, parent, ...config } = structuredClone(model.config);
  const now = Date.now();
  store.drafts[id] = {
    id,
    parent: model.id,
    config: { ...config, name: `Model ${number}` },
    notes: "",
    action: "implement",
    created: now,
    updated: now,
  };
  saveDrafts();
  location.hash = `#/edit/${encodeURIComponent(id)}`;
}

// ---------- shared view parts ----------

function statHtml(label, value, note = "", extra = "") {
  return `<div class="stat ${extra}"><span>${label}</span><b>${value}</b><small>${note}</small></div>`;
}

function inspectorHtml(name, arch, { node, level, copies }) {
  const total = arch.parameters;
  const subject = node ?? level;
  let head;
  if (!subject) {
    const blocks = arch.graph?.rows.length ?? 0;
    head = `<span class="chip">Model</span><h3>${esc(name)}</h3>
      <p class="dims"><code>${esc(arch.graph?.dims_in ?? "")}</code> → <code>${esc(arch.graph?.dims_out ?? "")}</code></p>
      <dl class="kv"><dt>Parameters</dt><dd><b>${whole(total)}</b></dd><dt>Blocks</dt><dd>${blocks}</dd></dl>`;
  } else {
    const count = node ? node.repeat * copies : copies;
    const inModel = subject.params * count;
    const parts = subject.graph?.rows.flat().length ?? 0;
    head = `<span class="chip k-${subject.kind}">${KIND_LABEL[subject.kind]}</span><h3>${esc(subject.label)}</h3>
      <p class="dims">output <code>${esc(subject.dims)}</code></p>
      <dl class="kv">
        <dt>Parameters</dt><dd>${count > 1 ? `${whole(subject.params)} × ${count} = ` : ""}<b>${whole(inModel)}</b>
          <small>${inModel ? `${share(inModel, total)} of the model` : "no weights"}</small></dd>
        ${subject.sub ? `<dt>Setup</dt><dd>${esc(subject.sub)}</dd>` : ""}
      </dl>
      ${subject.doc ? `<p class="doc">${esc(subject.doc)}</p>` : ""}
      ${node?.graph ? `<p class="hint">${parts} parts ›</p>` : ""}`;
  }
  return `<div class="insp-head">${head}</div>
    <div class="insp-foot"><h4>Parameters by kind</h4>${breakdownHtml(arch.breakdown, total)}</div>`;
}

function errorsHtml(errors) {
  if (!errors?.length) return "";
  return `<div class="alert" role="alert"><b>${errors.length} problem${errors.length > 1 ? "s" : ""} in this config</b>
    <ul>${errors.map((error) => `<li>${esc(error)}</li>`).join("")}</ul></div>`;
}

function missingHtml(what) {
  return `<section class="empty-page"><h1>Not found</h1><p><code>${esc(what)}</code></p><p><a class="btn" href="#/models">Models</a></p></section>`;
}

// ---------- models tab ----------

function modelCard(model) {
  const { arch, run } = model;
  return `<article class="card">
    <div class="thumb">${thumb(arch.graph)}</div>
    <div class="card-body">
      <div class="card-top"><h3><a class="stretch" href="#/model/${encodeURIComponent(model.id)}">${esc(model.name)}</a></h3>${pill(status(model))}</div>
      <p class="id">${esc(model.id)}${model.parent ? ` · from ${esc(model.parent)}` : ""}</p>
      <dl class="stats3">
        <div><dt>Parameters</dt><dd>${params(arch.parameters)}</dd></div>
        <div><dt>Best val loss</dt><dd>${fixed(run?.best_val_loss)}</dd></div>
        <div><dt>GIFT-Eval CRPS</dt><dd>${fixed(model.gift_eval?.crps)}</dd></div>
      </dl>
      <div class="spark-row">${run ? sparkline(run.points) : `<span class="muted">No training run yet</span>`}</div>
      <p class="sizes"><span>${esc(sizesLine(model.config, model.features))}</span>${pickButton(model.id)}</p>
    </div>
    <button type="button" class="icon-btn fork" data-fork="${esc(model.id)}" title="Edit as a new model"
      aria-label="Edit ${esc(model.name)} as a new model">${ICON.fork}</button>
  </article>`;
}

function draftCard(draft) {
  const summary = draft.summary ?? {};
  return `<article class="card draft">
    <div class="thumb">${thumb(summary.graph)}</div>
    <div class="card-body">
      <div class="card-top"><h3><a class="stretch" href="#/edit/${encodeURIComponent(draft.id)}">${esc(draft.config.name)}</a></h3>${pill(["draft", "draft"])}</div>
      <p class="id">${esc(draft.id)} · from ${esc(draft.parent)}</p>
      <dl class="stats3">
        <div><dt>Parameters</dt><dd>${params(summary.parameters)}</dd></div>
        <div><dt>Changes</dt><dd>${summary.changes ?? 0}</dd></div>
        <div><dt>Edited</dt><dd class="small">${timeAgo(draft.updated)}</dd></div>
      </dl>
      <div class="spark-row"><span class="muted">Local draft</span></div>
      <p class="sizes">${esc(sizesLine(draft.config))}</p>
    </div>
    <button type="button" class="icon-btn fork" data-drop="${esc(draft.id)}" title="Delete the draft"
      aria-label="Delete the draft ${esc(draft.config.name)}">✕</button>
  </article>`;
}

const modelOrder = (model) => (/^model-\d+$/.test(model.id) ? 0 : 1);

const FILTERS = [
  ["trained", "Trained only", (model) => Boolean(model.run)],
  ["patch-q", "Patch→Q", (model) => model.features?.input === "Patch" && model.features?.output === "Q"],
  ["bins", "Bins", (model) => model.features?.input === "Bins" || model.features?.output === "Bins"],
  ["causal", "Causal", (model) => model.features?.backbone === "Causal"],
  ["synth", "Synth > 0 %", (model) => Boolean(model.features?.synth)],
  ["l4", "L4", (model) => Boolean(model.features?.run?.startsWith("l4_"))],
];

// Buttons that set one choice: data-<name>="<value>" on each, aria-pressed on the current one.
function segHtml(name, options, current, label) {
  return `<div class="seg" role="group" aria-label="${esc(label)}">${options
    .map(([value, text]) => `<button type="button" data-${name}="${esc(value)}" aria-pressed="${value === current}">${esc(text)}</button>`)
    .join("")}</div>`;
}

function mountModels() {
  const render = () => {
    const ui = store.modelsView;
    const tests = FILTERS.filter(([key]) => ui.filters.includes(key)).map(([, , test]) => test);
    const all = [...models()].sort(byNumber);
    const list = all.filter((model) => tests.every((test) => test(model)));
    // Drafts have no run and no features: only the unfiltered cards show them.
    const drafts = ui.filters.length
      ? []
      : Object.values(store.drafts)
          .filter((draft) => !findModel(draft.id))
          .sort((a, b) => b.updated - a.updated);
    const filters = FILTERS.map(
      ([key, label]) => `<button type="button" class="fchip" data-filter="${key}" aria-pressed="${ui.filters.includes(key)}">${esc(label)}</button>`,
    ).join("");
    let body = `<p class="empty">No model.</p>`;
    if (ui.layout === "cards" && list.length + drafts.length) {
      body = `<div class="cards">${list.map(modelCard).join("")}${drafts.map(draftCard).join("")}</div>`;
    } else if (list.length) {
      body = matrixHtml(list, ui);
    }
    view.innerHTML = `
      <header class="view-head">
        <h1>Models</h1><span class="count">${list.length} / ${all.length}</span>
        ${segHtml("layout", [["matrix", "Matrix"], ["cards", "Cards"]], ui.layout, "Layout")}
      </header>
      <div class="filters" role="group" aria-label="Filters">${filters}</div>
      ${body}`;
  };
  render();
  const save = (change) => {
    store.modelsView = { ...store.modelsView, ...change };
    localStorage.setItem(MODELS_VIEW, JSON.stringify(store.modelsView));
    render();
  };
  const onClick = (event) => {
    const filter = event.target.closest("[data-filter]")?.dataset.filter;
    if (filter) {
      const { filters } = store.modelsView;
      return save({ filters: filters.includes(filter) ? filters.filter((key) => key !== filter) : [...filters, filter] });
    }
    const layout = event.target.closest("[data-layout]")?.dataset.layout;
    if (layout) return save({ layout });
    const column = event.target.closest("th[data-msort]");
    if (column) {
      const same = (store.modelsView.sort || "model") === column.dataset.msort;
      return save({ sort: column.dataset.msort, dir: same ? -store.modelsView.dir : 1 });
    }
    const fork = event.target.closest("[data-fork]");
    if (fork) return forkModel(findModel(fork.dataset.fork));
    const drop = event.target.closest("[data-drop]");
    if (drop) {
      delete store.drafts[drop.dataset.drop];
      saveDrafts();
      render();
      toast("Draft deleted.");
    }
  };
  view.addEventListener("click", onClick);
  return { update: render, dispose: () => view.removeEventListener("click", onClick) };
}

// ---------- leaderboard tab ----------

// "Milestones" keeps these published models and, for each milestone model, its best row without an ensemble.
const MILESTONE_BOARD = ["Chronos-2", "TimesFM-2.5", "sundial_base_128m", "chronos_bolt_small", "PatchTST", "Moirai_small", "Seasonal_Naive"];
const MILESTONE_MODELS = ["model-1", "model-4", "model-6", "model-20", "model-24", "model-30", "model-36", "model-37", "model-33", "model-34", "model-35"];
const SLICE_TABS = [
  ["", "All"],
  ["step", "Step size"],
  ["term", "Horizon"],
  ["variates", "Variates"],
  ["domain", "Domain"],
];
const METRIC_TABS = [
  ["crps", "CRPS"],
  ["mase", "MASE"],
];

function boardRows(rows, mode) {
  if (mode === "all") return rows;
  const best = new Map();
  for (const row of rows) {
    // The rows are sorted by CRPS: the first row of a model is its best.
    if (row.ours && MILESTONE_MODELS.includes(row.config) && !row.inference.startsWith("ensemble") && !best.has(row.config)) {
      best.set(row.config, row);
    }
  }
  return rows.filter((row) => (row.ours ? best.get(row.config) === row : MILESTONE_BOARD.includes(row.key)));
}

function sliceShareText(slices, kind, value) {
  const count = slices.configs?.[kind]?.[value];
  if (count == null) return "";
  const total = Object.values(slices.configs?.[kind] ?? {}).reduce((sum, n) => sum + n, 0) || 97;
  return `${Math.round((100 * count) / total)}%`;
}

function boardHtml(rows, slices, ui) {
  if (!rows.length) return `<p class="empty">No GIFT-Eval table.</p>`;
  const kind = slices.kinds?.[ui.slice]?.length ? ui.slice : "";
  // Columns: [id, header, value of a row]. A slice shows one column per value, with its share & configuration count.
  const columns = kind
    ? slices.kinds[kind].map((value) => [
        `v:${value}`,
        `${esc(value)}<br><small>${sliceShareText(slices, kind, value)}</small>`,
        (row) => slices.scores[row.key]?.[kind]?.[value]?.[ui.metric],
      ])
    : METRIC_TABS.map(([key, label]) => [key, label, (row) => row[key]]);
  const sortColumn = columns.find(([id]) => id === (kind ? ui.sort : ui.metric)) ?? columns[0];
  const sorted = [...rows].sort((a, b) => (sortColumn[2](a) ?? Infinity) - (sortColumn[2](b) ?? Infinity));
  const best = columns.map(([, , value]) => Math.min(...rows.map((row) => value(row) ?? Infinity)));
  const body = sorted
    .map((row, index) => {
      const name = row.ours ? `<a href="#/model/${encodeURIComponent(row.config)}">${esc(nameOf(row.config))}</a>` : esc(row.label);
      const cells = columns
        .map(([, , value], i) => {
          const score = value(row);
          return `<td class="num${score === best[i] ? " best" : ""}">${fixed(score)}</td>`;
        })
        .join("");
      const kinds = `${row.ours ? "ours" : ""}${row.key === "Seasonal_Naive" ? " ref" : ""}`;
      return `<tr class="${kinds}"><td class="rank">${index + 1}</td><td class="bname">${name}</td>
        <td>${row.ours ? `<span class="inf">${esc(inferenceLabel(row))}</span>` : ""}</td>${cells}
        <td class="c">${mark(row.zero_shot)}</td><td>${row.tokens ? (row.tokens === "bin" ? "Bin" : "Patch") : "—"}</td></tr>`;
    })
    .join("");
  const headers = columns
    .map(([id, label]) => {
      const active = id === sortColumn[0];
      return `<th class="num" data-bsort="${esc(id)}" aria-sort="${active ? "ascending" : "none"}">${label}${active ? " ↑" : ""}</th>`;
    })
    .join("");
  return `<div class="board-wrap"><table class="board"><thead><tr><th class="rank">#</th><th>Model</th><th>Inference</th>
    ${headers}<th class="c">Zero-shot</th><th>Tokens</th></tr></thead><tbody>${body}</tbody></table></div>`;
}

function mountLeaderboard() {
  const render = () => {
    const ui = store.boardView;
    const rows = boardRows(store.server.gift_eval, ui.rows);
    view.innerHTML = `
      <header class="view-head">
        <h1>Leaderboard</h1><span class="count">GIFT-Eval · 97 configs · ${rows.length} rows</span>
        ${segHtml("brows", [["milestones", "Milestones"], ["all", "All runs"]], ui.rows, "Rows")}
      </header>
      <div class="toolbar"><div class="seg-field"><span>Projection</span>${segHtml("bslice", SLICE_TABS, ui.slice, "Projection")}</div>
        <div class="seg-field"><span>Metric</span>${segHtml("bmetric", METRIC_TABS, ui.metric, "Metric")}</div></div>
      ${boardHtml(rows, store.server.gift_slices ?? {}, ui)}`;
  };
  render();
  const save = (change) => {
    store.boardView = { ...store.boardView, ...change };
    localStorage.setItem(BOARD_VIEW, JSON.stringify(store.boardView));
    render();
  };
  const onClick = (event) => {
    const target = event.target.closest("[data-brows], [data-bslice], [data-bmetric], th[data-bsort]");
    if (!target) return;
    const { brows, bslice, bmetric, bsort } = target.dataset;
    if (brows) save({ rows: brows });
    else if (bslice !== undefined) save({ slice: bslice, sort: "" });
    else if (bmetric) save({ metric: bmetric });
    else save(store.boardView.slice ? { sort: bsort } : { metric: bsort });
  };
  view.addEventListener("click", onClick);
  return { update: render, dispose: () => view.removeEventListener("click", onClick) };
}

// ---------- ablations tab ----------

// Controlled runs: [label, A, B], B changes the setting that the label names. A null label is the change of scale,
// written from the parameters and the steps. A = B compares the raw forecast with the best inference.
// M24 → M25 isolates the multipatch: Multipatch also sets ctx 2048 and H 512, which M24 has.
const STAGES = [
  {
    title: "Input/Output & Data",
    versus: ["model-4"],
    rows: [
      ["Bins→Bins", "model-4", "model-7"],
      ["Synth 10 % v2", "model-4", "model-11"],
      ["p16, no RoPE", "model-4", "model-14"],
      ["Causal decoder", "model-4", "model-15"],
      ["+RoPE", "model-4", "model-21"],
      ["p16 with RoPE", "model-21", "model-23"],
    ],
  },
  {
    title: "Phase, Time & Context",
    versus: ["model-21"],
    rows: [
      ["+Freq", "model-21", "model-18"],
      ["+Calendar frequencies", "model-18", "model-19"],
      ["+Conv", "model-21", "model-22"],
      ["ctx 2048 / H 512", "model-21", "model-24"],
    ],
  },
  {
    title: "Patch→Q + RoPE + Freq + Conv + Calendar, some other ideas",
    versus: ["model-29", "model-30"],
    rows: [
      ["ctx 4096", "model-29", "model-31"],
      ["p16", "model-29", "model-30"],
      ["+Multi-tokenizer (16/7/25)", "model-30", "model-36"],
      ["+Crop 25% + Front Loss", "model-30", "model-37"],
    ],
  },
  {
    title: "L4 Scaling & Inference",
    versus: [],
    rows: [
      [null, "model-30", "model-33"],
      ["1.45B data + Crop/Front Loss (55k)", "model-33", "model-34"],
      ["Q-Path + tricks", "model-34", "model-34"],
    ],
  },
];
const ABLATIONS = STAGES.flatMap((stage) => stage.rows);
const ARROW = { width: 260, height: 26, pad: 10 };

const millions = (count) => (count >= 1e6 ? `${(count / 1e6).toFixed(1)}M` : params(count));

function ablationLabel([label, idA, idB]) {
  if (label) return label;
  const [a, b] = [findModel(idA), findModel(idB)];
  const size = (model) => `${millions(model.arch.parameters)}/${kSteps(model.run?.steps)}`;
  return a && b ? `${size(a)} → ${size(b)}` : "Scale";
}

// The GIFT-Eval rows of an ablation: the raw rows of A and B, or the raw and the best row of one model.
const ablationRows = (a, b) => (a.id === b.id ? [a.gift_eval, bestRow(b)] : [a.gift_eval, b.gift_eval]);

// The largest CRPS change from A to B across the key slices (10S to long).
function keySlice(rowA, rowB) {
  const scores = store.server.gift_slices?.scores ?? {};
  const candidates = SLICE_ROWS.map(([kind, value]) => [
    value,
    scores[rowA.key]?.[kind]?.[value]?.crps,
    scores[rowB.key]?.[kind]?.[value]?.crps,
  ]);
  let key = null;
  for (const [label, first, second] of candidates) {
    if (first == null || second == null || !first) continue;
    const change = Math.abs((second - first) / first);
    if (!key || change > key.change) key = { label, first, second, change };
  }
  return key;
}

// The change of the GIFT CRPS from A to B, in %: lower is better.
const crpsChange = (first, second) => (100 * (second - first)) / first;
const signedPercent = (value) => (value > 0 ? `+${value}` : value < 0 ? `−${-value}` : "0");

// One scale for every arrow: 0 % at the start of each arrow, a grid line every 5 %.
function arrowScale(changes) {
  const low = Math.min(-5, Math.floor(Math.min(...changes) / 5) * 5);
  const high = Math.max(5, Math.ceil(Math.max(...changes) / 5) * 5);
  const x = (value) => ARROW.pad + ((value - low) / (high - low)) * (ARROW.width - 2 * ARROW.pad);
  const ticks = [];
  for (let tick = low; tick <= high; tick += 5) ticks.push(tick);
  return { x, ticks };
}

function arrowSvg(value, scale, index) {
  const [from, to] = [scale.x(0), scale.x(value)];
  const kind = value < -0.05 ? "good" : value > 0.05 ? "bad" : "flat";
  const dir = to >= from ? 1 : -1;
  const mid = ARROW.height / 2;
  const head = Math.min(9, Math.abs(to - from));
  const grid = scale.ticks
    .map((tick) => `<line class="g${tick === 0 ? " zero" : ""}" x1="${scale.x(tick)}" x2="${scale.x(tick)}" y1="2" y2="${ARROW.height - 2}"/>`)
    .join("");
  const mark =
    kind === "flat"
      ? `<circle class="head" cx="${from}" cy="${mid}" r="3"/>`
      : `<line class="shaft" x1="${from}" x2="${to - dir * head}" y1="${mid}" y2="${mid}" pathLength="1"/>
        <path class="head" d="M${to} ${mid}l${-dir * head} -5v10z"/>`;
  return `<svg class="abl-arrow ${kind}" viewBox="0 0 ${ARROW.width} ${ARROW.height}" width="${ARROW.width}" height="${ARROW.height}"
    style="--i: ${index}" aria-hidden="true">${grid}${mark}</svg>`;
}

function axisSvg(scale) {
  return `<svg class="abl-axis" viewBox="0 0 ${ARROW.width} 16" width="${ARROW.width}" height="16" aria-hidden="true">${scale.ticks
    .map((tick) => `<text x="${scale.x(tick)}" y="12" text-anchor="middle">${signedPercent(tick)}${tick === scale.ticks.at(-1) ? " %" : ""}</text>`)
    .join("")}</svg>`;
}

function ablationRowHtml({ label, a, b, rowA, rowB }, scale, index) {
  const same = a.id === b.id;
  const key = keySlice(rowA, rowB);
  const names = same ? `${a.name}: raw → ${inferenceLabel(rowB)}` : `${a.name} → ${b.name}`;
  const keyHtml = key
    ? `<span title="${esc(`${key.label}: ${fixed(key.first)} → ${fixed(key.second)}`)}"><b>${esc(key.label)}</b> ${deltaHtml(key.first, key.second)}</span>`
    : "—";
  return `<tr>
    <td class="var">${esc(label)}</td>
    <td class="ab" title="${esc(names)}">${esc(shortName(a))} → ${esc(shortName(b))}</td>
    <td class="num score">${fixed(rowA.crps)} → <b>${fixed(rowB.crps)}</b></td>
    <td class="arrow">${arrowSvg(crpsChange(rowA.crps, rowB.crps), scale, index)}</td>
    <td class="num">${same ? `<span class="delta">—</span>` : deltaHtml(valOf(a), valOf(b))}</td>
    <td class="num">${deltaHtml(rowA.crps, rowB.crps)}</td>
    <td class="ks">${keyHtml}</td>
    <td class="go"><a class="btn small" href="${compareHref(a.id, b.id)}">Compare →</a></td>
  </tr>`;
}

function mountAblations() {
  const render = () => {
    const stages = STAGES.map((stage) => ({
      ...stage,
      rows: stage.rows
        .map((row) => {
          const [a, b] = [findModel(row[1]), findModel(row[2])];
          const [rowA, rowB] = a && b ? ablationRows(a, b) : [];
          return rowA && rowB && rowA !== rowB ? { label: ablationLabel(row), a, b, rowA, rowB } : null;
        })
        .filter(Boolean),
    })).filter((stage) => stage.rows.length);
    const changes = stages.flatMap((stage) => stage.rows.map((row) => crpsChange(row.rowA.crps, row.rowB.crps)));
    const count = changes.length;
    const head = `<header class="view-head"><h1>Ablations</h1><span class="count">${count} A → B</span>
      <span class="abl-key"><i class="good"></i>B better<i class="bad"></i>B worse</span></header>`;
    if (!count) {
      view.innerHTML = `${head}<p class="empty">No scored pair.</p>`;
      return;
    }
    const scale = arrowScale(changes);
    let index = 0;
    const body = stages
      .map((stage, number) => {
        const controls = stage.versus.map(findModel).filter(Boolean);
        const versus = controls.length === 1 ? controls[0].name : controls.map(shortName).join(" / ");
        return `<tbody><tr class="stage"><th colspan="8"><span class="stage-n">Stage ${number + 1}</span><b>${esc(stage.title)}</b>
          ${versus ? `<small>vs ${esc(versus)}</small>` : ""}</th></tr>
          ${stage.rows.map((row) => ablationRowHtml(row, scale, index++)).join("")}</tbody>`;
      })
      .join("");
    view.innerHTML = `${head}
      <div class="abl-wrap"><table class="abl">
        <thead><tr><th>Variable</th><th>A → B</th><th class="num">GIFT CRPS</th><th class="axis">${axisSvg(scale)}</th>
          <th class="num">Δ Val</th><th class="num">Δ GIFT</th><th>Key slice</th><th><span class="sr">Compare</span></th></tr></thead>
        ${body}</table></div>`;
  };
  render();
  return { update: render, dispose() {} };
}

// ---------- one model ----------

function scoresHtml(model) {
  const rows = store.server.gift_eval.filter((row) => row.config === model.id);
  if (!rows.length) return `<p class="muted">Not scored</p>`;
  const cell = (row, key) => {
    const best = Math.min(...rows.map((item) => item[key] ?? Infinity));
    return `<td${row[key] === best ? ' class="best"' : ""}>${fixed(row[key])}</td>`;
  };
  const body = rows
    .map((row) => `<tr><td><span class="inf">${esc(inferenceLabel(row))}</span></td>${cell(row, "crps")}${cell(row, "mase")}</tr>`)
    .join("");
  return `<table class="scores"><thead><tr><th>Inference</th><th>CRPS</th><th>MASE</th></tr></thead><tbody>${body}</tbody></table>`;
}

function runMeta(run) {
  if (!run) return "";
  const last = run.last ?? {};
  const facts = [`${whole(run.steps)} steps`];
  if (last.lr != null) facts.push(`lr ${last.lr.toExponential(1)}`);
  if (last.elapsed_s != null) facts.push(`${Math.round(last.elapsed_s / 60)} min`);
  return `${run.live ? pill(["training", "live"]) : ""}<span class="muted">${facts.join(" · ")}</span>`;
}

function detailStats(model) {
  const { arch, run } = model;
  const raw = model.gift_eval;
  const best = bestRow(model);
  const val = valOf(model);
  const valNote = run ? `${kSteps(run.steps)} steps${val !== run.best_val_loss ? " · shared windows" : ""}` : "—";
  return [
    statHtml("Parameters", params(arch.parameters), whole(arch.parameters)),
    statHtml("Tokens", arch.future_tokens ? `${arch.tokens} + ${arch.future_tokens}` : `${arch.tokens}`, arch.future_tokens ? "context + future" : "context"),
    statHtml("Val CRPS", fixed(val, 4), valNote),
    statHtml("GIFT CRPS", fixed(raw?.crps), raw && best && best !== raw ? `${inferenceName(best)} ${fixed(best.crps)}` : raw ? "raw" : "—"),
    statHtml("MASE", fixed(raw?.mase), raw ? "raw" : "—"),
  ].join("");
}

// The ablations of the model first, then every other trained model.
function compareWithHtml(model) {
  const option = (a, b, label) => `<option value="${esc(`${encodeURIComponent(a)}/${encodeURIComponent(b)}`)}">${esc(label)}</option>`;
  const ablations = ABLATIONS.filter(([, a, b]) => a === model.id || b === model.id)
    .map((row) => {
      const other = findModel(row[1] === model.id ? row[2] : row[1]);
      return other ? option(row[1], row[2], `${shortName(other)} · ${ablationLabel(row)}`) : "";
    })
    .join("");
  const others = [...models()]
    .filter((other) => other.id !== model.id && other.run)
    .sort(byNumber)
    .map((other) => option(model.id, other.id, other.name))
    .join("");
  return `<label class="btn primary cmp-with">Compare with…<select data-compare-with aria-label="Compare ${esc(model.name)} with">
    <option value="" selected disabled>Compare with…</option>
    ${ablations ? `<optgroup label="Ablations">${ablations}</optgroup>` : ""}<optgroup label="Models">${others}</optgroup></select></label>`;
}

function mountDetail(id) {
  let model = findModel(id);
  if (!model) {
    view.innerHTML = missingHtml(id);
    return { update: () => findModel(id) && route(), dispose() {} };
  }
  view.innerHTML = `
    <nav class="trail"><a href="#/models">Models</a><span>/</span><span>${esc(shortName(model))}</span></nav>
    <header class="page-head">
      <div>
        <h1>${esc(model.name)}</h1>
        <p class="id">${esc(model.id)} <span id="pill"></span></p>
        <div id="specs"></div>
      </div>
      <div class="actions">
        <button type="button" class="btn" data-copy-train="${esc(model.id)}">${ICON.copy} Train cmd</button>
        <button type="button" class="btn" data-fork="${esc(model.id)}">${ICON.fork} Fork config</button>
        ${compareWithHtml(model)}
      </div>
    </header>
    <div class="statbar" id="statbar"></div>
    <div id="errors"></div>
    <section class="split">
      <div class="panel"><div class="panel-head"><h2>Architecture</h2></div><div id="diagram"></div></div>
      <aside class="panel inspector" id="inspector" aria-live="polite"></aside>
    </section>
    <section class="split even">
      <div class="panel"><div class="panel-head"><h2>Training</h2><div id="run-meta" class="run-meta"></div></div><div id="loss"></div></div>
      <div class="panel"><div class="panel-head"><h2>GIFT-Eval</h2></div><div id="scores"></div></div>
    </section>
    <details class="panel config"><summary>Config</summary><pre id="config-json"></pre></details>`;

  const inspector = document.getElementById("inspector");
  const diagram = new Diagram(document.getElementById("diagram"), {
    onInspect: (context) => {
      inspector.innerHTML = inspectorHtml(model.name, model.arch, context);
    },
  });
  const lossHost = document.getElementById("loss");
  const drawLoss = () => {
    if (model.run) lossCharts(lossHost, model.run);
    else lossHost.innerHTML = `<p class="muted">No training run</p>`;
  };
  let graphKey = "";
  const fill = () => {
    document.getElementById("specs").innerHTML = detailSpecsHtml(model);
    document.getElementById("statbar").innerHTML = detailStats(model);
    document.getElementById("errors").innerHTML = errorsHtml(model.arch.errors);
    document.getElementById("pill").innerHTML = pill(status(model));
    document.getElementById("run-meta").innerHTML = runMeta(model.run);
    document.getElementById("scores").innerHTML = scoresHtml(model);
    document.getElementById("config-json").textContent = configJson(model.config);
    const key = JSON.stringify(model.arch.graph);
    if (key !== graphKey) {
      graphKey = key;
      diagram.setRoot(model.arch.graph, model.name);
    }
    drawLoss();
  };
  fill();
  const resizer = new ResizeObserver(() => model.run && drawLoss());
  resizer.observe(lossHost);

  const onChange = (event) => {
    const select = event.target.closest("[data-compare-with]");
    if (select?.value) location.hash = `#/compare/${select.value}`;
  };
  const onClick = async (event) => {
    const fork = event.target.closest("[data-fork]");
    if (fork) return forkModel(findModel(fork.dataset.fork));
    const copyCmd = event.target.closest("[data-copy-train]");
    if (copyCmd) {
      const cmd = `uv run python -m model.train model/configs/${copyCmd.dataset.copyTrain}.json --data data/gep`;
      if (await copyText(cmd)) toast("Train command copied.");
    }
  };
  view.addEventListener("change", onChange);
  view.addEventListener("click", onClick);
  return {
    update() {
      const fresh = findModel(id);
      if (!fresh) return route();
      model = fresh;
      fill();
    },
    dispose() {
      diagram.dispose();
      resizer.disconnect();
      view.removeEventListener("change", onChange);
      view.removeEventListener("click", onClick);
    },
  };
}

// ---------- editor ----------

function withDefaults(block) {
  const type = blockType(block.type);
  if (!type) return block;
  return { type: block.type, ...Object.fromEntries(type.fields.map((field) => [field.name, block[field.name] ?? field.default])) };
}

function fileConfig(draft) {
  const { name, description, training, blocks = [], ...rest } = draft.config;
  const sizes = Object.fromEntries(store.server.schema.sizes.map((field) => [field.name, rest[field.name] ?? field.default]));
  const cleanTraining = training && Object.keys(training).length ? { training } : {};
  return { name, ...(description ? { description } : {}), parent: draft.parent, ...sizes, ...cleanTraining, blocks: blocks.map(withDefaults) };
}

function trainCommandText(id) {
  return [
    `uv run python -m model.train model/configs/${id}.json --data data/gep`,
    `uv run python -m eval.gifteval runs/${id}/best.pt --name ${id}_qpath --qpath 5 --flip --clamp-nonneg`,
  ].join("\n");
}

function valueText(value) {
  return typeof value === "string" ? value : JSON.stringify(value);
}

function blockSummary(block) {
  const type = blockType(block.type);
  const values = type?.fields.map((field) => `${field.name} ${valueText(block[field.name] ?? field.default)}`) ?? [];
  return `${block.type}${values.length ? ` (${values.join(", ")})` : ""}`;
}

// Changes from the parent config: sizes, then blocks matched by their type sequence (longest common subsequence).
function diffConfigs(before, after) {
  const changes = [];
  for (const field of store.server.schema.sizes) {
    const old = before[field.name] ?? field.default;
    const now = after[field.name] ?? field.default;
    if (old !== now) changes.push({ kind: "change", text: `${field.name}: ${old} → ${now}` });
  }
  const first = (before.blocks ?? []).map(withDefaults);
  const second = (after.blocks ?? []).map(withDefaults);
  const table = Array.from({ length: first.length + 1 }, () => new Array(second.length + 1).fill(0));
  for (let i = first.length - 1; i >= 0; i -= 1) {
    for (let j = second.length - 1; j >= 0; j -= 1) {
      table[i][j] = first[i].type === second[j].type ? table[i + 1][j + 1] + 1 : Math.max(table[i + 1][j], table[i][j + 1]);
    }
  }
  let i = 0;
  let j = 0;
  while (i < first.length || j < second.length) {
    if (i < first.length && j < second.length && first[i].type === second[j].type) {
      for (const field of blockType(second[j].type)?.fields ?? []) {
        if (first[i][field.name] !== second[j][field.name]) {
          changes.push({
            kind: "change",
            text: `block ${j + 1} ${second[j].type}: ${field.name} ${valueText(first[i][field.name])} → ${valueText(second[j][field.name])}`,
          });
        }
      }
      i += 1;
      j += 1;
    } else if (j < second.length && (i === first.length || table[i][j + 1] >= table[i + 1][j])) {
      changes.push({ kind: "add", text: `added block ${j + 1}: ${blockSummary(second[j])}` });
      j += 1;
    } else {
      changes.push({ kind: "remove", text: `removed block ${i + 1}: ${first[i].type}` });
      i += 1;
    }
  }
  return changes;
}

function promptText(draft, parent, description, changes) {
  const count = description?.parameters ?? 0;
  const lines = [
    `New model from the model lab: \`${draft.id}\` (${draft.config.name}), forked from \`${draft.parent}\`.`,
    "",
    `Changes from \`${draft.parent}\`:`,
    ...(changes.length ? changes.map((change) => `- ${change.text}`) : ["- none yet"]),
    "",
  ];
  if (parent) {
    const delta = count - parent.arch.parameters;
    const sign = delta >= 0 ? "+" : "−";
    lines.push(
      `The model lab counts ${whole(count)} parameters (${draft.parent}: ${whole(parent.arch.parameters)}, ` +
        `${sign}${share(Math.abs(delta), parent.arch.parameters)}).`,
    );
  } else {
    lines.push(`The model lab counts ${whole(count)} parameters.`);
  }
  if (description?.errors.length) {
    lines.push("", "The model lab reports these problems:", ...description.errors.map((error) => `- ${error}`));
  }
  lines.push("", ACTIONS[draft.action].text(draft.id, count));
  if (draft.notes.trim()) lines.push("", `My notes: ${draft.notes.trim()}`);
  lines.push("", "```json", configJson(fileConfig(draft)), "```");
  return lines.join("\n");
}

function fieldHtml(field, value, path) {
  const hint = field.hint ? ` title="${esc(field.hint)}"` : "";
  if (field.kind === "bool") {
    return `<label class="field toggle"${hint}><span>${esc(field.label)}</span>
      <input type="checkbox" role="switch" data-path="${path}" ${value ? "checked" : ""}><i aria-hidden="true"></i></label>`;
  }
  if (field.kind === "choice") {
    const options = field.choices.map((choice) => `<option ${choice === value ? "selected" : ""}>${esc(choice)}</option>`);
    return `<label class="field"${hint}><span>${esc(field.label)}</span><select data-path="${path}">${options.join("")}</select></label>`;
  }
  return `<label class="field"${hint}><span>${esc(field.label)}</span>
    <input type="number" inputmode="numeric" step="1" min="${field.min}" max="${field.max}" data-path="${path}" value="${value}"></label>`;
}

// With future tokens, the head must forecast one patch per token: keep its output patch on the patch length.
function followPatch(config, patch) {
  const blocks = config.blocks ?? [];
  if (!blocks.some((block) => block.type === "future_tokens")) return;
  const fieldDefault = (fields, name) => fields.find((field) => field.name === name).default;
  const previous = config.patch_length ?? fieldDefault(store.server.schema.sizes, "patch_length");
  const headDefault = fieldDefault(blockType("quantile_head").fields, "output_patch");
  blocks.forEach((block, index) => {
    if (block.type !== "quantile_head" || (block.output_patch ?? headDefault) !== previous) return;
    block.output_patch = patch;
    const input = document.querySelector(`[data-path="block.${index}.output_patch"]`);
    if (input) input.value = patch;
  });
}

function formHtml(draft) {
  const { schema } = store.server;
  const { blocks = [] } = draft.config;
  const blockHtml = (block, index) => {
    const type = blockType(block.type);
    if (!type) return `<li class="bcard"><b>Unknown block ${esc(block.type)}</b></li>`;
    const fields = type.fields.map((field) => fieldHtml(field, block[field.name] ?? field.default, `block.${index}.${field.name}`));
    return `<li class="bcard k-${type.kind}" data-index="${index}">
      <div class="bhead"><span class="num">${index + 1}</span><b>${esc(type.label)}</b>
        <span class="tools">
          <button type="button" data-move="-1" aria-label="Move ${esc(type.label)} up" ${index === 0 ? "disabled" : ""}>↑</button>
          <button type="button" data-move="1" aria-label="Move ${esc(type.label)} down" ${index === blocks.length - 1 ? "disabled" : ""}>↓</button>
          <button type="button" data-remove aria-label="Remove ${esc(type.label)}">✕</button>
        </span></div>
      ${fields.length ? `<div class="fields">${fields.join("")}</div>` : `<p class="muted small">No settings.</p>`}
    </li>`;
  };
  return `
    <label class="field wide"><span>Description</span>
      <input type="text" data-meta="description" value="${esc(draft.config.description ?? "")}" placeholder="What this model tries"></label>
    <h2>Sizes</h2>
    <div class="fields">${schema.sizes.map((field) => fieldHtml(field, draft.config[field.name] ?? field.default, `size.${field.name}`)).join("")}</div>
    <h2>Blocks <span class="count">${blocks.length}</span></h2>
    <ol class="blocks">${blocks.map(blockHtml).join("")}</ol>
    <div class="add-wrap">
      <button type="button" class="btn add" data-action="add-menu" aria-expanded="false">+ Add a block</button>
      <div class="menu" hidden>${schema.blocks
        .map(
          (type) => `<button type="button" data-add="${type.type}"><span class="chip k-${type.kind}">${KIND_LABEL[type.kind]}</span>
            <b>${esc(type.label)}</b><small>${esc(type.doc)}</small></button>`,
        )
        .join("")}</div>
    </div>`;
}

function mountEditor(draftId) {
  let draft = store.drafts[draftId];
  if (!draft) {
    view.innerHTML = missingHtml(draftId);
    return { update() {}, dispose() {} };
  }
  const parent = findModel(draft.parent);
  let description = null;
  view.innerHTML = `
    <nav class="trail"><a href="#/models">Models</a><span>/</span>${parent ? `<a href="#/model/${encodeURIComponent(parent.id)}">${esc(parent.name)}</a><span>/</span>` : ""}<span>New model</span></nav>
    <header class="page-head">
      <div class="grow">
        <p class="eyebrow">Draft</p>
        <input id="f-name" class="title-input" value="${esc(draft.config.name)}" aria-label="Model name" spellcheck="false">
        <p class="id"><label>id <input id="f-id" class="id-input" value="${esc(draft.id)}" spellcheck="false"
          aria-label="Model id: the file name in model/configs"></label><span id="id-problem" class="problem"></span>
          · forked from <a href="#/model/${encodeURIComponent(draft.parent)}">${esc(parent?.name ?? draft.parent)}</a></p>
      </div>
      <div class="actions"><button type="button" class="btn danger" data-action="delete">Delete draft</button></div>
    </header>
    <div class="editor">
      <form class="panel form" id="form" autocomplete="off"></form>
      <div class="preview">
        <div class="statbar" id="statbar"></div>
        <div id="errors"></div>
        <section class="split">
          <div class="panel">
            <div class="panel-head"><h2>Architecture</h2></div>
            <div id="diagram"></div>
          </div>
          <aside class="panel inspector" id="inspector" aria-live="polite"></aside>
        </section>
        <section class="split even">
          <div class="panel"><div class="panel-head"><h2>Changes</h2><span class="hint">from ${esc(draft.parent)}</span></div><ul class="changes" id="changes"></ul></div>
          <div class="panel prompt-panel">
            <div class="panel-head"><h2>Save &amp; Train</h2></div>
            <div class="fields">
              <label class="field"><span>Steps</span><input type="number" step="500" min="1" data-train="steps" value="${esc(String(draft.config.training?.steps ?? 8000))}"></label>
              <label class="field"><span>Batch size</span><input type="number" step="16" min="1" data-train="batch_size" value="${esc(String(draft.config.training?.batch_size ?? 256))}"></label>
              <label class="field"><span>LR</span><input type="number" step="0.0001" min="0.00001" data-train="lr" value="${esc(String(draft.config.training?.lr ?? 0.001))}"></label>
              <label class="field"><span>Crop prob</span><input type="number" step="0.05" min="0" max="1" data-train="crop_prob" value="${esc(String(draft.config.training?.crop_prob ?? 0.25))}"></label>
              <label class="field"><span>Front loss</span><input type="number" step="0.1" min="0" max="2" data-train="horizon_weight" value="${esc(String(draft.config.training?.horizon_weight ?? 0.5))}"></label>
              <label class="field"><span>Synth prob</span><input type="number" step="0.05" min="0" max="1" data-train="synth_prob" value="${esc(String(draft.config.training?.synth_prob ?? 0))}"></label>
            </div>
            <pre class="prompt" id="prompt"></pre>
            <div class="prompt-actions">
              <button type="button" class="btn primary big" data-action="save-config">Save to model/configs/${esc(draft.id)}.json</button>
              <button type="button" class="btn" data-action="copy-cmd">${ICON.copy} Copy train cmd</button>
            </div>
          </div>
        </section>
      </div>
    </div>`;

  const form = document.getElementById("form");
  const inspector = document.getElementById("inspector");
  let lastContext = { node: null, level: null, copies: 1 };
  const diagram = new Diagram(document.getElementById("diagram"), {
    onInspect: (context) => {
      lastContext = context;
      if (description?.graph) inspector.innerHTML = inspectorHtml(draft.config.name, description, context);
    },
  });

  const persist = () => {
    draft.updated = Date.now();
    store.drafts[draft.id] = draft;
    saveDrafts();
  };

  const paint = () => {
    const changes = parent ? diffConfigs(parent.config, draft.config) : [];
    const count = description?.parameters ?? 0;
    let delta = "";
    if (parent && description?.graph) {
      const difference = count - parent.arch.parameters;
      const sign = difference > 0 ? "+" : difference < 0 ? "−" : "±";
      delta = `${sign}${share(Math.abs(difference), parent.arch.parameters)} vs ${esc(parent.id)}`;
    }
    document.getElementById("statbar").innerHTML = [
      statHtml("Parameters", description?.graph ? params(count) : "—", delta || whole(count)),
      statHtml("Tokens", description?.future_tokens ? `${description.tokens} + ${description.future_tokens}` : `${description?.tokens ?? "—"}`, description?.future_tokens ? "context + future" : "context"),
      statHtml("Blocks", `${draft.config.blocks?.length ?? 0}`, "top level"),
      statHtml("Changes", `${changes.length}`, `from ${esc(draft.parent)}`),
      statHtml("Problems", `${description?.errors.length ?? 0}`, description?.errors.length ? "to fix" : "none", description?.errors.length ? "bad" : "good"),
    ].join("");
    document.getElementById("errors").innerHTML = errorsHtml(description?.errors);
    if (description?.graph) diagram.setRoot(description.graph, draft.config.name);
    diagram.host.classList.toggle("stale", !description?.graph);
    if (description?.graph) inspector.innerHTML = inspectorHtml(draft.config.name, description, lastContext);
    document.getElementById("changes").innerHTML = changes.length
      ? changes.map((change) => `<li class="${change.kind}"><span aria-hidden="true">${{ add: "+", remove: "−", change: "~" }[change.kind]}</span>${esc(change.text)}</li>`).join("")
      : `<li class="none">No change.</li>`;
    document.getElementById("prompt").textContent = trainCommandText(draft.id);
    const saveBtn = view.querySelector('[data-action="save-config"]');
    if (saveBtn) {
      saveBtn.textContent = `Save to model/configs/${draft.id}.json`;
      saveBtn.disabled = Boolean(description?.errors?.length);
    }
    draft.summary = { parameters: count, graph: description?.graph ?? null, changes: changes.length };
    persist();
  };

  let timer;
  let request = 0;
  const refresh = async () => {
    if (STATIC_SITE) {
      paint();
      return;
    }
    const mine = ++request;
    try {
      const response = await fetch("/api/describe", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(draft.config),
      });
      if (!response.ok) throw new Error(await response.text());
      const result = await response.json();
      if (mine !== request) return;
      description = result;
      paint();
    } catch (error) {
      toast(`The server did not answer: ${error.message}`);
    }
  };
  const schedule = () => {
    clearTimeout(timer);
    timer = setTimeout(refresh, 140);
  };
  const renderForm = () => {
    form.innerHTML = formHtml(draft);
  };
  renderForm();
  refresh();

  form.addEventListener("submit", (event) => event.preventDefault());
  form.addEventListener("input", (event) => {
    const meta = event.target.dataset.meta;
    if (meta) {
      draft.config[meta] = event.target.value;
      persist();
      return schedule();
    }
    const path = event.target.dataset.path;
    if (!path) return;
    const input = event.target;
    let value = input.value;
    if (input.type === "checkbox") value = input.checked;
    if (input.type === "number") {
      value = Number(input.value);
      if (input.value === "" || !Number.isInteger(value)) return;
    }
    const [scope, first, second] = path.split(".");
    if (scope === "size" && first === "patch_length") followPatch(draft.config, value);
    if (scope === "size") draft.config[first] = value;
    else draft.config.blocks[Number(first)][second] = value;
    persist();
    schedule();
  });
  form.addEventListener("click", (event) => {
    const blocks = draft.config.blocks;
    const card = event.target.closest(".bcard");
    const index = card ? Number(card.dataset.index) : -1;
    const move = event.target.closest("[data-move]");
    const menu = form.querySelector(".menu");
    if (move) {
      const target = index + Number(move.dataset.move);
      [blocks[index], blocks[target]] = [blocks[target], blocks[index]];
    } else if (event.target.closest("[data-remove]")) {
      blocks.splice(index, 1);
    } else if (event.target.closest('[data-action="add-menu"]')) {
      menu.hidden = !menu.hidden;
      event.target.closest("button").setAttribute("aria-expanded", String(!menu.hidden));
      return;
    } else if (event.target.closest("[data-add]")) {
      const type = blockType(event.target.closest("[data-add]").dataset.add);
      const block = { type: type.type, ...Object.fromEntries(type.fields.map((field) => [field.name, field.default])) };
      const at = blocks.at(-1)?.type === "quantile_head" ? blocks.length - 1 : blocks.length;
      blocks.splice(at, 0, block);
      renderForm();
      form.querySelector(`.bcard[data-index="${at}"]`)?.classList.add("fresh");
      persist();
      return schedule();
    } else {
      return;
    }
    renderForm();
    persist();
    schedule();
  });

  const name = document.getElementById("f-name");
  name.addEventListener("input", () => {
    draft.config.name = name.value;
    persist();
    schedule();
  });
  const idInput = document.getElementById("f-id");
  idInput.addEventListener("input", () => {
    const value = idInput.value.trim();
    let problem = "";
    if (!/^[a-z0-9][a-z0-9-]{0,62}$/.test(value)) problem = "use a-z, 0-9 and -";
    else if (value !== draft.id && (findModel(value) || store.drafts[value])) problem = "this id is taken";
    document.getElementById("id-problem").textContent = problem;
    if (problem || value === draft.id) return;
    delete store.drafts[draft.id];
    draft.id = value;
    persist();
    history.replaceState(null, "", `#/edit/${encodeURIComponent(value)}`);
    schedule();
  });
  const onTrainInput = (event) => {
    const key = event.target.dataset?.train;
    if (!key) return;
    const value = Number(event.target.value);
    if (event.target.value === "" || !Number.isFinite(value)) return;
    draft.config.training = { ...(draft.config.training ?? {}), [key]: value };
    persist();
    paint();
  };
  view.addEventListener("input", onTrainInput);
  const onClick = async (event) => {
    const action = event.target.closest("[data-action]")?.dataset.action;
    if (action === "save-config") {
      if (STATIC_SITE) {
        toast("Static preview: download/copy JSON or run locally with `uv run python -m app` to save.");
        return;
      }
      try {
        const res = await fetch("/api/configs", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ id: draft.id, config: fileConfig(draft) }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error((data.errors ?? [data]).join("; "));
        delete store.drafts[draft.id];
        saveDrafts();
        toast(`Saved ${data.path}`);
        await poll();
        location.hash = `#/model/${encodeURIComponent(data.id)}`;
      } catch (error) {
        toast(`Save failed: ${error.message}`);
      }
    }
    if (action === "copy-cmd") {
      if (await copyText(`uv run python -m model.train model/configs/${draft.id}.json --data data/gep`)) {
        toast("Train command copied.");
      }
    }
    if (action === "delete" && confirm(`Delete the draft ${draft.config.name}?`)) {
      delete store.drafts[draft.id];
      saveDrafts();
      location.hash = "#/models";
    }
  };
  const closeMenu = (event) => {
    if (!event.target.closest(".add-wrap")) form.querySelector(".menu")?.setAttribute("hidden", "");
  };
  view.addEventListener("click", onClick);
  document.addEventListener("click", closeMenu);
  return {
    update() {},
    dispose() {
      clearTimeout(timer);
      diagram.dispose();
      view.removeEventListener("input", onTrainInput);
      view.removeEventListener("click", onClick);
      document.removeEventListener("click", closeMenu);
    },
  };
}

// ---------- A vs B: selection, ablation matrix, compare page ----------

const SIDES = { a: "A · control", b: "B · treatment" };
const compareHref = (a, b) => `#/compare/${encodeURIComponent(a ?? "")}/${encodeURIComponent(b ?? "")}`;
const shortName = (model) => /^M\d+(?= · )/.exec(model.name)?.[0] ?? model.name;
const byNumber = (x, y) => modelOrder(x) - modelOrder(y) || x.id.localeCompare(y.id, "en", { numeric: true });
const tag = (side) => `<i class="tag is-${side}">${side.toUpperCase()}</i>`;

function pickState(id) {
  return store.compare.a === id ? "a" : store.compare.b === id ? "b" : "";
}

const pickLabel = (slot, variant) => (slot ? `${slot.toUpperCase()}${variant === "row" ? "" : " ✓"}` : variant === "row" ? "+" : "Compare");

function pickButton(id, variant = "card") {
  const slot = pickState(id);
  return `<button type="button" class="pick pick-${variant}${slot ? ` on-${slot}` : ""}" data-pick-model="${esc(id)}"
    data-variant="${variant}" aria-pressed="${Boolean(slot)}" aria-label="Compare ${esc(nameOf(id))}"
    title="Pick for A vs B">${pickLabel(slot, variant)}</button>`;
}

function syncPicks() {
  for (const button of document.querySelectorAll("[data-pick-model]")) {
    const slot = pickState(button.dataset.pickModel);
    button.classList.toggle("on-a", slot === "a");
    button.classList.toggle("on-b", slot === "b");
    button.setAttribute("aria-pressed", String(Boolean(slot)));
    button.textContent = pickLabel(slot, button.dataset.variant);
    button.closest("tr")?.classList.toggle("row-a", slot === "a");
    button.closest("tr")?.classList.toggle("row-b", slot === "b");
  }
}

function setCompare(next) {
  store.compare = next;
  localStorage.setItem(COMPARE, JSON.stringify(next));
  renderCompareBar();
}

// The first pick is A, the second B; a third replaces B. A picked model is unpicked.
function togglePick(id) {
  const { a, b } = store.compare;
  if (a === id) setCompare({ a: null, b });
  else if (b === id) setCompare({ a, b: null });
  else if (!a) setCompare({ a: id, b });
  else setCompare({ a, b: id });
}

// The bar shows on the pages that pick models: the models tab and a model page.
function renderCompareBar() {
  const bar = document.getElementById("compare-bar");
  const { a, b } = store.compare;
  const page = location.hash.split("/")[1] ?? "";
  const show = Boolean(store.server && (a || b) && (page === "models" || page === "model"));
  bar.hidden = !show;
  document.body.classList.toggle("has-cbar", show);
  document.querySelector('[data-view="compare"]').href = a && b ? compareHref(a, b) : "#/compare";
  syncPicks();
  if (!show) return;
  const slot = (side, id) =>
    id
      ? `<span class="slot is-${side}">${tag(side)}<b title="${esc(nameOf(id))}">${esc(nameOf(id))}</b>
          <button type="button" data-unpick="${side}" aria-label="Remove ${esc(nameOf(id))}">✕</button></span>`
      : `<span class="slot is-${side} empty">${tag(side)}<b>pick a model</b></span>`;
  bar.innerHTML = `${slot("a", a)}<span class="vs">vs</span>${slot("b", b)}
    ${a && b ? `<a class="btn primary" href="${compareHref(a, b)}">Compare →</a>` : `<button type="button" class="btn primary" disabled>Compare →</button>`}
    <button type="button" class="btn" data-action="reset-compare">Reset</button>`;
}

// Change of B relative to A, in %. Lower is better unless `neutral`: green when B improves A.
function deltaHtml(a, b, neutral = false) {
  if (a == null || b == null || !Number.isFinite(a) || !Number.isFinite(b) || a === 0) return `<span class="delta">—</span>`;
  const change = (100 * (b - a)) / Math.abs(a);
  const flat = Math.abs(change) < 0.05;
  const kind = neutral || flat ? "" : change < 0 ? "good" : "bad";
  const sign = flat ? "±" : change > 0 ? "+" : "−";
  return `<span class="delta ${kind}">${sign}${Math.abs(change).toFixed(1)} %</span>`;
}

const ioOf = (features) => (features?.input && features?.output ? `${features.input}→${features.output}` : null);
const kSteps = (steps) => (steps == null ? "—" : steps >= 1000 ? `${+(steps / 1000).toFixed(1)}k` : String(steps));
const mark = (value) => (value ? `<span class="yes" aria-label="yes">✓</span>` : `<span class="dash" aria-label="no">—</span>`);
const patchText = (features) => (features.patches === "Multipatch" ? "8/16/32" : features.patches.replace(" Coprime", "").replace(" + ", "+"));
const synthText = (features) => (features?.run ? (features.synth ?? "0 %") : null);
const cropText = (features) => (features?.run ? (features.short_boost ? "25 %" : "—") : null);
const BACKBONE_KIND = { "Encoder+Future": "k-mlp", Causal: "k-output", Flatten: "k-norm", Encoder: "k-op" };
const badge = (value) => (value ? `<span class="badge ${BACKBONE_KIND[value] ?? "k-op"}">${esc(value)}</span>` : "—");

// [key, header, value for sorting, cell html]; `num` aligns right, `best` bolds the lowest value.
const MATRIX_COLUMNS = [
  { key: "backbone", label: "Backbone", value: (m) => m.features?.backbone, cell: (m) => badge(m.features?.backbone) },
  { key: "io", label: "In→Out", value: (m) => ioOf(m.features), cell: (m) => esc(ioOf(m.features) ?? "—") },
  { key: "patches", label: "Patch", value: (m) => m.features?.patches, cell: (m) => esc(m.features ? patchText(m.features) : "—") },
  {
    key: "ctx",
    label: "Ctx/H",
    value: (m) => (m.features ? m.features.context * 1e5 + m.features.horizon : null),
    cell: (m) => (m.features ? `${m.features.context}/${m.features.horizon}` : "—"),
  },
  { key: "rope", label: "RoPE", value: (m) => m.features?.rope, cell: (m) => mark(m.features?.rope) },
  { key: "freq", label: "Freq", value: (m) => m.features?.freq, cell: (m) => mark(m.features?.freq) },
  { key: "calendar", label: "Calendar", value: (m) => m.features?.calendar, cell: (m) => mark(m.features?.calendar) },
  { key: "conv1d", label: "Conv", value: (m) => m.features?.conv1d, cell: (m) => mark(m.features?.conv1d) },
  { key: "scaling", label: "Scaling", value: (m) => m.features?.scaling, cell: (m) => esc(m.features?.scaling ?? "—") },
  { key: "synth", label: "Synth", value: (m) => synthText(m.features), cell: (m) => esc(synthText(m.features) ?? "—") },
  {
    key: "mixup",
    label: "Mixup",
    value: (m) => (m.features?.run ? m.features.mixup : null),
    cell: (m) => (m.features?.run ? esc(String(m.features.mixup ?? 0.2)) : "—"),
    num: true,
  },
  {
    key: "temp",
    label: "Temp",
    value: (m) => (m.features?.run ? m.features.temperature : null),
    cell: (m) => (m.features?.run ? esc(String(m.features.temperature ?? 0.5)) : "—"),
    num: true,
  },
  { key: "crop", label: "Crop", value: (m) => cropText(m.features), cell: (m) => esc(cropText(m.features) ?? "—"), num: true },
  { key: "params", label: "Params", value: (m) => m.arch.parameters || null, cell: (m) => params(m.arch.parameters || null), num: true },
  { key: "steps", label: "Steps", value: (m) => m.run?.steps, cell: (m) => kSteps(m.run?.steps), num: true },
  { key: "val", label: "Val", value: valOf, cell: (m) => fixed(valOf(m), 4), num: true, best: true },
  { key: "crps", label: "CRPS", value: (m) => m.gift_eval?.crps, num: true, best: true },
  { key: "mase", label: "MASE", value: (m) => m.gift_eval?.mase, num: true, best: true },
];

// Missing values go last in both directions; ties keep the model order.
function sortModels(list, value, dir) {
  return [...list].sort((x, y) => {
    const [first, second] = [value(x), value(y)];
    if (first == null || second == null) return (first == null) - (second == null) || byNumber(x, y);
    let order;
    if (typeof first === "number") order = first - second;
    else if (typeof first === "boolean") order = Number(second) - Number(first);
    else order = String(first).localeCompare(String(second), "en", { numeric: true });
    return dir * order || byNumber(x, y);
  });
}

function matrixHtml(list, view) {
  const sort = view.sort || "model";
  const column = MATRIX_COLUMNS.find((item) => item.key === sort);
  let rows = column ? sortModels(list, column.value, view.dir) : [...list].sort(byNumber);
  if (!column && view.dir < 0) rows = rows.reverse();
  const best = Object.fromEntries(
    MATRIX_COLUMNS.filter((item) => item.best).map((item) => [item.key, Math.min(...list.map((m) => item.value(m) ?? Infinity))]),
  );
  const header = (key, label, num) => {
    const active = sort === key;
    const order = active ? (view.dir < 0 ? "descending" : "ascending") : "none";
    return `<th data-msort="${key}" class="${num ? "num" : ""}" aria-sort="${order}">${label}${active ? (view.dir < 0 ? " ↓" : " ↑") : ""}</th>`;
  };
  const body = rows
    .map((m) => {
      const slot = pickState(m.id);
      const cells = MATRIX_COLUMNS.map((item) => {
        const value = item.value(m);
        const isBest = item.best && value != null && value === best[item.key];
        return `<td class="${item.num ? "num" : ""}${isBest ? " best" : ""}">${item.cell ? item.cell(m) : fixed(value)}</td>`;
      }).join("");
      return `<tr class="${slot ? `row-${slot}` : ""}"><td class="pick-cell">${pickButton(m.id, "row")}</td>
        <td class="mname"><a href="#/model/${encodeURIComponent(m.id)}">${esc(m.name)}</a><small>${esc(m.id)}</small></td>${cells}</tr>`;
    })
    .join("");
  return `<div class="matrix-wrap"><table class="matrix"><thead><tr><th class="pick-cell">Compare</th>
      ${header("model", "Model")}${MATRIX_COLUMNS.map((item) => header(item.key, item.label, item.num)).join("")}</tr></thead>
      <tbody>${body}</tbody></table></div>`;
}

// ----- compare page -----

const SLICE_ROWS = [
  ["step", "10S"],
  ["step", "10T"],
  ["step", "M"],
  ["term", "short"],
  ["term", "medium"],
  ["term", "long"],
];

// The GIFT-Eval rows that a side shows: A = B compares the raw rows of one model with its best rows.
function sideRows(a, b, ui) {
  if (a.id === b.id) return [a.gift_eval, bestRow(b)];
  return ui.sliceRows === "best" ? [bestRow(a), bestRow(b)] : [a.gift_eval, b.gift_eval];
}

// `raw`: a value of the raw row; `best`: the best row of each model, left out when A = B.
const KPIS = [
  { label: "Val CRPS", value: (model) => valOf(model), digits: 4 },
  { label: "GIFT CRPS", raw: true, value: (model, row) => row?.crps },
  {
    label: "GIFT CRPS · best",
    best: true,
    value: (model) => bestRow(model)?.crps,
    note: (a, b) => `A ${inferenceName(bestRow(a))} · B ${inferenceName(bestRow(b))}`,
  },
  { label: "MASE", raw: true, value: (model, row) => row?.mase },
  { label: "Params", value: (model) => model.arch.parameters || null, format: params, neutral: true },
];

function kpisHtml(a, b) {
  const same = a.id === b.id;
  const [rowA, rowB] = same ? [a.gift_eval, bestRow(b)] : [a.gift_eval, b.gift_eval];
  return KPIS.filter((kpi) => !(same && kpi.best))
    .map((kpi) => {
      const [first, second] = [kpi.value(a, rowA), kpi.value(b, rowB)];
      const format = kpi.format ?? ((value) => fixed(value, kpi.digits ?? 3));
      const label = kpi.raw ? `${kpi.label}${same ? "" : " · raw"}` : kpi.label;
      const note = kpi.note?.(a, b) ?? (same && kpi.raw ? `A raw · B ${inferenceName(rowB)}` : "");
      return `<div class="kpi"><span>${label}</span>
        <p class="ab"><b>${tag("a")}${format(first)}</b><i>→</i><b>${tag("b")}${format(second)}</b></p>
        ${deltaHtml(first, second, kpi.neutral)}${note ? `<small>${esc(note)}</small>` : ""}</div>`;
    })
    .join("");
}

// The projections of the compare page: the key slices, or every value of one kind of slice.
const PROJECTIONS = [["key", "Key slices"], ...SLICE_TABS.slice(1)];
const projectionRows = (projection) =>
  projection === "key" ? SLICE_ROWS : (store.server.gift_slices?.kinds?.[projection] ?? []).map((value) => [projection, value]);

function slicesHtml(a, b, ui) {
  const slices = store.server.gift_slices ?? {};
  const [first, second] = sideRows(a, b, ui).map((row) => row?.key);
  const body = projectionRows(ui.projection).map(([kind, value]) => {
    const scoreA = slices.scores?.[first]?.[kind]?.[value]?.[ui.sliceMetric];
    const scoreB = slices.scores?.[second]?.[kind]?.[value]?.[ui.sliceMetric];
    const shareText = sliceShareText(slices, kind, value);
    return `<tr><td>${esc(value)} <small>${shareText}</small></td><td>${fixed(scoreA)}</td><td>${fixed(scoreB)}</td><td>${deltaHtml(scoreA, scoreB)}</td></tr>`;
  }).join("");
  return `<table class="scores cmp-slices"><thead><tr><th>Slice <small>%</small></th><th>${tag("a")}</th>
    <th>${tag("b")}</th><th>Δ %</th></tr></thead><tbody>${body}</tbody></table>`;
}

const onOff = (value) => (value == null ? null : value ? "✓" : "—");
const DIFF_ROWS = [
  ["Backbone", (f) => f.backbone],
  ["Input", (f) => f.input],
  ["Output", (f) => f.output],
  ["Loss", (f) => f.loss],
  ["Patch", (f) => f.patches],
  ["Multi-tokenizer", (f) => f.coprime],
  ["Conv1D", (f) => onOff(f.conv1d)],
  ["Context", (f) => f.context],
  ["Horizon", (f) => f.horizon],
  ["d_model", (f) => f.d_model],
  ["Layers", (f) => f.layers],
  ["Heads", (f) => f.heads],
  ["RoPE", (f) => onOff(f.rope)],
  ["Freq emb", (f) => onOff(f.freq)],
  ["Calendar frequencies", (f) => onOff(f.calendar)],
  ["Scaling", (f) => f.scaling],
  ["Synthetic data", synthText],
  ["TSMixup", (f) => (f.mixup == null ? null : String(f.mixup))],
  ["Family temperature", (f) => f.temperature],
  ["Crop + Front Loss", cropText],
];

// [setting, A text, B text]; "—" for a value that the model does not have.
function diffRows(a, b) {
  const rows = DIFF_ROWS.map(([label, read]) => [label, read(a.features ?? {}), read(b.features ?? {})]);
  if (a.id === b.id) rows.unshift(["Inference", "raw", inferenceName(bestRow(b))]);
  rows.push(["Params", whole(a.arch.parameters || null), whole(b.arch.parameters || null)]);
  rows.push(["Steps", whole(a.run?.steps), whole(b.run?.steps)]);
  return rows.map(([label, first, second]) => [label, first == null ? "—" : String(first), second == null ? "—" : String(second)]);
}

function diffHtml(rows, onlyDiff) {
  const shown = rows.filter(([, first, second]) => !onlyDiff || first !== second);
  const body = shown
    .map(([label, first, second]) => `<tr class="${first !== second ? "diff" : ""}"><td>${esc(label)}</td><td>${esc(first)}</td><td>${esc(second)}</td></tr>`)
    .join("");
  return `<table class="scores cmp-diff"><thead><tr><th>Setting</th><th>${tag("a")}</th><th>${tag("b")}</th></tr></thead>
    <tbody>${body || `<tr><td colspan="3" class="muted">Same setup</td></tr>`}</tbody></table>`;
}

const thumbsHtml = (a, b) =>
  [
    ["a", a],
    ["b", b],
  ]
    .map(
      ([side, model]) => `<figure class="cmp-thumb thumb is-${side}">${tag(side)}${thumb(model.arch.graph)}
        <figcaption><b>${esc(shortName(model))}</b>${params(model.arch.parameters || null)}</figcaption></figure>`,
    )
    .join(`<span class="vs">vs</span>`);

// The UI choices of the compare page, kept when A or B changes.
const compareUi = { onlyDiff: true, projection: "key", sliceRows: "raw", sliceMetric: "crps", series: "", mode: "raw" };
let forecastsRequest = null;
const loadForecasts = () =>
  (forecastsRequest ??= fetch(FORECASTS_URL, { cache: "no-store" })
    .then((response) => (response.ok ? response.json() : {}))
    .catch(() => ({})));

// MAE of the median and share of the true values inside [q10, q90], over the steps with a true value.
function forecastStats(future, forecast) {
  let error = 0;
  let inside = 0;
  let count = 0;
  future.forEach((truth, step) => {
    const median = forecast.q50[step];
    if (truth == null || median == null) return;
    error += Math.abs(median - truth);
    inside += truth >= forecast.q10[step] && truth <= forecast.q90[step] ? 1 : 0;
    count += 1;
  });
  return count ? { mae: error / count, coverage: inside / count } : null;
}

function mountCompare(idA, idB) {
  const a = findModel(idA);
  const b = findModel(idB);
  if (a && b) setCompare({ a: a.id, b: b.id });
  const same = Boolean(a && b && a.id === b.id);
  const options = (selected) =>
    `${selected ? "" : `<option value="" selected>Pick a model</option>`}${[...models()]
      .sort(byNumber)
      .map((m) => `<option value="${esc(m.id)}" ${m.id === selected ? "selected" : ""}>${esc(pickerLabel(m))}</option>`)
      .join("")}`;
  view.innerHTML = `
    <header class="cmp-head">
      <div class="cmp-pickers">
        <label class="cmp-pick is-a"><span>${SIDES.a}${same ? " · raw" : ""}</span><select data-side="a">${options(a?.id)}</select></label>
        <button type="button" class="btn swap" data-action="swap" title="Swap A and B">⇄ Swap</button>
        <label class="cmp-pick is-b"><span>${SIDES.b}${same && b ? ` · ${esc(inferenceName(bestRow(b)))}` : ""}</span><select data-side="b">${options(b?.id)}</select></label>
      </div>
    </header>
    ${
      a && b
        ? `<div class="statbar kpis" id="cmp-kpis"></div>
      <section class="split even">
        <div class="panel">
          <div class="panel-head"><h2>GIFT-Eval slices</h2><div class="controls">
            <label>Projection <select data-ui="projection">${PROJECTIONS.map(([value, label]) => `<option value="${value}">${label}</option>`).join("")}</select></label>
            ${same ? "" : `<label>Rows <select data-ui="sliceRows"><option value="raw">raw</option><option value="best">best / Q-Path</option></select></label>`}
            <label>Metric <select data-ui="sliceMetric"><option value="crps">CRPS</option><option value="mase">MASE</option></select></label>
          </div></div>
          <div id="cmp-slices"></div>
        </div>
        <div class="panel">
          <div class="panel-head"><h2>Config diff</h2><div id="diff-mode"></div></div>
          <div class="cmp-thumbs" id="cmp-thumbs"></div>
          <div id="cmp-diff"></div>
        </div>
      </section>
      <section class="panel cmp-block">
        <div class="panel-head"><h2>Training curves</h2></div>
        <div id="cmp-loss"></div>
      </section>
      <section class="panel cmp-block">
        <div class="panel-head"><h2>Forecasts · GIFT-Eval</h2><div class="controls" id="fc-controls"></div></div>
        <div class="fc-badges" id="fc-badges"></div>
        <div id="fc"><p class="muted">Loading…</p></div>
        <p class="fc-key" id="fc-note"></p>
      </section>`
        : `<div class="empty-state"><b>Pick A and B.</b></div>`
    }`;
  // The selects and the swap button work before both models exist.
  const onPick = (event) => {
    const side = event.target.closest("[data-side]");
    if (side) location.hash = compareHref(...(side.dataset.side === "a" ? [side.value, idB] : [idA, side.value]));
  };
  const onSwap = (event) => {
    if (event.target.closest('[data-action="swap"]')) location.hash = compareHref(idB, idA);
  };
  view.addEventListener("change", onPick);
  view.addEventListener("click", onSwap);
  const unlisten = () => {
    view.removeEventListener("change", onPick);
    view.removeEventListener("click", onSwap);
  };
  if (!(a && b)) return { update: () => findModel(idA) && findModel(idB) && route(), dispose: unlisten };

  let left = a;
  let right = b;
  let forecasts = null;
  let disposed = false;
  for (const key of ["projection", "sliceRows", "sliceMetric"]) {
    const control = view.querySelector(`[data-ui="${key}"]`);
    if (control) control.value = compareUi[key];
  }

  const paintDiff = () => {
    document.getElementById("diff-mode").innerHTML = segHtml(
      "diff",
      [
        ["only", "Differences"],
        ["all", "Show all"],
      ],
      compareUi.onlyDiff ? "only" : "all",
      "Rows",
    );
    document.getElementById("cmp-diff").innerHTML = diffHtml(diffRows(left, right), compareUi.onlyDiff);
  };
  const paintLoss = () => compareLossCharts(document.getElementById("cmp-loss"), left.run, right.run, left.name, right.name);
  const paintForecast = () => {
    const host = document.getElementById("fc");
    const series = forecasts?.series ?? [];
    if (!series.length) {
      host.innerHTML = `<div class="empty-state"><b>No forecasts</b><p><code>scripts/export_dashboard_forecasts.py</code></p></div>`;
      return;
    }
    const current = series.find((item) => item.id === compareUi.series) ?? series[0];
    compareUi.series = current.id;
    const hasQpath = [left, right].some((model) => current.forecasts[model.id]?.qpath);
    const mode = hasQpath ? compareUi.mode : "raw";
    const toggle = `<div class="seg" role="group" aria-label="Inference">
        <button type="button" data-fcmode="raw" aria-pressed="${mode === "raw"}">Raw</button>
        <button type="button" data-fcmode="qpath" aria-pressed="${mode === "qpath"}" ${hasQpath ? "" : "disabled"}
          title="${hasQpath ? "Q-Path K = 5 + flip + clamp" : "No Q-Path export"}">Q-Path + tricks</button>
      </div>`;
    document.getElementById("fc-controls").innerHTML = `
      <label>Series <select data-ui="series">${series
        .map((item) => `<option value="${esc(item.id)}" ${item.id === current.id ? "selected" : ""}>${esc(`${item.dataset} · ${item.term} · #${item.index}`)}</option>`)
        .join("")}</select></label>${same ? "" : toggle}`;
    // A = B: A shows the raw forecast and B the Q-Path forecast of the same model.
    const sides = [
      ["a", left],
      ["b", right],
    ].map(([side, model]) => {
      const all = current.forecasts[model.id];
      const wanted = same ? (side === "a" ? "raw" : "qpath") : mode;
      const used = wanted === "qpath" && all?.qpath ? "qpath" : "raw";
      return { side, label: `${shortName(model)} · ${used === "qpath" ? "Q-Path" : "raw"}`, forecast: all?.[used] ?? null, wanted, used };
    });
    forecastChart(host, current, sides);
    const stats = sides.map((item) => (item.forecast ? forecastStats(current.future, item.forecast) : null));
    const badgeOf = (label, value, side = "") => `<span class="fcb ${side ? `is-${side}` : ""}">${side ? tag(side) : ""}${label} <b>${value}</b></span>`;
    document.getElementById("fc-badges").innerHTML = [
      badgeOf("MAE", num(stats[0]?.mae), "a"),
      badgeOf("MAE", num(stats[1]?.mae), "b"),
      `<span class="fcb">Δ MAE ${deltaHtml(stats[0]?.mae, stats[1]?.mae)}</span>`,
      badgeOf("Coverage 80 %", stats[0] ? `${Math.round(100 * stats[0].coverage)} %` : "—", "a"),
      badgeOf("Coverage 80 %", stats[1] ? `${Math.round(100 * stats[1].coverage)} %` : "—", "b"),
    ].join("");
    const flags = sides.map((item) =>
      !item.forecast ? `${item.side.toUpperCase()}: no export` : item.wanted === "qpath" && item.used === "raw" ? `${item.side.toUpperCase()}: raw only` : "",
    );
    document.getElementById("fc-note").innerHTML = [
      `<b>${esc(current.dataset)}</b>`,
      esc(current.term),
      `#${current.index}`,
      esc(current.freq),
      `H ${current.horizon}`,
      ...flags.filter(Boolean).map((flag) => `<span class="flag">${esc(flag)}</span>`),
    ].join(" · ");
  };
  const fill = () => {
    document.getElementById("cmp-kpis").innerHTML = kpisHtml(left, right);
    document.getElementById("cmp-slices").innerHTML = slicesHtml(left, right, compareUi);
    document.getElementById("cmp-thumbs").innerHTML = thumbsHtml(left, right);
    paintDiff();
    paintLoss();
    if (forecasts) paintForecast();
  };
  fill();
  loadForecasts().then((data) => {
    forecasts = data;
    if (!disposed) paintForecast();
  });

  let frame = 0;
  const resizer = new ResizeObserver(() => {
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => {
      paintLoss();
      if (forecasts) paintForecast();
    });
  });
  resizer.observe(document.getElementById("cmp-loss"));

  const onChange = (event) => {
    const control = event.target.closest("[data-ui]");
    if (!control) return;
    compareUi[control.dataset.ui] = control.value;
    if (control.dataset.ui === "series") paintForecast();
    else document.getElementById("cmp-slices").innerHTML = slicesHtml(left, right, compareUi);
  };
  const onClick = (event) => {
    const mode = event.target.closest("[data-fcmode]");
    if (mode && !mode.disabled) {
      compareUi.mode = mode.dataset.fcmode;
      paintForecast();
    }
    const diff = event.target.closest("[data-diff]");
    if (diff) {
      compareUi.onlyDiff = diff.dataset.diff === "only";
      paintDiff();
    }
  };
  view.addEventListener("change", onChange);
  view.addEventListener("click", onClick);
  return {
    update() {
      const [freshA, freshB] = [findModel(left.id), findModel(right.id)];
      if (!freshA || !freshB) return route();
      [left, right] = [freshA, freshB];
      fill();
    },
    dispose() {
      disposed = true;
      cancelAnimationFrame(frame);
      resizer.disconnect();
      unlisten();
      view.removeEventListener("change", onChange);
      view.removeEventListener("click", onClick);
    },
  };
}

// ---------- shell ----------

function route() {
  if (!store.server) return;
  mounted.dispose();
  hideTip();
  const [, page = "", id, other] = location.hash.split("/");
  const key = decodeURIComponent(id ?? "");
  if (page === "compare" && !key) {
    // The Compare tab without a pair opens the last pair, or the first key ablation.
    const { a, b } = store.compare;
    history.replaceState(null, "", a && b ? compareHref(a, b) : compareHref("model-4", "model-21"));
    return route();
  }
  if (page === "model") mounted = mountDetail(key);
  else if (page === "edit") mounted = mountEditor(key);
  else if (page === "compare") mounted = mountCompare(key, decodeURIComponent(other ?? ""));
  else if (page === "models") mounted = mountModels();
  else if (page === "leaderboard") mounted = mountLeaderboard();
  else mounted = mountAblations();
  const tab = { compare: "compare", leaderboard: "leaderboard", models: "models", model: "models", edit: "models" }[page] ?? "ablations";
  for (const link of document.querySelectorAll(".views a")) {
    if (link.dataset.view === tab) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  renderCompareBar();
  window.scrollTo(0, 0);
}

// Quiet while the files do not change: a dot only for a live run or a lost server.
function renderConnection() {
  const live = models().filter((model) => model.run?.live).length;
  const element = document.getElementById("conn");
  if (!store.online) element.innerHTML = `<span class="conn-dot bad"></span>offline`;
  else if (live) element.innerHTML = `<span class="conn-dot live"></span>${live} training`;
  else element.innerHTML = "";
}

async function poll() {
  try {
    const response = await fetch(STATE_URL, { cache: "no-store" });
    if (!response.ok) throw new Error(String(response.status));
    const state = await response.json();
    store.online = true;
    if (state.version !== store.server?.version) {
      const first = !store.server;
      store.server = state;
      if (first) route();
      else {
        mounted.update();
        renderCompareBar();
      }
    }
  } catch {
    store.online = false;
    if (!store.server) {
      view.innerHTML = `<section class="empty-page"><h1>No server</h1><p><code>uv run python -m app</code></p></section>`;
    }
  }
  renderConnection();
}

const THEMES = ["auto", "light", "dark"];
function applyTheme() {
  const theme = localStorage.getItem("model-lab.theme") || "auto";
  if (theme === "auto") delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = theme;
  document.getElementById("theme").setAttribute("aria-label", `Colour theme: ${theme}`);
  document.getElementById("theme").title = `Theme: ${theme}`;
}

document.getElementById("theme").addEventListener("click", () => {
  const theme = localStorage.getItem("model-lab.theme") || "auto";
  localStorage.setItem("model-lab.theme", THEMES[(THEMES.indexOf(theme) + 1) % THEMES.length]);
  applyTheme();
});
document.getElementById("theme").innerHTML = ICON.theme;

document.addEventListener("pointermove", (event) => {
  const target = event.target.closest?.("[data-tip]");
  if (target) showTip(target.dataset.tip, event);
  else if (!event.target.closest?.(".loss")) hideTip();
});
window.addEventListener("hashchange", route);
// The compare picks live on the cards, the matrix rows, the model page and the floating bar.
document.addEventListener("click", (event) => {
  const pick = event.target.closest?.("[data-pick-model]");
  if (pick) {
    event.preventDefault();
    return togglePick(pick.dataset.pickModel);
  }
  const unpick = event.target.closest?.("[data-unpick]");
  if (unpick) return setCompare({ ...store.compare, [unpick.dataset.unpick]: null });
  if (event.target.closest?.('[data-action="reset-compare"]')) setCompare({ a: null, b: null });
});

applyTheme();
await Promise.race([document.fonts.ready, wait(1500)]);
await poll();
if (!STATIC_SITE) setInterval(() => document.visibilityState === "visible" && poll(), 4000);
