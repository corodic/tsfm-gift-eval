// Charts of the model lab: the loss curves, a sparkline, the parameter breakdown and the leaderboard.

import { KIND_LABEL, KIND_ORDER, esc, fixed, hideTip, num, params, share, showTip, whole } from "./util.js";

function niceStep(span, count) {
  const raw = span / count;
  const power = 10 ** Math.floor(Math.log10(raw));
  const unit = [1, 2, 2.5, 5, 10].find((candidate) => candidate * power >= raw) * power;
  return unit;
}

function ticks(low, high, count) {
  const step = niceStep(high - low || 1, count);
  const values = [];
  for (let value = Math.floor(low / step) * step; value <= high + step / 2; value += step) values.push(value);
  return { values, step };
}

const compact = (value) => (Math.abs(value) >= 1e4 ? `${+(value / 1e3).toFixed(1)}k` : `${+value.toFixed(4)}`);

// The y range of one loss series (index 1: train, 2: validation), without the first 5 % of the steps when
// enough points remain: the first losses are often ten times the rest and would flatten the curve.
function lossRange(points, index) {
  const series = points.filter((point) => point[index] != null);
  const first = series[0][0];
  const span = series.at(-1)[0] - first;
  const late = series.filter((point) => point[0] >= first + 0.05 * span).map((point) => point[index]);
  const range = late.length >= 4 ? late : series.map((point) => point[index]);
  let low = Math.min(...range);
  let high = Math.max(...range);
  if (high === low) [low, high] = [low - 0.5, high + 0.5];
  const margin = (high - low) * 0.06;
  return [low - margin, high + margin];
}

export function sparkline(points, width = 150, height = 36) {
  const index = points.filter((point) => point[2] != null).length >= 2 ? 2 : 1;
  const series = points.filter((point) => point[index] != null);
  if (series.length < 2) return "";
  const [low, high] = lossRange(points, index);
  const first = series[0][0];
  const span = series.at(-1)[0] - first || 1;
  const x = (step) => 2 + ((step - first) / span) * (width - 8);
  const y = (value) => 3 + (1 - (Math.min(Math.max(value, low), high) - low) / (high - low)) * (height - 6);
  const d = series.map((point, i) => `${i ? "L" : "M"}${x(point[0]).toFixed(1)},${y(point[index]).toFixed(1)}`).join("");
  const last = series.at(-1);
  const name = index === 2 ? "validation" : "training";
  return `<svg class="spark" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img"
    aria-label="${name} loss, last ${fixed(last[index])}"><path d="${d}"/>
    <circle cx="${x(last[0]).toFixed(1)}" cy="${y(last[index]).toFixed(1)}" r="3"/></svg>`;
}

// One chart per series: the train loss and the validation loss may have different units.
export function lossCharts(host, run) {
  const panels = [
    [2, "Validation loss", "val"],
    [1, "Train loss", "train"],
  ].filter(([index]) => run.points.filter((point) => point[index] != null).length >= 2);
  host.innerHTML = panels.map(([, title]) => `<div class="loss-panel"><h4>${title}</h4><div></div></div>`).join("");
  const slots = host.querySelectorAll(".loss-panel > div");
  panels.forEach(([index, , kind], i) => lineChart(slots[i], run.points, index, kind));
}

function lineChart(host, points, index, kind) {
  const series = points.filter((point) => point[index] != null);
  const width = Math.max(320, host.clientWidth);
  const height = 190;
  const margin = { top: 10, right: 70, bottom: 28, left: 54 };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const first = points[0][0];
  const last = Math.max(points.at(-1)[0], first + 1);
  const [low, high] = lossRange(points, index);
  const yTicks = ticks(low, high, 4).values.filter((value) => value >= low && value <= high);
  const xTicks = ticks(first, last, 5).values.filter((value) => value >= first && value <= last);
  const sx = (step) => margin.left + ((step - first) / (last - first)) * plotWidth;
  const sy = (value) => margin.top + (1 - (value - low) / (high - low)) * plotHeight;
  const d = series.map((point, i) => `${i ? "L" : "M"}${sx(point[0]).toFixed(1)},${sy(point[index]).toFixed(1)}`).join("");
  const end = series.at(-1);
  const clip = `clip-${Math.random().toString(36).slice(2, 8)}`;
  host.innerHTML = `
    <svg class="loss" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img"
      aria-label="${kind === "val" ? "Validation" : "Train"} loss over ${whole(last)} steps, last ${fixed(end[index])}">
      <defs><clipPath id="${clip}"><rect x="${margin.left}" y="${margin.top - 4}" width="${plotWidth}" height="${plotHeight + 8}"/></clipPath></defs>
      ${yTicks.map((value) => `<line class="grid" x1="${margin.left}" x2="${margin.left + plotWidth}" y1="${sy(value)}" y2="${sy(value)}"/>
        <text class="tick" x="${margin.left - 10}" y="${sy(value) + 4}" text-anchor="end">${compact(value)}</text>`).join("")}
      ${xTicks.map((value) => `<text class="tick" x="${sx(value)}" y="${height - 8}" text-anchor="middle">${compact(value)}</text>`).join("")}
      <text class="tick" x="${margin.left + plotWidth}" y="${height - 8}" text-anchor="end" dx="${margin.right - 8}">step</text>
      <g clip-path="url(#${clip})"><path class="curve ${kind}" d="${d}"/></g>
      <text class="end-value" x="${margin.left + plotWidth + 8}" y="${sy(Math.min(Math.max(end[index], low), high)) + 4}">${fixed(end[index])}</text>
      <line class="cross" y1="${margin.top}" y2="${margin.top + plotHeight}" visibility="hidden"/>
      <circle class="dot ${kind}" r="4" visibility="hidden"/>
      <rect class="hit" x="${margin.left}" y="${margin.top}" width="${plotWidth}" height="${plotHeight}"/>
    </svg>`;
  const svg = host.querySelector("svg");
  const cross = svg.querySelector(".cross");
  const dot = svg.querySelector(".dot");
  const hit = svg.querySelector(".hit");
  hit.addEventListener("pointermove", (event) => {
    const box = svg.getBoundingClientRect();
    const step = first + (((event.clientX - box.left) * (width / box.width) - margin.left) / plotWidth) * (last - first);
    const point = series.reduce((best, item) => (Math.abs(item[0] - step) < Math.abs(best[0] - step) ? item : best));
    const x = sx(point[0]);
    cross.setAttribute("x1", x);
    cross.setAttribute("x2", x);
    cross.setAttribute("visibility", "visible");
    const visible = point[index] >= low && point[index] <= high;
    dot.setAttribute("visibility", visible ? "visible" : "hidden");
    dot.setAttribute("cx", x);
    dot.setAttribute("cy", sy(Math.min(Math.max(point[index], low), high)));
    showTip(`<b>step ${whole(point[0])}</b><br>${kind === "val" ? "validation" : "train"} ${fixed(point[index], 4)}`, event);
  });
  hit.addEventListener("pointerleave", () => {
    cross.setAttribute("visibility", "hidden");
    dot.setAttribute("visibility", "hidden");
    hideTip();
  });
}

export function breakdownHtml(breakdown, total) {
  const kinds = KIND_ORDER.filter((kind) => breakdown?.[kind]);
  if (!kinds.length) return "";
  const tip = (kind) => `<b>${KIND_LABEL[kind]}</b><br>${whole(breakdown[kind])} parameters · ${share(breakdown[kind], total)}`;
  const label = kinds.map((kind) => `${KIND_LABEL[kind]} ${share(breakdown[kind], total)}`).join(", ");
  return `
    <div class="kbar" role="img" aria-label="Parameters by kind: ${esc(label)}">
      ${kinds.map((kind) => `<i class="k-${kind}" style="flex:${breakdown[kind]} 1 0" data-tip="${esc(tip(kind))}"></i>`).join("")}
    </div>
    <ul class="klegend">
      ${kinds.map((kind) => `<li data-tip="${esc(tip(kind))}"><span class="sw k-${kind}"></span><span>${KIND_LABEL[kind]}</span>
        <b>${params(breakdown[kind])}</b><small>${share(breakdown[kind], total)}</small></li>`).join("")}
    </ul>`;
}

// ---------- A vs B: A in blue, B in vermilion ----------

const SIDES = ["a", "b"];
const clipId = () => `clip-${Math.random().toString(36).slice(2, 8)}`;
const signed = (value, digits) => `${value >= 0 ? "+" : "−"}${Math.abs(value).toFixed(digits)}`;

// The point of a series nearest to `step`, or null outside the steps that the series covers.
function nearest(series, step) {
  if (series.length < 2) return null;
  const spacing = (series.at(-1)[0] - series[0][0]) / (series.length - 1);
  if (step < series[0][0] - spacing || step > series.at(-1)[0] + spacing) return null;
  return series.reduce((best, item) => (Math.abs(item[0] - step) < Math.abs(best[0] - step) ? item : best));
}

// Validation CRPS and train loss side by side, each with the curves of A and B on the same axes.
export function compareLossCharts(host, runA, runB, labelA, labelB) {
  const runs = [runA, runB];
  const panels = [
    [2, "Validation CRPS"],
    [1, "Train loss"],
  ].filter(([index]) => runs.some((run) => (run?.points ?? []).filter((point) => point[index] != null).length >= 2));
  if (!panels.length) {
    host.innerHTML = `<div class="empty-state"><b>No training run for A or B.</b></div>`;
    return;
  }
  const legend = [labelA, labelB]
    .map((label, i) => `<span class="lg is-${SIDES[i]}">${SIDES[i].toUpperCase()} · ${esc(label)}${runs[i] ? "" : " <small>no run</small>"}</span>`)
    .join("");
  host.innerHTML = `<div class="legend">${legend}</div><div class="cmp-loss">${panels
    .map(([, title]) => `<div class="loss-panel"><h4>${title}</h4><div></div></div>`)
    .join("")}</div>`;
  const slots = host.querySelectorAll(".loss-panel > div");
  panels.forEach(([index, title], i) => pairChart(slots[i], runs, index, title));
}

function pairChart(host, runs, index, title) {
  const all = runs.map((run) => (run?.points ?? []).filter((point) => point[index] != null));
  const present = all.filter((series) => series.length >= 2);
  const width = Math.max(300, host.clientWidth);
  const height = 210;
  const margin = { top: 10, right: 14, bottom: 28, left: 54 };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const first = Math.min(...present.map((series) => series[0][0]));
  const last = Math.max(...present.map((series) => series.at(-1)[0]), first + 1);
  const ranges = runs.map((run, i) => (all[i].length >= 2 ? lossRange(run.points, index) : null)).filter(Boolean);
  const low = Math.min(...ranges.map((range) => range[0]));
  const high = Math.max(...ranges.map((range) => range[1]));
  const yTicks = ticks(low, high, 4).values.filter((value) => value >= low && value <= high);
  const xTicks = ticks(first, last, 4).values.filter((value) => value >= first && value <= last);
  const sx = (step) => margin.left + ((step - first) / (last - first)) * plotWidth;
  const sy = (value) => margin.top + (1 - (Math.min(Math.max(value, low), high) - low) / (high - low)) * plotHeight;
  const curve = (series, i) =>
    series.length < 2
      ? ""
      : `<path class="curve cmp-${SIDES[i]}" d="${series.map((point, j) => `${j ? "L" : "M"}${sx(point[0]).toFixed(1)},${sy(point[index]).toFixed(1)}`).join("")}"/>`;
  const clip = clipId();
  host.innerHTML = `
    <svg class="loss" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img"
      aria-label="${title} of A and B over ${whole(last)} steps">
      <defs><clipPath id="${clip}"><rect x="${margin.left}" y="${margin.top - 4}" width="${plotWidth}" height="${plotHeight + 8}"/></clipPath></defs>
      ${yTicks.map((value) => `<line class="grid" x1="${margin.left}" x2="${margin.left + plotWidth}" y1="${sy(value)}" y2="${sy(value)}"/>
        <text class="tick" x="${margin.left - 10}" y="${sy(value) + 4}" text-anchor="end">${compact(value)}</text>`).join("")}
      ${xTicks.map((value) => `<text class="tick" x="${sx(value)}" y="${height - 8}" text-anchor="middle">${compact(value)}</text>`).join("")}
      <g clip-path="url(#${clip})">${all.map(curve).join("")}</g>
      <line class="cross" y1="${margin.top}" y2="${margin.top + plotHeight}" visibility="hidden"/>
      <circle class="dot cmp-a" r="4" visibility="hidden"/><circle class="dot cmp-b" r="4" visibility="hidden"/>
      <rect class="hit" x="${margin.left}" y="${margin.top}" width="${plotWidth}" height="${plotHeight}"/>
    </svg>`;
  const svg = host.querySelector("svg");
  const cross = svg.querySelector(".cross");
  const dots = [svg.querySelector(".dot.cmp-a"), svg.querySelector(".dot.cmp-b")];
  const hide = () => {
    cross.setAttribute("visibility", "hidden");
    for (const dot of dots) dot.setAttribute("visibility", "hidden");
    hideTip();
  };
  const hit = svg.querySelector(".hit");
  hit.addEventListener("pointermove", (event) => {
    const box = svg.getBoundingClientRect();
    const step = first + (((event.clientX - box.left) * (width / box.width) - margin.left) / plotWidth) * (last - first);
    const points = all.map((series) => nearest(series, step));
    const anchor = points.filter(Boolean).sort((x, y) => Math.abs(x[0] - step) - Math.abs(y[0] - step))[0];
    if (!anchor) return hide();
    cross.setAttribute("x1", sx(anchor[0]));
    cross.setAttribute("x2", sx(anchor[0]));
    cross.setAttribute("visibility", "visible");
    points.forEach((point, i) => {
      dots[i].setAttribute("visibility", point ? "visible" : "hidden");
      if (point) {
        dots[i].setAttribute("cx", sx(point[0]));
        dots[i].setAttribute("cy", sy(point[index]));
      }
    });
    const [first_, second] = points.map((point) => point?.[index]);
    const gap = first_ != null && second != null ? `<br>B − A ${signed(second - first_, 4)} (${signed((100 * (second - first_)) / Math.abs(first_), 1)} %)` : "";
    showTip(
      `<b>step ${whole(anchor[0])}</b><br><i class="tk is-a"></i>A ${fixed(first_, 4)}<br><i class="tk is-b"></i>B ${fixed(second, 4)}${gap}`,
      event,
    );
  });
  hit.addEventListener("pointerleave", hide);
}

// The past, the true future and the median and q10–q90 band of A and B, with t = 0 at the forecast origin.
// sides: [{side: "a" | "b", label, forecast: {q10, q50, q90} | null}].
export function forecastChart(host, series, sides) {
  const future = series.future;
  // Three horizons of past, at least 48 steps, so that a short forecast keeps its width.
  const past = series.context.slice(-Math.max(48, 3 * future.length));
  const shown = sides.filter((side) => side.forecast);
  const width = Math.max(360, host.clientWidth);
  const height = 330;
  const margin = { top: 16, right: 18, bottom: 30, left: 62 };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const first = -past.length;
  const last = Math.max(future.length - 1, 1);
  const values = [past, future, ...shown.flatMap((side) => [side.forecast.q10, side.forecast.q50, side.forecast.q90])]
    .flat()
    .filter((value) => value != null && Number.isFinite(value));
  let low = values.length ? Math.min(...values) : 0;
  let high = values.length ? Math.max(...values) : 1;
  if (high === low) [low, high] = [low - 1, high + 1];
  const pad = (high - low) * 0.06;
  [low, high] = [low - pad, high + pad];
  const sx = (t) => margin.left + ((t - first) / (last - first)) * plotWidth;
  const sy = (value) => margin.top + (1 - (value - low) / (high - low)) * plotHeight;
  // A line that lifts the pen over missing values.
  const line = (items, start) => {
    let d = "";
    let pen = false;
    items.forEach((value, i) => {
      if (value == null) {
        pen = false;
        return;
      }
      d += `${pen ? "L" : "M"}${sx(start + i).toFixed(1)},${sy(value).toFixed(1)}`;
      pen = true;
    });
    return d;
  };
  const band = (lower, upper) => {
    const steps = lower.map((_, i) => i).filter((i) => lower[i] != null && upper[i] != null);
    if (!steps.length) return "";
    const top = steps.map((i, j) => `${j ? "L" : "M"}${sx(i).toFixed(1)},${sy(upper[i]).toFixed(1)}`).join("");
    return `${top}${[...steps].reverse().map((i) => `L${sx(i).toFixed(1)},${sy(lower[i]).toFixed(1)}`).join("")}Z`;
  };
  const yTicks = ticks(low, high, 5).values.filter((value) => value >= low && value <= high);
  const xTicks = ticks(first, last, 6).values.filter((value) => value >= first && value <= last && value !== 0);
  const clip = clipId();
  const legend = sides
    .map((side) => `<span class="lg is-${side.side}${side.forecast ? "" : " off"}">${side.side.toUpperCase()} · ${esc(side.label)}</span>`)
    .join("");
  host.innerHTML = `
    <div class="legend"><span class="lg past">Past</span><span class="lg truth">True future</span>${legend}
      <span class="lg band-key">band: q10 to q90</span></div>
    <svg class="loss fc" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img"
      aria-label="${esc(series.dataset)}: the past, the true future and the forecasts of A and B">
      <defs><clipPath id="${clip}"><rect x="${margin.left}" y="${margin.top - 4}" width="${plotWidth}" height="${plotHeight + 8}"/></clipPath></defs>
      ${yTicks.map((value) => `<line class="grid" x1="${margin.left}" x2="${margin.left + plotWidth}" y1="${sy(value)}" y2="${sy(value)}"/>
        <text class="tick" x="${margin.left - 10}" y="${sy(value) + 4}" text-anchor="end">${compact(value)}</text>`).join("")}
      ${xTicks.map((value) => `<text class="tick" x="${sx(value)}" y="${height - 8}" text-anchor="middle">${value}</text>`).join("")}
      <g clip-path="url(#${clip})">
        ${shown.map((side) => `<path class="band is-${side.side}" d="${band(side.forecast.q10, side.forecast.q90)}"/>`).join("")}
        <path class="past" d="${line(past, first)}"/>
        ${shown.map((side) => `<path class="med is-${side.side}" d="${line(side.forecast.q50, 0)}"/>`).join("")}
        <path class="truth" d="${line(future, 0)}"/>
      </g>
      <line class="origin" x1="${sx(0)}" x2="${sx(0)}" y1="${margin.top}" y2="${margin.top + plotHeight}"/>
      <text class="origin-label" x="${sx(0)}" y="${height - 8}" text-anchor="middle">t = 0</text>
      <line class="cross" y1="${margin.top}" y2="${margin.top + plotHeight}" visibility="hidden"/>
      <circle class="dot truth-dot" r="4" visibility="hidden"/>
      ${sides.map((side) => `<circle class="dot med-dot is-${side.side}" r="4" visibility="hidden"/>`).join("")}
      <rect class="hit" x="${margin.left}" y="${margin.top}" width="${plotWidth}" height="${plotHeight}"/>
    </svg>`;
  const svg = host.querySelector("svg");
  const cross = svg.querySelector(".cross");
  const truthDot = svg.querySelector(".truth-dot");
  const medDots = [...svg.querySelectorAll(".med-dot")];
  const place = (dot, t, value) => {
    dot.setAttribute("visibility", value == null ? "hidden" : "visible");
    if (value != null) {
      dot.setAttribute("cx", sx(t));
      dot.setAttribute("cy", sy(value));
    }
  };
  const hit = svg.querySelector(".hit");
  hit.addEventListener("pointermove", (event) => {
    const box = svg.getBoundingClientRect();
    const raw = first + (((event.clientX - box.left) * (width / box.width) - margin.left) / plotWidth) * (last - first);
    const t = Math.min(Math.max(Math.round(raw), first), last);
    cross.setAttribute("x1", sx(t));
    cross.setAttribute("x2", sx(t));
    cross.setAttribute("visibility", "visible");
    if (t < 0) {
      const value = past[past.length + t];
      place(truthDot, t, value);
      for (const dot of medDots) dot.setAttribute("visibility", "hidden");
      return showTip(`<b>t = ${t}</b><br>past ${num(value)}`, event);
    }
    place(truthDot, t, future[t]);
    const rows = sides.map((side, i) => {
      const forecast = side.forecast;
      place(medDots[i], t, forecast?.q50[t]);
      const range = forecast ? ` <small>[${num(forecast.q10[t])}, ${num(forecast.q90[t])}]</small>` : "";
      return `<br><i class="tk is-${side.side}"></i>${side.side.toUpperCase()} ${num(forecast?.q50[t])}${range}`;
    });
    showTip(`<b>t = ${t}</b> · step ${t + 1} of ${future.length}<br>truth ${num(future[t])}${rows.join("")}`, event);
  });
  hit.addEventListener("pointerleave", () => {
    cross.setAttribute("visibility", "hidden");
    for (const dot of [truthDot, ...medDots]) dot.setAttribute("visibility", "hidden");
    hideTip();
  });
}
