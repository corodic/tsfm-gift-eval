// Zoomable architecture diagram. It draws one level of the graph that learn/arch.py describes;
// a click on a block that has its own graph zooms into that block, and Esc or the trail zooms out.

import { esc, nextFrame, params, reducedMotion, wait, whole } from "./util.js";

const NS = "http://www.w3.org/2000/svg";
const W = 800; // viewBox width
const PAD = 26;
const NODE_W = 360;
const NODE_H = 58;
const ROUND = 32; // diameter of a symbol node, such as "+"
const GAP_X = 18;
const GAP_Y = 46;
const TERMINAL = { w: 250, h: 30 };
const ZOOM_MS = 460;
let instances = 0;

function el(tag, attrs = {}, text) {
  const node = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text != null) node.textContent = text;
  return node;
}

// Shorten a text element with an ellipsis until it fits `width`.
function fit(text, width) {
  const full = text.textContent;
  if (text.getComputedTextLength() <= width) return;
  let length = full.length;
  while (length > 1 && text.getComputedTextLength() > width) {
    length -= 1;
    text.textContent = `${full.slice(0, length).trimEnd()}…`;
  }
  text.append(el("title", {}, full));
}

function layout(graph) {
  const boxes = new Map();
  const levels = [];
  let y = PAD;
  const terminal = (top) => ({ x: (W - TERMINAL.w) / 2, y: top, w: TERMINAL.w, h: TERMINAL.h, node: null });
  levels.push([terminal(y)]);
  y += TERMINAL.h + GAP_Y;
  for (const row of graph.rows) {
    const height = Math.max(...row.map((node) => (node.symbol ? ROUND : NODE_H)));
    const width = Math.min(row.length === 1 ? NODE_W : 300, (W - 2 * PAD - 60 - (row.length - 1) * GAP_X) / row.length);
    let x = (W - (row.length * width + (row.length - 1) * GAP_X)) / 2;
    levels.push(
      row.map((node) => {
        const box = node.symbol
          ? { x: x + (width - ROUND) / 2, y: y + (height - ROUND) / 2, w: ROUND, h: ROUND, node }
          : { x, y, w: width, h: height, node };
        boxes.set(node.key, box);
        x += width + GAP_X;
        return box;
      }),
    );
    y += height + GAP_Y;
  }
  levels.push([terminal(y)]);
  return { boxes, levels, height: y + TERMINAL.h + PAD };
}

const center = (box) => ({ x: box.x + box.w / 2, y: box.y + box.h / 2 });

// A viewBox centred on `box`, with the aspect ratio of `viewBox`.
function frame(box, viewBox) {
  const [, , width, height] = viewBox;
  const zoomWidth = Math.max(box.w * 1.5, 240);
  const zoomHeight = (zoomWidth * height) / width;
  const middle = center(box);
  return [middle.x - zoomWidth / 2, middle.y - zoomHeight / 2, zoomWidth, zoomHeight];
}
const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);

export class Diagram {
  constructor(host, { onInspect }) {
    this.id = ++instances;
    this.onInspect = onInspect;
    this.path = []; // the nodes zoomed into, from the root down
    this.busy = false;
    host.innerHTML = `
      <div class="dg-bar"><nav class="crumbs" aria-label="Diagram level"></nav>
        <button type="button" class="btn small up" hidden>↖ Up</button></div>
      <div class="dg-stage"><svg role="group" aria-label="Architecture diagram"></svg></div>`;
    this.host = host;
    this.svg = host.querySelector("svg");
    this.crumbs = host.querySelector(".crumbs");
    this.upButton = host.querySelector(".up");
    this.upButton.addEventListener("click", () => this.up());
    this.crumbs.addEventListener("click", (event) => {
      const crumb = event.target.closest("[data-level]");
      if (crumb) this.up(this.path.length - Number(crumb.dataset.level));
    });
    this.svg.addEventListener("click", (event) => this.click(event));
    this.svg.addEventListener("keydown", (event) => {
      if (event.key !== "Enter" && event.key !== " ") return;
      event.preventDefault();
      this.click(event);
    });
    this.svg.addEventListener("pointerover", (event) => this.hover(event.target.closest(".node")));
    this.svg.addEventListener("focusin", (event) => this.hover(event.target.closest(".node")));
    this.svg.addEventListener("pointerleave", () => this.hover(null));
    this.onKey = (event) => {
      const typing = event.target.closest?.("input, textarea, select");
      if (event.key === "Escape" && !typing && this.path.length) this.up();
    };
    document.addEventListener("keydown", this.onKey);
    this.resizer = new ResizeObserver(() => this.size());
    this.resizer.observe(host.querySelector(".dg-stage"));
  }

  dispose() {
    document.removeEventListener("keydown", this.onKey);
    this.resizer.disconnect();
  }

  get graph() {
    return this.path.length ? this.path.at(-1).graph : this.root;
  }

  // Copies of the current level in the whole model: the product of the repeats above it.
  get copies() {
    return this.path.reduce((product, node) => product * node.repeat, 1);
  }

  // Show a new root graph and keep the zoom path while its blocks still exist.
  setRoot(graph, label) {
    this.root = graph;
    this.label = label;
    const kept = [];
    let level = graph;
    for (const node of this.path) {
      const found = level?.rows.flat().find((item) => item.key === node.key && item.graph);
      if (!found) break;
      kept.push(found);
      level = found.graph;
    }
    this.path = kept;
    this.draw(this.graph);
  }

  click(event) {
    const element = event.target.closest(".node");
    if (!element || this.busy) return;
    const node = this.layoutNow.boxes.get(element.dataset.key)?.node;
    if (node?.graph) this.open(node);
  }

  hover(element) {
    const node = element ? this.layoutNow.boxes.get(element.dataset.key)?.node : null;
    this.onInspect({ node, level: this.path.at(-1) ?? null, copies: this.copies });
  }

  async open(node) {
    this.busy = true;
    localStorage.setItem("model-lab.opened", "1");
    this.svg.classList.remove("pulse");
    if (!reducedMotion()) {
      this.svg.classList.add("zooming");
      this.svg.querySelector(`.node[data-key="${CSS.escape(node.key)}"]`)?.classList.add("focus");
      await this.animate(this.viewBox, frame(this.layoutNow.boxes.get(node.key), this.viewBox));
    }
    this.path.push(node);
    this.draw(node.graph, { enter: true });
    this.busy = false;
  }

  async up(levels = 1) {
    if (!this.path.length || this.busy || levels < 1) return;
    this.busy = true;
    const target = this.path[this.path.length - levels];
    this.path.splice(this.path.length - levels);
    if (reducedMotion()) {
      this.draw(this.graph);
    } else {
      this.content.classList.add("leave");
      await wait(150);
      this.draw(this.graph, { focus: target.key });
      await nextFrame();
      this.svg.classList.remove("zooming");
      await this.animate(this.viewBox, [0, 0, W, this.layoutNow.height]);
    }
    this.busy = false;
  }

  setViewBox(box) {
    this.viewBox = box;
    this.svg.setAttribute("viewBox", box.map((value) => value.toFixed(2)).join(" "));
  }

  animate(from, to) {
    return new Promise((resolve) => {
      const start = performance.now();
      const step = (now) => {
        const t = Math.min(1, (now - start) / ZOOM_MS);
        this.setViewBox(from.map((value, index) => value + (to[index] - value) * ease(t)));
        if (t < 1) requestAnimationFrame(step);
        else resolve();
      };
      requestAnimationFrame(step);
    });
  }

  size() {
    if (!this.layoutNow) return;
    this.svg.style.height = `${(this.layoutNow.height * this.svg.clientWidth) / W}px`;
  }

  draw(graph, { enter = false, focus = null } = {}) {
    this.svg.replaceChildren();
    this.renderCrumbs();
    if (!graph) return;
    const plan = layout(graph);
    this.layoutNow = plan;
    const marker = `arrow-${this.id}`;
    const defs = el("defs");
    const arrow = el("marker", {
      id: marker,
      viewBox: "0 0 10 10",
      refX: "9",
      refY: "5",
      markerWidth: "7",
      markerHeight: "7",
      orient: "auto-start-reverse",
      class: "arrow",
    });
    arrow.append(el("path", { d: "M0,1 L9,5 L0,9 z" }));
    defs.append(arrow);
    this.svg.append(defs);
    const content = el("g", { class: `dg-content${enter && !reducedMotion() ? " enter" : ""}` });
    this.content = content;
    this.svg.append(content);
    this.svg.classList.toggle("zooming", Boolean(focus) && !reducedMotion());
    this.svg.classList.toggle("pulse", !localStorage.getItem("model-lab.opened"));
    this.size();
    if (focus && !reducedMotion()) {
      this.setViewBox(frame(plan.boxes.get(focus), [0, 0, W, plan.height]));
    } else {
      this.setViewBox([0, 0, W, plan.height]);
    }

    const skipStarts = new Set(graph.skips.map((skip) => skip.source));
    this.drawEdges(content, plan, marker, skipStarts);
    this.drawSkips(content, graph, plan, marker);
    this.drawTerminal(content, plan.levels[0][0], this.path.length ? "in" : "context", graph.dims_in);
    this.drawTerminal(content, plan.levels.at(-1)[0], this.path.length ? "out" : "forecast", graph.dims_out);
    for (const box of plan.boxes.values()) this.drawNode(content, box, box.node.key === focus);
    if (enter && !reducedMotion()) nextFrame().then(() => content.classList.remove("enter"));
    this.hover(null);
  }

  renderCrumbs() {
    const names = [this.label, ...this.path.map((node) => node.label)];
    this.crumbs.innerHTML = names
      .map((name, index) =>
        index === names.length - 1
          ? `<span aria-current="true">${esc(name)}</span>`
          : `<button type="button" data-level="${index}">${esc(name)}</button><span class="sep">›</span>`,
      )
      .join("");
    this.upButton.hidden = !this.path.length;
  }

  drawEdges(content, plan, marker, skipStarts) {
    const { levels } = plan;
    for (let index = 0; index < levels.length - 1; index += 1) {
      const sources = levels[index];
      const targets = levels[index + 1].filter((box) => !box.node?.detached);
      for (const source of sources) {
        for (const target of targets) {
          const start = { x: source.x + source.w / 2, y: source.y + source.h };
          const end = { x: target.x + target.w / 2, y: target.y - 1 };
          const bend = (end.y - start.y) / 2;
          const d = `M${start.x},${start.y} C${start.x},${start.y + bend} ${end.x},${end.y - bend} ${end.x},${end.y}`;
          content.append(el("path", { class: "edge", d, "marker-end": `url(#${marker})` }));
        }
      }
      // The shape on an edge between two single blocks; the terminals show their own.
      const single = sources.length === 1 && targets.length === 1 && levels[index + 1].length === 1;
      if (single && sources[0].node && targets[0].node) {
        const left = skipStarts.has(targets[0].node.key);
        const x = sources[0].x + sources[0].w / 2 + (left ? -10 : 10);
        const y = (sources[0].y + sources[0].h + targets[0].y) / 2 + 4;
        content.append(el("text", { class: "dims", x, y, "text-anchor": left ? "end" : "start" }, sources[0].node.dims));
      }
    }
  }

  drawSkips(content, graph, plan, marker) {
    const lanes = [];
    for (const skip of graph.skips) {
      const source = plan.boxes.get(skip.source);
      const target = plan.boxes.get(skip.target);
      if (!source || !target) continue;
      const first = plan.levels.findIndex((level) => level.includes(source));
      const last = plan.levels.findIndex((level) => level.includes(target));
      const above = plan.levels[first - 1];
      const startX = above.length === 1 ? above[0].x + above[0].w / 2 : center(source).x;
      const startY = source.y - GAP_Y / 2;
      let right = 0;
      for (const level of plan.levels.slice(first, last + 1)) {
        for (const box of level) right = Math.max(right, box.x + box.w);
      }
      const lane = lanes.filter((span) => span[0] < last && first < span[1]).length;
      lanes.push([first, last]);
      const x = right + 30 + lane * 16;
      const endY = center(target).y;
      const endX = target.x + target.w + 2;
      const r = 12;
      const d = [
        `M${startX},${startY}`,
        `L${x - r},${startY}`,
        `Q${x},${startY} ${x},${startY + r}`,
        `L${x},${endY - r}`,
        `Q${x},${endY} ${x - r},${endY}`,
        `L${endX},${endY}`,
      ].join(" ");
      content.append(el("path", { class: "skip", d, "marker-end": `url(#${marker})` }));
      content.append(el("circle", { class: "skip-dot", cx: startX, cy: startY, r: 3.5 }));
      const label = skip.params ? `${skip.label} · ${params(skip.params)}` : skip.label;
      content.append(el("text", { class: "skip-label", x: x + 8, y: (startY + endY) / 2 + 4 }, label));
    }
  }

  drawTerminal(content, box, name, dims) {
    const group = el("g", { class: "terminal" });
    group.append(el("rect", { x: box.x, y: box.y, width: box.w, height: box.h, rx: box.h / 2 }));
    const text = el("text", { x: box.x + box.w / 2, y: box.y + 20, "text-anchor": "middle" });
    text.append(el("tspan", { class: "t-name" }, name), el("tspan", { class: "t-dims", dx: "10" }, dims));
    group.append(text);
    content.append(group);
  }

  drawNode(content, box, focused) {
    const { node } = box;
    const classes = ["node", `k-${node.kind}`];
    if (node.kind === "op") classes.push("op");
    if (node.symbol) classes.push("sym");
    if (node.graph) classes.push("drill");
    if (focused) classes.push("focus");
    const label = `${node.label}, ${whole(node.params * node.repeat)} parameters${node.graph ? ", press Enter to open" : ""}`;
    const group = el("g", { class: classes.join(" "), "data-key": node.key, tabindex: "0", role: "button", "aria-label": label });
    content.append(group);
    const { x, y, w, h } = box;
    if (node.symbol) {
      const middle = center(box);
      group.append(el("circle", { class: "box", cx: middle.x, cy: middle.y, r: ROUND / 2 }));
      group.append(el("text", { class: "symbol", x: middle.x, y: middle.y + 5.5, "text-anchor": "middle" }, node.symbol));
      group.append(el("text", { class: "side", x: x - 12, y: middle.y + 4.5, "text-anchor": "end" }, node.label));
      return;
    }
    for (const offset of node.repeat > 1 ? [12, 6] : []) {
      group.append(el("rect", { class: "stack", x: x + offset, y: y + offset, width: w, height: h, rx: 12 }));
    }
    group.append(el("rect", { class: "box", x, y, width: w, height: h, rx: 12 }));
    const indent = node.kind === "op" ? 16 : 28;
    if (node.kind !== "op") group.append(el("rect", { class: "accent", x: x + 13, y: y + 14, width: 4, height: h - 28, rx: 2 }));
    const right = x + w - 14;
    let labelRoom = w - indent - 14;
    if (node.params) {
      const count = el("text", { class: "count", x: right, y: y + 24, "text-anchor": "end" }, params(node.params));
      group.append(count);
      labelRoom -= count.getComputedTextLength() + 12;
    }
    const title = el("text", { class: "label", x: x + indent, y: y + 24 }, node.label);
    group.append(title);
    fit(title, labelRoom);
    let subRoom = w - indent - 14;
    if (node.graph) {
      const open = el("g", { class: "open", transform: `translate(${right - 9},${y + h - 19})` });
      open.append(el("circle", { r: 9 }), el("path", { d: "M-3.5,-3.5 L3.5,3.5 M3.5,-1 L3.5,3.5 L-1,3.5" }));
      group.append(open);
      subRoom -= 26;
    }
    const sub = el("text", { class: "sub", x: x + indent, y: y + 43 }, node.sub || node.dims);
    group.append(sub);
    fit(sub, subRoom);
    if (node.repeat > 1) {
      const badge = el("g", { class: "badge", transform: `translate(${x + w - 6},${y - 2})` });
      const text = `×${node.repeat}`;
      badge.append(el("rect", { x: -8 - 8 * text.length, y: -11, width: 16 + 8 * text.length, height: 22, rx: 11 }));
      badge.append(el("text", { x: -8 - 4 * text.length, y: 4.5, "text-anchor": "middle" }, text));
      group.append(badge);
    }
  }
}
