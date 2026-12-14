// Helpers shared by the views, the diagram and the charts.

export const KIND_ORDER = ["embed", "attention", "mlp", "norm", "output"];
export const KIND_LABEL = {
  embed: "Embedding",
  attention: "Attention",
  mlp: "Feed-forward",
  norm: "Normalization",
  output: "Output",
  op: "Operation",
};

export function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => `&#${char.charCodeAt(0)};`);
}

export function params(count) {
  if (count == null) return "—";
  if (count >= 1e9) return `${(count / 1e9).toFixed(2)} B`;
  if (count >= 1e6) return `${(count / 1e6).toFixed(2)} M`;
  if (count >= 1e4) return `${Math.round(count / 1e3)} k`;
  if (count >= 1e3) return `${(count / 1e3).toFixed(1)} k`;
  return String(count);
}

export const whole = (count) => (count == null ? "—" : Math.round(count).toLocaleString("en-US"));
export const fixed = (value, digits = 3) => (value == null || !Number.isFinite(value) ? "—" : value.toFixed(digits));
export const share = (part, total) => (total ? `${((100 * part) / total).toFixed(1)} %` : "—");
// A value of a series in its own units, from 0.001 to millions.
export const num = (value) =>
  value == null ? "—" : Math.abs(value) >= 1000 ? Math.round(value).toLocaleString("en-US") : value.toFixed(Math.abs(value) >= 10 ? 1 : 3);

export const reducedMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
export const nextFrame = () => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
export const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

export function showTip(html, event) {
  const tip = document.getElementById("tip");
  tip.innerHTML = html;
  tip.classList.add("on");
  const gap = 14;
  const { width, height } = tip.getBoundingClientRect();
  let x = event.clientX + gap;
  let y = event.clientY + gap;
  if (x + width > window.innerWidth - 8) x = event.clientX - width - gap;
  if (y + height > window.innerHeight - 8) y = event.clientY - height - gap;
  tip.style.transform = `translate(${Math.max(8, x)}px, ${Math.max(8, y)}px)`;
}

export function hideTip() {
  document.getElementById("tip").classList.remove("on");
}

let toastTimer;
export function toast(message) {
  const element = document.getElementById("toast");
  element.textContent = message;
  element.classList.add("on");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => element.classList.remove("on"), 3600);
}

export async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const area = Object.assign(document.createElement("textarea"), { value: text });
    document.body.append(area);
    area.select();
    const copied = document.execCommand("copy");
    area.remove();
    return copied;
  }
}

// One block per line, like the files in model/configs.
export function configJson(config) {
  const { blocks = [], ...rest } = config;
  const head = JSON.stringify(rest, null, 2).slice(0, -1).trimEnd();
  const lines = blocks.map((block) => `    ${JSON.stringify(block).replace(/":/g, '": ').replace(/,"/g, ', "')}`);
  return `${head}${Object.keys(rest).length ? "," : ""}\n  "blocks": [\n${lines.join(",\n")}\n  ]\n}`;
}
