# TSFM · GiftEvalPretrain → GIFT-Eval

Univariate Time-Series Foundation Model pretrained from scratch on [`theforecastingcompany/GiftEvalPretrain`](https://huggingface.co/datasets/theforecastingcompany/GiftEvalPretrain) and evaluated zero-shot on the official **97-configuration GIFT-Eval** benchmark (`CRPS`, `MASE`, `MSIS` relative to Seasonal Naive, geometric mean — lower is better).

Starting from a `0.707` CRPS prototype (`5.6M` params), controlled **A vs B** ablations guided by visual error analysis on real series brought a single **`39.5M` model (`Model 34`)** trained on `1× NVIDIA L4` to **`0.552` CRPS / `0.809` MASE / `0.491` MSIS** — ranking **#12** ahead of **Sundial-base (`0.559`)**, **Chronos-Bolt-small (`0.577`)**, and **PatchTST (`0.587`)**.

---

## Leaderboard (GIFT-Eval, 97 configurations)

All scores are divided by Seasonal Naive per configuration, then aggregated with the geometric mean (lower is better). Our models are strictly **zero-shot** (pretrained on `GiftEvalPretrain` only, model selection exclusively on held-out `GiftEvalPretrain` validation windows).

| Rank | Model | Params | CRPS ↓ | MASE ↓ | MSIS ↓ | Notes |
|---:|---|---:|---:|---:|---:|---|
| 1 | Chronos-3 Large | — | 0.430 | 0.637 | 0.357 | Published reference |
| 6 | Timestral-5M | 5M | 0.479 | 0.705 | 0.404 | Published zero-shot |
| 7 | Timer-S1 | — | 0.485 | 0.693 | 0.495 | Published zero-shot |
| 8 | Chronos-2 | 120M | 0.485 | 0.698 | 0.404 | Published zero-shot |
| 9 | TimesFM-2.5 | 200M | 0.490 | 0.705 | 0.423 | Published zero-shot |
| 10 | Moirai-2 | — | 0.516 | 0.728 | 0.576 | Published zero-shot |
| 11 | Toto-2.0-4m | — | 0.524 | 0.757 | 0.455 | Published zero-shot |
| **12** | **🏆 `M34 · Patch→Q + RoPE + Freq + Calendar` + Q-Path/flip/clamp** | **39.5M** | **0.552** | **0.809** | **0.491** | **Ours (solo, 1× L4, 1.45B pts, 55k steps)** |
| 13 | Sundial-base | 128M | 0.559 | 0.750 | 0.759 | Published zero-shot |
| **—** | **`M34 + M33` ensemble (Q-Path/flip/clamp)** | 39.5M×2 | **0.556** | **0.813** | **0.485** | Ours (best `MSIS` & `long = 0.524`) |
| **—** | **`M34` RAW (zero inference tricks)** | **39.5M** | **0.567** | **0.826** | **0.532** | Ours (already beats Bolt-small & PatchTST raw) |
| **—** | **`M33` + Q-Path/flip/clamp** | 39.5M | **0.574** | **0.835** | **0.496** | Ours (`347M` pts, 35k steps) |
| 14 | Chronos-Bolt-small | 48M | 0.577 | 0.822 | 0.711 | Published zero-shot |
| **—** | **`M37` (`M30 + Crop 25% + Front Loss`) + Q-Path/flip/clamp** | **5.3M** | **0.585** | **0.866** | **0.514** | **Ours (single 5.3M laptop model, 8k steps)** |
| 15 | PatchTST (trained per dataset) | — | 0.587 | 0.849 | 0.574 | Published per-dataset baseline |
| **—** | **`M24` (`+RoPE + ctx 2048 / H 512`) + Q-Path/flip/clamp** | 5.6M | 0.601 | 0.883 | 0.522 | Ours (Phase 2 #1 single lever) |
| **—** | **`M6 · Bins→Bins` (30k steps + flip/clamp)** | 5.6M | 0.628 | 0.913 | 0.613 | Ours (Chronos-v1 style baseline) |
| 16 | Moirai-small | 14M | 0.650 | 0.946 | 0.727 | Published zero-shot |
| 17 | Chronos-small | 46M | 0.663 | 0.892 | 0.733 | Published (bins) |
| **—** | **`M4 · Patch→Q` (clean anchor, 8k steps)** | 5.6M | 0.664 | 0.956 | 0.630 | Ours (ablation anchor) |
| 18 | TimesFM v1 | 200M | 0.680 | 1.077 | 0.849 | Published reference |
| **—** | **`M1 · Patch→Q` (+10 % Synth v1, 8k steps)** | 5.6M | 0.707 | 1.019 | 0.665 | Ours (first prototype) |
| — | Seasonal Naive | — | 1.000 | 1.000 | 1.000 | Benchmark reference |

---

## Repository Structure

```text
tsfm-gift-eval/
├── preprocess/   # Parquet EDA audit (878 GB), stratified memmap builder, calendar sidecar, window sampler, Synth v2
├── model/        # PyTorch TSFM, declarative block graph (arch.py), JSON->PyTorch config bridge, unified trainer, baselines
│   └── configs/  # All JSON model configs (editable & creatable directly from the localhost App) + YAML presets
├── eval/         # 97-config GIFT-Eval runner (Q-Path/flip/clamp/ensemble), metrics, leaderboard builder & error notebook
│   └── notebooks/error_analysis_story.ipynb  # Executed iterative storytelling notebook + 5 verified figures
├── app/          # Interactive 4-tab Model Lab web app (Ablations A vs B, Compare, Models, Leaderboard, Config Editor)
├── data/         # Tracked lightweight training logs (`data/runs/*/train.jsonl`) and real-series forecasts (`sample_forecasts.json`)
├── reports/      # Official 97-config GIFT-Eval CSVs and aggregated leaderboard/slice tables
├── docs/         # Dataset audit & preprocessing specification (`data_description.md`)
└── tests/        # End-to-end pytest suite covering preprocess, model, JSON config bridge, eval, and app API
```

---

## Quickstart — Interactive Model Lab App

### 1. Clone, install & launch the localhost app

```bash
git clone https://github.com/corodic/tsfm-gift-eval.git
cd tsfm-gift-eval
uv sync --group dev
uv run python -m app --port 8766
```

Open **`http://127.0.0.1:8766`** in your browser. All 34+ trained models, loss curves, GIFT-Eval slice tables, and real GIFT-Eval diagnostic projections load immediately out of the box (no large dataset download needed to explore results).

### 2. What you can do in the App

- **`Ablations` (`#/`)** — Controlled **A → B** pairs grouped across 4 stages (1 variable changed per pair), showing `Val Δ %`, `GIFT CRPS Δ %`, inline arrow plots, key slice impact, and 1-click **`Compare →`**.
- **`Compare` (`#/compare/model-30/model-37`)** — Side-by-side **A vs B** inspector:
  - **Config diff** (defaults to differences only) + side-by-side architecture towers.
  - **KPI & GIFT-Eval slice deltas** (`10S`, `10T`, `M`, `short`, `medium`, `long`).
  - **Superimposed training & validation loss curves** (synchronized hover).
  - **Real GIFT-Eval forecast projections** on 8 diagnostic series (`solar/10T`, `covid_deaths/D`, `electricity/15T`, `bizitobs_l2c/10S`, etc.) with `Raw` vs `Q-Path + tricks` toggle and live `MAE / Coverage 80%`.
- **`Models` (`#/models`)** — Filterable **Ablation Matrix** (`Backbone`, `In→Out`, `Patch`, `Ctx/H`, `RoPE`, `Freq`, `Calendar`, `Conv`, `Scaling`, `Synth`, `Mixup`, `Temp`, `Crop`, `Params`, `Steps`, `Val`, `CRPS`, `MASE`, `MSIS`). Click any model to inspect its interactive block-by-block parameter graph (`#/model/model-34`).
- **`Leaderboard` (`#/leaderboard`)** — Full GIFT-Eval ranking with `Milestones` vs `All runs` toggle and slice projections (`Step size`, `Horizon`, `Variates`, `Domain`).

### 3. Create a Model Config in the App & Launch Training Directly

1. Open any model (e.g. **`http://127.0.0.1:8766/#/model/model-34`**) and click **`Fork config`** (or click the fork icon on any card).
2. Edit global sizes (`context_length`, `patch_length`, `d_model`, `max_horizon`), toggle/reorder architecture blocks (`RoPE`, `Conv1D`, `Coprime`, `Freq`, `Calendar`, `Causal`, `Bins` vs `Patch`), and set training hyperparameters (`steps`, `batch_size`, `lr`, `crop_prob`, `horizon_weight`, `synth_prob`) in the **`Save & Train`** panel. Parameter counts and tensor shapes validate live against `model/arch.py`.
3. Click **`Save to model/configs/<id>.json`** — the server validates the config via `POST /api/configs` and writes `model/configs/<id>.json`.
4. Launch PyTorch training directly from that saved JSON config:

```bash
uv run python -m model.train model/configs/<id>.json --data data/gep
```

Training and validation metrics stream live to `data/runs/<id>/train.jsonl`, so the localhost app automatically displays the live `training` badge and real-time loss curves as it trains.

---

## Full Training & Evaluation Pipeline

```bash
# 1. Build stratified GiftEvalPretrain memmap + timestamp calendar sidecar
uv run python -m preprocess.download_gep --out data/gep --max-points 3000000
uv run python -m preprocess.make_gep_ts --data data/gep --out data/gep_ts

# 2. Train from any App JSON config or YAML preset (supports cuda / mps / cpu)
uv run python -m model.train model/configs/model-34.json --data data/gep --steps 8000
# Or run the flagship L4 preset:
uv run python -m model.train model/configs/presets/l4_flagship_bigdata.yaml

# 3. Evaluate zero-shot on official 97-config GIFT-Eval (requires `uv sync --group eval`)
uv run python -m eval.gifteval runs/<id>/best.pt --name <id>
uv run python -m eval.gifteval runs/<id>/best.pt --name <id>_qpath --qpath 5 --flip --clamp-nonneg

# 4. Sync new runs & rebuild leaderboard tables for the App
uv run python -m eval.import_runs --source .
uv run python -m eval.gift_eval
```

---

## Key Controlled A vs B Findings

| Stage | Controlled Test (A → B) | Pair | GIFT CRPS (A → B) | Δ % | Key Effect |
|---|---|---|---:|---:|---|
| 1 · Input/Output | `Patch→Q` vs `Bins→Bins` (clean data) | `M4 → M7` | `0.664 → 0.679` | `+2.3 %` | Patch wins once noisy Synth v1 is removed |
| 1 · Scaling | `mean/std` vs `Robust (median/IQR)` | `M4 → M17` | `0.664 → 0.759` | `+14.3 %` | Fails on intermittent series (`IQR = 0`) |
| 1 · Phase | `p=16` **without** RoPE | `M4 → M14` | `0.664 → 0.672` | `+1.2 %` | Absolute positions fail to generalize shifts |
| 1 · Time | `+ RoPE` | `M4 → M21` | `0.664 → 0.641` | **`−3.5 %`** | Relative-distance attention unlocks phase |
| 2 · Phase | `+ Conv1D stem` (on `p=32`) | `M21 → M22` | `0.641 → 0.626` | **`−2.3 %`** | `10T −18 %` |
| 2 · Phase | `p=16` **with** RoPE | `M21 → M23` | `0.641 → 0.625` | **`−2.4 %`** | `10T −19 %` (`144 / 16 = 9` exact) |
| 2 · Context | `ctx 1024/H 256 → ctx 2048/H 512` | `M21 → M24` | `0.641 → 0.608` | **`−5.2 %`** | #1 single lever (`10S −17 %`, `MSIS −13 %`) |
| 3 · Short Series | `+ Crop 25% + Front Loss` | `M30 → M37` | `0.612 → 0.598` | **`−2.3 %`** | **`Monthly −9.7 %`**, `5.3M` beats PatchTST (`0.585` QP) |
| 3 · Multi-Scale | `+ Multi-Tokenizer (16 + 7 + 25)` | `M30 → M36` | `0.612 → 0.617` | `+0.8 %` | `covid_deaths/D −19 %`, `10T −9 %` (removing `25` improves `0.597→0.593`) |
| 4 · Scaling L4 | `5.3M/8k → 39.5M/35k` (`347M` pts) | `M30 → M33` | `0.612 → 0.590` | **`−3.6 %`** | Clean model scaling (`val −4.6 %`) |
| 4 · BigData L4 | `+ 1.45B pts + Crop/Front Loss` (`55k`) | `M33 → M34` | `0.590 → 0.567` | **`−3.9 %`** | Gains across all 6 slices RAW |
| 4 · Inference | `+ Q-Path (K=5) + flip + clamp` | `M34 → M34+` | `0.567 → 0.552` | **`−2.7 %`** | **`MSIS 0.491`**, passes Sundial-base (`0.559`) |

See the executed visual analysis notebook in [`eval/notebooks/error_analysis_story.ipynb`](eval/notebooks/error_analysis_story.ipynb) and the dataset specification in [`docs/data_description.md`](docs/data_description.md).

---

## Tests & Quality Checks

```bash
uv run ruff check
uv run pytest
```
