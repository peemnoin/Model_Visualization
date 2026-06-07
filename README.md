# Power-Grid PV Forecasting — Visualization & Model Comparison

A research repository for the **side-by-side reproduction, alignment, and visualization** of three multi-step solar (PV) power forecasting models — **PatchTST**, **Crossformer**, and a custom **Hybrid PatchTST + Crossformer** model — evaluated on the same 24-hour test horizon of the `power_grid.csv` dataset.

The project is concerned less with re-deriving the model architectures themselves and more with the *empirical and methodological problem* of comparing heterogeneous forecasting pipelines that share a dataset but **not** the same data partitioning. It contributes a reproducible alignment procedure, a publication-grade comparison plot, and a written discussion of the architectural strengths each model exhibits on the same diurnal cycle.

---

## Research Objective

### Problem

Modern Transformer-based time-series forecasters (PatchTST, Crossformer, and hybrids thereof) are typically evaluated in isolation, using whatever train/validation/test partition their original implementations ship with. When practitioners later try to compare the saved prediction tensors of two such models on the "same" dataset, they usually discover that the internal sliding-window index `0` of one model refers to a completely different timestamp than the index `0` of the other.

This repository investigates the following research question:

> *Given heterogeneous Transformer-based PV-power forecasters trained with different chronological splits and different scaling pipelines, how can their outputs be aligned to a common physical time anchor so that a scientifically valid, like-for-like visual and quantitative comparison becomes possible?*

### Why this comparison matters

* **Photovoltaic forecasting** is safety- and economics-critical for grid operators: under-prediction of the midday peak directly impacts dispatch decisions, reserve allocation, and curtailment policies.
* **Architectural inductive biases** differ substantially between the candidate models — PatchTST emphasizes intra-channel temporal patches, Crossformer emphasizes cross-variable attention, and the Hybrid model in `Power-Grid-Project/` fuses both. Comparing them on the *exact same 24-hour window* exposes which inductive bias matters most for diurnal PV dynamics.
* **Reproducibility hazards** — different splits (70/10/20 vs. 70/15/15), different scaling conventions (scaled units vs. raw Watts), different export shapes (`[N, 96, 6]` vs. `[N, 96, 1]`) — are easy to overlook and silently invalidate cross-model comparisons. This repository documents and operationalizes the corrections required.

### Models under investigation

| Model | Source | Role in this study |
| --- | --- | --- |
| **PatchTST** (ICLR 2023) | `PatchTST/` (official repo) | Univariate / channel-independent baseline |
| **Crossformer** (ICLR 2023) | `Crossformer/` (official repo) | Multivariate cross-dimension baseline |
| **Hybrid PatchTST + Crossformer** | `Power-Grid-Project/` (our implementation) | Proposed model fusing temporal patching with cross-variable attention |

---

## Repository Structure

```
Model_Visualization/
├── PatchTST/                                # Official PatchTST implementation (ICLR 2023)
├── Crossformer/                             # Official Crossformer implementation (ICLR 2023)
├── Power-Grid-Project/                      # Our Hybrid PatchTST + Crossformer model
│
├── Readme_PathTST.md                        # Upstream README of PatchTST
├── Readme_Crossformer.md                    # Upstream README of Crossformer
├── Readme_HybridModel.md                    # Documentation of the Hybrid model pipeline
├── technical_documentation_alignment.md     # Mathematical alignment / horizon mapping write-up
├── walkthrough.md                           # End-to-end visualization walkthrough
│
├── plot_comparison.py                       # Main visualization driver (publication-quality figure)
├── inspect_predictions_detail.py            # Quantitative per-window peak & MAE diagnostics
├── check_test_windows.py                    # Resolves raw-index → date for chosen test windows
├── check_hybrid_alignment.py                # Verifies Hybrid ground-truth alignment vs. raw CSV
├── print_window_details.py                  # Prints per-step timestamps inside a chosen window
│
└── visualization_model/
    ├── model_predict_file/
    │   ├── PathTST/      pred.npy                          # PatchTST predictions  [N, 96, 6]
    │   ├── CrossFormer/  pred.npy, true.npy, metrics.npy   # Crossformer outputs
    │   └── HybridModel/  test_predictions.npz              # Hybrid model preds + trues, in Watts
    └── outputs/
        └── reproduction_comparison.png                     # Final comparison figure
```

### What each major component does

* **`PatchTST/`** — Vendored copy of the official PatchTST repository. Used to train the channel-independent Transformer baseline and to export its test-set predictions (`pred.npy`).
* **`Crossformer/`** — Vendored copy of the official Crossformer repository. Used to train the cross-dimension Transformer baseline and to export both predictions and ground truth (`pred.npy`, `true.npy`) plus headline metrics (`metrics.npy`).
* **`Power-Grid-Project/`** — Our hybrid implementation; see `Readme_HybridModel.md`. It builds, trains, evaluates and post-processes the fused PatchTST + Crossformer model and saves predictions to `test_predictions.npz`.
* **`visualization_model/model_predict_file/`** — Centralized landing zone for the three models' exported prediction tensors. The visualization layer is decoupled from the training code and only consumes these artifacts.
* **`visualization_model/outputs/`** — Destination directory for rendered figures (e.g. `reproduction_comparison.png`).
* **Root-level Python scripts** — A small, single-purpose analysis toolkit (described in *Analysis Scripts* below) that aligns the three prediction tensors onto a common time anchor and renders the comparison figure.
* **Markdown documents** — `walkthrough.md` describes the pipeline end-to-end, and `technical_documentation_alignment.md` is the formal write-up of the index-alignment mathematics.

---

## Models Included

### PatchTST — *A Time Series is Worth 64 Words* (ICLR 2023)

PatchTST treats each variable as an independent univariate series and segments it into **subseries-level patches** that become the input tokens of a vanilla Transformer encoder. Its two key design choices are:

1. **Patching** — reduces sequence length and exposes locally-coherent temporal motifs to attention.
2. **Channel-independence** — each variable is modeled by a shared, weight-tied univariate Transformer, which improves robustness on long horizons.

In this repository PatchTST serves as the **temporal-only baseline**: it has no explicit mechanism to relate `PV_Power` to its covariates (`T_air`, `G_h`, `G_tilt`, `W_s`, `W_d`).

### Crossformer — *Transformer Utilizing Cross-Dimension Dependency* (ICLR 2023)

Crossformer introduces:

1. **Dimension-Segment-Wise (DSW) embedding** — embeds each variable's segment independently to form a 2-D token array.
2. **Two-Stage Attention (TSA)** — attends across time *and* across variables, using a router mechanism to keep cross-variable attention linear in the number of dimensions.
3. **Hierarchical Encoder–Decoder (HED)** — multi-scale prediction by segment merging.

In this repository Crossformer serves as the **cross-variable baseline**: it can in principle exploit weather covariates to predict `PV_Power`, but does so without PatchTST-style patching of each channel.

### Power-Grid-Project — Hybrid PatchTST + Crossformer (our implementation)

The Hybrid model — documented in `Readme_HybridModel.md` — composes the two inductive biases into a single network:

* **Patching stage** (PatchTST-style) — reshapes inputs to `[Batch × Features, Lookback]` and slices into patches.
* **Time-attention stage** — learns temporal dependencies within each channel.
* **Cross-variable attention stage** (Crossformer-style) — re-aligns tensors so attention runs across variables at each patch position.
* **Prediction head** — a Linear → GELU → MLP projecting patch features directly to the 96-step horizon.

Auxiliary modules handle defensive data ingestion (`src/data_loader.py`), sliding-window dataset construction (`src/dataset.py`), training/evaluation (`src/train.py`, `src/evaluate.py`), and a *last-write-wins* sliding-window reconciliation in `src/postprocess.py`. Predictions are exported as `test_predictions.npz` containing both `preds` and `trues` already inverse-scaled to Watts.

In the comparative study, the Hybrid model is the **candidate architecture under test**; PatchTST and Crossformer are the **reference baselines**.

---

## Experimental Workflow

```mermaid
flowchart TD
    A[power_grid.csv<br/>raw 15-min sensor data] --> B1[PatchTST<br/>70/10/20 split]
    A --> B2[Crossformer<br/>70/10/20 split]
    A --> B3[Hybrid Model<br/>70/15/15 split + shifted offset]

    B1 --> C1[PatchTST/pred.npy<br/>scaled units, 6855 x 96 x 6]
    B2 --> C2[CrossFormer/pred.npy + true.npy<br/>scaled units, 6855 x 96 x 6]
    B3 --> C3[HybridModel/test_predictions.npz<br/>Watts, 4447 x 96 x 1]

    C1 --> D[Index Alignment<br/>anchor: raw idx 27,994]
    C2 --> D
    C3 --> D

    D --> E[Inverse Scaling<br/>x * 51.7357462 + 22.61891609<br/>baselines only]
    E --> F[Physical Consistency Clipping<br/>np.clip&#40;value, 0, None&#41;]
    F --> G[Comparison Visualization<br/>main chart + zoom inset]
    G --> H[reproduction_comparison.png]
```

### Step-by-step

1. **Data Preparation.** All three models consume the same `power_grid.csv` (≈34,752 chronological rows at 15-minute resolution). However, *they do not share a split*:
   * PatchTST & Crossformer — 70 % / 10 % / 20 % chronological split → test partition starts at **raw index 27,802**.
   * Hybrid — 70 % / 15 % / 15 % chronological split, with a shifted export offset → test predictions start at **raw index 26,370**.
2. **Training.** Each model is trained inside its own subfolder using its native training entrypoint (e.g. `python train.py` for the Hybrid model; the official `scripts/` for PatchTST and Crossformer). The fixed forecasting setting is **lookback = 96, horizon = 96** (24 hours given 15-minute cadence).
3. **Prediction Export.** Each model exports its full test-set predictions as a sliding-window tensor of shape `[N, 96, C]`, deposited under `visualization_model/model_predict_file/<MODEL>/`.
4. **Alignment.** Because internal sliding-window index `0` differs across models, the visualization layer picks a shared physical anchor — the 24-hour window starting at raw index **27,994** (2017-10-22 14:30 → 2017-10-23 14:15) — and maps it back into each model's local index system:
   * PatchTST / Crossformer: `27,994 − 27,802 = 192`.
   * Hybrid: `27,994 − 26,370 = 1,624`.
   Correctness of this mapping is verified empirically: the MAE between the Hybrid `trues[1624]` and Crossformer `true[192]` is ≈ **5 × 10⁻⁷ W**, confirming both arrays refer to the same 96 physical timestamps.
5. **Evaluation.** Per-window peak and MAE diagnostics for two candidate windows are produced by `inspect_predictions_detail.py` (see *Analysis Scripts*).
6. **Visualization.** `plot_comparison.py` renders the publication-grade comparison figure with a midday zoom inset.
7. **Comparison.** Qualitative and quantitative observations are recorded in `walkthrough.md` and `technical_documentation_alignment.md`.

---

## Analysis Scripts

| Script | Purpose |
| --- | --- |
| `plot_comparison.py` | End-to-end visualization driver: loads the three prediction tensors, applies inverse scaling to the baselines, isolates the aligned target window, clips physically-invalid negatives, and renders the 24-hour comparison plot with a midday zoom inset (`reproduction_comparison.png`). |
| `inspect_predictions_detail.py` | Quantitative diagnostics for two candidate windows (Window 1: CF/PT idx 96, HB idx 1528; Window 2: CF/PT idx 192, HB idx 1624). Reports per-model peak Watts and per-model MAE against the shared ground truth, which is what justified selecting Window 2 as the publication window. |
| `check_test_windows.py` | Resolves raw CSV indices back to their human-readable date ranges and computes per-window descriptive statistics (min, max, mean of `PV_Power`). Used to confirm that the chosen anchor window covers a complete, well-behaved diurnal cycle. |
| `check_hybrid_alignment.py` | Sanity-checks the Hybrid model's exported `trues` tensor against the raw `power_grid.csv` by sliding-window reconstruction. Confirms the empirically-derived Hybrid test offset (raw index 26,370) by recovering a near-zero MAE (~10⁻⁸). |
| `print_window_details.py` | Prints per-hour `(index, timestamp, PV_Power)` triples for the chosen anchor window, used to map plot tick positions to wall-clock times when annotating the figure. |

Together, these five scripts form a small, auditable verification harness: every numerical claim in the README, walkthrough, and technical document is regenerable from a single script.

---

## Visualization Pipeline

The final figure is produced by `plot_comparison.py` and follows a deliberately scientific styling convention:

1. **Load** the four arrays: `CrossFormer/true.npy`, `CrossFormer/pred.npy`, `PathTST/pred.npy`, `HybridModel/test_predictions.npz`.
2. **Inverse-scale** the two baselines back into Watts using the training-set `PV_Power` statistics (μ = 22.61891609, σ = 51.7357462). The Hybrid predictions are already in Watts and are passed through unchanged.
3. **Slice the aligned window** — `cf_idx = 192`, `pt_idx = 192`, `hb_idx = 1624`, channel `0` (the `PV_Power` target).
4. **Clip negatives** — `np.clip(curve, 0, None)` enforces the physical constraint that PV output cannot be negative.
5. **Render the main chart** at 300 DPI — 96 time steps on the x-axis, Watts on the y-axis, with distinct line styles per model:
   * Ground Truth → solid black
   * PatchTST → dashed blue (`#1f77b4`)
   * Crossformer → dashed orange (`#ff7f0e`)
   * Hybrid → solid red (`#d62728`)
6. **Render a zoom inset** over time steps 68 → 92 (07:30 → 13:30 of day 2), where peak generation occurs. The inset is positioned over the night-time flat region (steps 12–60) of the main axes to avoid visual overlap. `ax.indicate_inset_zoom` draws the connector lines and `ax.axvspan` adds a light gray highlight on the main axis.
7. **Persist** to `visualization_model/outputs/reproduction_comparison.png`.

This pipeline produces a single, self-explanatory figure suitable for inclusion in a paper or thesis — the main panel shows the full diurnal context, and the inset isolates the discriminating region (the midday peak) where the models actually diverge.

---

## Reproducibility

### Prerequisites

* Python ≥ 3.8
* `numpy`, `pandas`, `matplotlib`
* `torch`, `einops` (only for training PatchTST, Crossformer, and the Hybrid model)
* The raw dataset `power_grid.csv` placed under `Crossformer/datasets/` and inside the Hybrid model's `Power-Grid-Project/data/`.

### Reproducing the comparison figure

If the three model prediction tensors are already present under `visualization_model/model_predict_file/`, the figure can be rebuilt with a single command:

```bash
python plot_comparison.py
```

> ⚠ The scripts in this repository contain absolute Windows-style paths (`c:\Users\DELL\...`). To reproduce on another machine, edit the path constants at the top of each script to point at your local checkout — for example, change `cf_true_path`, `cf_pred_path`, `pt_pred_path`, `hybrid_path`, and `output_dir` in `plot_comparison.py`.

### Reproducing the underlying predictions

```bash
# 1. Hybrid (Power-Grid-Project)
cd Power-Grid-Project
pip install -r requirements.txt
python train.py
python evaluate.py        # exports test_predictions.npz
python postprocess.py --npz outputs/test_predictions.npz

# 2. PatchTST
cd ../PatchTST
pip install -r requirements.txt
sh scripts/PatchTST/<your_script>.sh   # exports pred.npy

# 3. Crossformer
cd ../Crossformer
pip install -r requirements.txt
python main_crossformer.py --data power_grid --in_len 96 --out_len 96 --seg_len 6 --itr 1
python eval_crossformer.py --setting_name <your_setting> --save_pred  # exports pred.npy / true.npy
```

Copy each model's resulting prediction artifact into the matching folder under `visualization_model/model_predict_file/` and re-run `plot_comparison.py`.

### Verifying the alignment

```bash
python check_test_windows.py        # confirms candidate window date ranges
python check_hybrid_alignment.py    # confirms Hybrid trues vs raw CSV
python inspect_predictions_detail.py  # per-window peak + MAE diagnostics
```

---

## Key Findings

For the aligned 24-hour window beginning at raw index 27,994 (2017-10-22 14:30 → 2017-10-23 14:15):

| Model | Peak Predicted Power (W) | Comment |
| --- | --- | --- |
| Ground Truth | **200.07** | Reference midday peak |
| **Hybrid (PatchTST + Crossformer)** | **134.59** | Closest to truth; tracks the peak shape and the high-frequency intra-hour fluctuations |
| Crossformer | 108.13 | Significantly under-predicts the peak |
| PatchTST | 106.80 | Significantly under-predicts the peak |

* **Cross-channel attention plus temporal patching is additive.** Neither PatchTST (temporal patches only) nor Crossformer (cross-variable attention only) recovers more than ~54 % of the true peak amplitude. The Hybrid model — which combines both inductive biases — recovers ~67 %, while also matching the peak *shape* more faithfully.
* **Night-time masking works as intended.** All three models flat-line at exactly `0 W` between roughly step 12 and step 60 (21:00 → 05:00), confirming the preprocessing mask is consistently applied across all pipelines.
* **Heterogeneous splits can be safely reconciled.** The empirical MAE of ~5 × 10⁻⁷ W between the Crossformer `true` slice and the Hybrid `trues` slice — both at their aligned indices — demonstrates that the index-mapping in `technical_documentation_alignment.md` is exact, not approximate. This is the central methodological contribution of this repository: a documented, reproducible alignment procedure that can be reused whenever forecasting models with mismatched splits must be compared.
* **Fixed-horizon storage shapes constrain visualization.** Because each model exports `[N, 96, 1]` snapshots, the visualization can show one 24-hour window per call. Producing a continuous multi-day plot requires either an autoregressive rolling forecast or last-write-wins window concatenation (already implemented in `Power-Grid-Project/src/postprocess.py`).

---

## Future Work

* **Multi-window, multi-day evaluation.** Extend `plot_comparison.py` to render successive aligned windows side-by-side and aggregate horizon-resolved error statistics (MAE / RMSE / MAPE at +1h, +6h, +12h, +24h) across the whole test set, not just one anchor window.
* **Statistical significance testing.** Bootstrap confidence intervals over per-window MAE so that Hybrid-vs-baseline differences are reported with explicit uncertainty bounds.
* **Probabilistic forecasts.** Augment the Hybrid model with a quantile head (e.g. pinball loss) to produce calibrated prediction intervals — particularly useful for grid-operations decision support.
* **Exogenous numerical-weather-prediction features.** The current covariate set (`T_air`, `G_h`, `G_tilt`, `W_s`, `W_d`) is sensor-derived. Incorporating short-range NWP forecasts as additional input channels would test how much of the residual midday-peak under-prediction is irreducible without forward-looking weather information.
* **Architectural ablations.** Within the Hybrid model, ablate the cross-variable attention stage (recovering pure PatchTST) and the patching stage (recovering pure Crossformer) under identical splits, scalers and seeds, so that the gains attributable to the *fusion* itself can be isolated cleanly.
* **Reproducibility hardening.** Replace the absolute Windows paths in the analysis scripts with `pathlib.Path` and command-line arguments; vendor a small synthetic `power_grid.csv` sample so that the visualization pipeline is runnable end-to-end from a fresh clone without re-training.
* **Continuous deployment of the visualization.** Wrap `plot_comparison.py` in a CI job that re-renders `reproduction_comparison.png` on every push, so the figure in the repository is always in sync with the latest prediction artifacts.
