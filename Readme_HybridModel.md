# Power-Grid Forecasting — Hybrid PatchTST + Crossformer

This project provides an end-to-end, production-grade PyTorch pipeline for multivariate time-series solar (PV) power forecasting. It fuses two state-of-the-art Transformer architectures:
1. **PatchTST**: Splits each channel's time-series sequence into overlapping patches and applies attention over the temporal patch tokens.
2. **Crossformer**: Implements a cross-variable attention stage to capture dependencies across different features (e.g., weather metrics, air temperature, solar irradiance, and PV power generation).

---

## 🎯 Project Objective

Solar power generation is highly dependent on ambient weather conditions and exhibits strong periodic patterns (diurnal and seasonal). The objective is to forecast future PV power generation (`PV_Power`) over a multi-step horizon (e.g., 96 steps, representing 24 hours ahead at a 15-minute resolution) given a lookback window of historical metrics.

By leveraging multiple input features (like temperature `T_air`, global horizontal irradiance `G_h`, tilted irradiance `G_tilt`, wind speed `W_s`, and wind direction `W_d`), the model learns complex cross-channel interactions to predict the target solar power output accurately.

---

## 📂 Codebase & Architecture Overview

```
Power-Grid-Project/
├── data/                       # Raw input CSV data
├── checkpoints/                # Model checkpoints and trained scaler weights
├── outputs/                    # Output plots, prediction arrays, and CSV reports
├── src/
│   ├── config.py               # Central configuration classes (CFG)
│   ├── data_loader.py          # Data ingestion, cleaning, resampling, and scaling
│   ├── dataset.py              # PyTorch Sliding Window Dataset implementation
│   ├── model.py                # Core Hybrid PatchTST + Crossformer model architecture
│   ├── train.py                # Model training loop, optimization, and validation
│   ├── evaluate.py             # Evaluation module with horizon-specific metrics
│   ├── predict.py              # Single-window prediction and visualization utility
│   └── utils.py                # Helper utilities (metrics, seeding, device picker)
├── train.py                    # Root entrypoint for training
├── evaluate.py                 # Root entrypoint for evaluation
├── predict.py                  # Root entrypoint for inference & visualization
├── postprocess.py              # Root entrypoint for business-ready CSV flattening & plotting
├── inspect_csvs_v2.py          # Utility to validate dataset files and columns
└── requirements.txt            # Project dependencies
```

### Module Explanations

1. **`src/config.py`**:
   Houses the `Config` dataclass storing all parameters—data directories, splits, window sizes (lookback of 96, horizon of 96), learning rate, and model dimensions.
2. **`src/data_loader.py`**:
   Automatically finds and concatenates all valid CSV files. It is equipped with defensive checks to skip invalid or binary files (like PDFs disguised as CSVs) and automatically handles alternate column names (case-insensitive detection for columns like `Time`, `date`, `Timestamp`). It resamples data to a fixed frequency (15-minute intervals by default), performs chronological splits (to avoid data leakage), and fits a `StandardScaler` on the training set only.
3. **`src/dataset.py`**:
   Yields inputs `X` with shape `[Lookback, Features]` and labels `Y` with shape `[Horizon, 1]`.
4. **`src/model.py`**:
   Implements the hybrid model:
   - **Patching**: Reshapes inputs to `[Batch * Features, Lookback]` and slices them into patches.
   - **Time Attention**: Learns temporal features within each channel individually (PatchTST style).
   - **Cross-Variable Attention**: Reshapes tensors to align channels and applies self-attention across variables at each patch position (Crossformer style).
   - **Prediction Head**: A linear-gelu-mlp projecting patch features directly to the forecasting horizon.
5. **`src/postprocess.py`**:
   Aggregates predicted sliding-windows using a **last-write-wins** strategy to handle overlapping segments, generating a unified flat timeline CSV and creating detailed comparison and error distribution charts.

---

## ⚡ How to Run the Pipeline

Follow these commands in order to execute the pipeline and view the forecast results.

### 1. Install Dependencies
Ensure you have Python 3.8+ installed, then run:
```bash
pip install -r requirements.txt
```

### 2. Inspect and Validate the Data
Run the diagnostic script to ensure there are no corrupted files or structural mismatch errors in your `data/` folder:
```bash
python inspect_csvs_v2.py
```
*(Note: This utility automatically skips PDF files disguised as CSVs and reports valid datasets.)*

### 3. Train the Model
Train the model on the chronological training splits. The weights of the best validation epoch and the scaler will be saved in `checkpoints/`:
```bash
python train.py
```
*Tip: To run a fast trial or if training on CPU is slow, you can reduce the epochs in `src/config.py` (e.g., set `epochs = 5` instead of `50`).*

### 4. Evaluate Test Metrics
Compute quantitative metrics (MAE, RMSE, MAPE) on the unseen test set split. It will print out step-specific metrics (for 24, 48, and 96 steps ahead) as well as save the predictions to a `.npz` file:
```bash
python evaluate.py
```

### 5. Generate Inference Plots
Generate initial step-wise prediction plots and overall average error charts under `outputs/`:
```bash
python predict.py
```

### 6. Perform Post-Processing & Export Final Results
Convert the raw sliding-window tensors into a unified business-ready timeline. This resolves overlap regions and generates publication-quality visualization sheets (including a 24h peak zoom-in and error distribution analyses):
```bash
python postprocess.py --npz outputs/test_predictions.npz
```

All final results, including **`predictions.csv`**, **`forecast_vs_actual.png`**, and **`error_distribution.png`**, will be available inside the `outputs/` directory.
