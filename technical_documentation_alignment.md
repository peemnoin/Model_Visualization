# Technical Documentation: Data Alignment & Horizon Mapping Across Forecasting Models

## 1. The Core Paradox: Same Dataset, Different Data Coordinates

A common pitfall in comparing machine learning models is assuming that if multiple architectures are trained and evaluated on the same raw file—in this case, `power_grid.csv`—their output prediction arrays will share identical indexing. In practice, the internal array indices of saved predictions (`.npy` or `.npz` files) are rarely identical.

### Data Splitting Discrepancies
The discrepancy in this project arises because the baseline models and the custom hybrid architecture use different chronological partitions for their training, validation, and testing sets:
* **PatchTST & Crossformer (Baseline Models):** These models were evaluated using a standard train/val/test split of **70% Train / 10% Validation / 20% Test**. In a dataset of 34,752 chronological rows, a 20% test partition allocates the last **6,950 rows** for the test split, placing the start of the test split at raw index **27,802**.
* **Our Hybrid Model:** This custom model uses a split of **70% Train / 15% Validation / 15% Test** (leaving 5,214 rows for test). However, during evaluation and predictions export, a shifted window offset was applied, resulting in a prediction dataset of 4,447 windows starting target forecasts at raw index **26,370**.

### The "Massive Book" Analogy
To understand this paradox visually, imagine a massive 300-page book representing the complete chronological sensor dataset. 
* The baseline models are assigned to read the "test chapter" starting exactly on page 240 (index 27,802) through to the end.
* The Hybrid model is assigned a "test chapter" that begins earlier, on page 220 (index 26,370).
* If you ask all models to predict the content of "Window 0" of their respective chapters, the baseline models will predict the content starting at page 240, while the Hybrid model will predict the content starting at page 220. Thus, their internal index `0` refers to entirely different timestamps in the raw timeline.

---

## 2. Mathematical Mapping & Index Alignment

To perform a scientifically valid comparison, the visualization pipeline must synchronize these mismatched coordinate systems to "lock onto" the exact same 24-hour target window. 

The pipeline achieves this by identifying a shared target anchor timestamp and mathematically calculating the corresponding sliding window index for each model:

### Alignment Coordinates
* **Target Anchor:** Raw Global Index **`27,994`** of `power_grid.csv`. This target window represents the 24-hour cycle starting on **2017-10-22 14:30:00** and ending on **2017-10-23 14:15:00** (96 steps at 15-minute intervals).
* **Baseline Coordinate (Crossformer / PatchTST):**
  $$\text{Window Index} = \text{Target Raw Index} - \text{Baseline Test Start} = 27,994 - 27,802 = 192$$
  Thus, we extract sliding window **Index `192`** from the Crossformer (`pred.npy`) and PatchTST (`pred.npy`) arrays.
* **Hybrid Coordinate:**
  $$\text{Window Index} = \text{Target Raw Index} - \text{Hybrid Test Start} = 27,994 - 26,370 = 1624$$
  Thus, we extract sliding window **Index `1624`** from the Hybrid model (`test_predictions.npz`) array.

### Verification Step
To verify the precision of this alignment, the pipeline extracts the ground truth arrays from the aligned coordinates and computes the Mean Absolute Error (MAE) between them:
$$\text{MAE} = \frac{1}{H} \sum_{h=1}^{H} |Y^{\text{Baseline}}_{192, h} - Y^{\text{Hybrid}}_{1624, h}|$$
The computed MAE is **~0.0000005 Watts**, confirming that both models are successfully synchronized on the exact same diurnal cycle.

---

## 3. The 24-Hour Horizon Limitation (`--pred_len 96`)

A key limitation of the generated visualization is that it only displays a single 24-hour window rather than a continuous multi-day forecast. This is a direct consequence of the model design and storage structures.

### Fixed Horizon Forecasting Mechanics
The models are trained with a fixed sequence prediction length (`--pred_len 96` in the configuration). This parameter forces the network architecture to output exactly 96 values (representing a 24-hour forecast at a 15-minute cadence) based on a lookback window of 96 steps:

$$\hat{Y}_{t+1, \dots, t+96} = f(X_{t-95, \dots, t})$$

The output arrays stored in `.npy` and `.npz` files are multi-dimensional blocks of shape `[N, 96, 1]` (where $N$ is the number of sliding windows). Each row index in these arrays is a standalone "snapshot" of a 24-hour prediction horizon starting at stride $t$, rather than a single continuous timeline. Plotting index 192 yields the 24-hour forecast block starting at that step; it cannot naturally extend beyond the 96 steps.

### Future Engineering for Multi-Day Forecasts
To show a continuous multi-day forecast, the following post-processing approaches are required:
1. **Autoregressive Rolling Forecast:** The model predicts steps $t+1 \dots t+96$. To forecast the next day, the predicted values are appended to the input context, and the model is run recursively:
   $$\hat{Y}_{t+97, \dots, t+192} = f(\hat{Y}_{t+1, \dots, t+96})$$
2. **Successive Window Concatenation:** If predictions have already been generated in a sliding window with stride $S = 96$, the successive independent windows can be stitched together end-to-end:
   $$\text{Timeline} = [Y_{0, 1\dots96}, Y_{1, 1\dots96}, \dots]$$
   This is implemented in `postprocess.py` using a *last-write-wins* overlapping resolution scheme.

---

## 4. Architectural Strengths & Visualization Insights

The final visualization provides critical insights into the performance differences between the custom Hybrid model and the baseline architectures:

```
200 W +--------------------------------------------------- Ground Truth (Actual)
      |                       *  *
150 W |                     *  /\  *                     Our Hybrid Model
      |                    *  /  \  *                    (Peak: 134.59 W)
100 W |                  *   /    \   *                  Crossformer (Peak: 108.13 W)
      |                *    /      \    *                PatchTST (Peak: 106.80 W)
 50 W |              *     /        \     *
      |            *      /          \      *
  0 W +----------*-------/------------\-------*----------- Night-time Zeroes
      0         12      68           92      96
                  (Night Masking)      (Zoom Inset)
```

### Key Visual Observations
* **Peak Tracking Capability:** **Our Hybrid Model** tracks the Ground Truth peak up to **`134.59` Watts**, showing strong responsiveness to midday solar irradiance. In contrast, **Crossformer** and **PatchTST** underpredict the peak, flattening out around **`108.13` Watts** and **`106.80` Watts** respectively. The Hybrid model's combination of temporal patching (PatchTST) and multivariate channel cross-attention (Crossformer) allows it to better capture peak weather features (like $G_{tilt}$ and $T_{air}$) that correlate with high generation.
* **Physical Consistency Clipping:** By applying `np.clip(val, 0, None)` in the post-processing pipeline, we eliminated negative values (which are physically impossible for solar output) from the predictions. This keeps the curves clean and aligned with the zero line.
* **Night Masking:** The raw preprocessing forces values to `0.0` Watts between 21:00 and 05:00. This is clearly visible as a flat line from step 12 to step 60, where all models align perfectly on the zero line, removing sensor noise and improving nighttime visualization.
