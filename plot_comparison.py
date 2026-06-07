import os
import numpy as np
import matplotlib.pyplot as plt

# 1. Define paths to the prediction files
cf_true_path = r"c:\Users\DELL\OneDrive\เดสก์ท็อป\Visualization_Experiment_PowerGrid\visualization_model\model_predict_file\CrossFormer\true.npy"
cf_pred_path = r"c:\Users\DELL\OneDrive\เดสก์ท็อป\Visualization_Experiment_PowerGrid\visualization_model\model_predict_file\CrossFormer\pred.npy"
pt_pred_path = r"c:\Users\DELL\OneDrive\เดสก์ท็อป\Visualization_Experiment_PowerGrid\visualization_model\model_predict_file\PathTST\pred.npy"
hybrid_path = r"c:\Users\DELL\OneDrive\เดสก์ท็อป\Visualization_Experiment_PowerGrid\visualization_model\model_predict_file\HybridModel\test_predictions.npz"

# 2. Load the predictions and ground truths
print("[plot] Loading data files...")
cf_true_raw = np.load(cf_true_path)
cf_pred_raw = np.load(cf_pred_path)
pt_pred_raw = np.load(pt_pred_path)

hybrid_data = np.load(hybrid_path)
hybrid_pred = hybrid_data['preds']
hybrid_true = hybrid_data['trues']

# 3. Inverse Scaling Transformation (StandardScaler parameters for PV_Power target)
# Project scaler stats: PV_Power mean ~ 22.61891609, std ~ 51.7357462
mean = 22.61891609
std = 51.7357462

print("[plot] Applying inverse scaling...")
# Crossformer and PatchTST are in scaled units, so unscale them
# Crossformer target is index 0
cf_true_unscaled = cf_true_raw[..., 0] * std + mean
cf_pred_unscaled = cf_pred_raw[..., 0] * std + mean
# PatchTST is also in scaled units
pt_pred_unscaled = pt_pred_raw[..., 0] * std + mean

# The Hybrid Model predictions are already unscaled (in Watts)
hb_true_unscaled = hybrid_true[..., 0]
hb_pred_unscaled = hybrid_pred[..., 0]

# 4. Target Window Selection (Window 2, raw index 27994)
# Crossformer and PatchTST test split starts at raw index 27802.
# So window index 192 has target starting at raw index 27802 + 192 = 27994.
# Hybrid Model predictions start at raw index 26370.
# So window index 1624 has target starting at raw index 26370 + 1624 = 27994.
cf_idx = 192
pt_idx = 192
hb_idx = 1624

true_curve = hb_true_unscaled[hb_idx]  # Use Hybrid ground truth (they are identical)
pt_curve = pt_pred_unscaled[pt_idx]
cf_curve = cf_pred_unscaled[cf_idx]
hb_curve = hb_pred_unscaled[hb_idx]

# Clamping predictions to 0 as PV power cannot be negative (physically invalid)
pt_curve = np.clip(pt_curve, 0, None)
cf_curve = np.clip(cf_curve, 0, None)
hb_curve = np.clip(hb_curve, 0, None)

time_steps = np.arange(96)

# 5. Professional & Scientific Plotting Setup
print("[plot] Generating comparison visualization...")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "font.size": 11,
    "axes.linewidth": 1.0,
    "grid.linewidth": 0.6,
    "grid.alpha": 0.4,
    "legend.framealpha": 0.95,
})

fig, ax = plt.subplots(figsize=(12, 7.5), dpi=300)

# Main Plotting
ax.plot(time_steps, true_curve, color="black", linewidth=2.5, linestyle="-", label="Ground Truth (Actual)")
ax.plot(time_steps, pt_curve, color="#1f77b4", linewidth=1.8, linestyle="--", label="PatchTST Predictions")
ax.plot(time_steps, cf_curve, color="#ff7f0e", linewidth=1.8, linestyle="--", label="Crossformer Predictions")
ax.plot(time_steps, hb_curve, color="#d62728", linewidth=2.5, linestyle="-", label="Our Hybrid Model")

# Labeling and styling main plot
ax.set_title("Forecasting Performance Comparison for Power Grid PV Generation", fontsize=15, fontweight="bold", pad=15)
ax.set_ylabel("Solar Power Output (Watts)", fontsize=12, fontweight="medium", labelpad=10)
ax.set_xlabel("Time Steps (15-Minute Intervals over 24 Hours)", fontsize=12, fontweight="medium", labelpad=10)
ax.set_xlim(0, 95)
ax.set_ylim(-10, 230)
ax.grid(True, linestyle=":")
ax.legend(loc="upper left", frameon=True, shadow=False, borderpad=0.8, edgecolor="#d1d1d1")

# 6. Zoom Inset Configuration
# Position inset: middle-left region where power is zero (during night-time flat line steps 12-60)
# Coordinate bounds: [x_lower_left, y_lower_left, width, height] relative to axis (0 to 1)
axins = ax.inset_axes([0.18, 0.35, 0.40, 0.45])

axins.plot(time_steps, true_curve, color="black", linewidth=2.0, linestyle="-")
axins.plot(time_steps, pt_curve, color="#1f77b4", linewidth=1.5, linestyle="--")
axins.plot(time_steps, cf_curve, color="#ff7f0e", linewidth=1.5, linestyle="--")
axins.plot(time_steps, hb_curve, color="#d62728", linewidth=2.0, linestyle="-")

# Set limits to focus on the midday peak and fluctuations (steps 68 to 92)
# Step 68 is 07:30, Step 92 is 13:30
axins.set_xlim(68, 92)
axins.set_ylim(25, 210)
axins.grid(True, linestyle=":")
axins.tick_params(labelsize=9)

# Shaded background highlight for the zoomed region on the main plot
ax.axvspan(68, 92, color="gray", alpha=0.08, label="_nolegend_")

# Indicate the zoom area on the main plot with connector lines
rectpatch, connectorpatches = ax.indicate_inset_zoom(axins, edgecolor="gray", alpha=0.3)
for cp in connectorpatches:
    cp.set_linewidth(0.8)
    cp.set_linestyle(":")

# 7. Save output
output_dir = r"c:\Users\DELL\OneDrive\เดสก์ท็อป\Visualization_Experiment_PowerGrid\outputs"
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "reproduction_comparison.png")

plt.tight_layout()
fig.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"[plot] Visualization successfully saved to: {output_path}")
