import pandas as pd
import numpy as np

# Load raw power grid data
df_raw = pd.read_csv(r"c:\Users\DELL\OneDrive\เดสก์ท็อป\Visualization_Experiment_PowerGrid\Crossformer\datasets\power_grid.csv")

# Load Hybrid model test predictions
hybrid_true = np.load(r"c:\Users\DELL\OneDrive\เดสก์ท็อป\Visualization_Experiment_PowerGrid\visualization_model\model_predict_file\HybridModel\test_predictions.npz")['trues']

n_hb = len(hybrid_true)
hb_start_idx = 26274 + 96  # 26370

# Slice the raw data to match the length and window structure
raw_pv = df_raw['PV_Power'].values
hb_target_reconstructed = np.zeros((n_hb, 96))

for i in range(n_hb):
    hb_target_reconstructed[i] = raw_pv[hb_start_idx + i : hb_start_idx + i + 96]

mae = np.abs(hb_target_reconstructed - hybrid_true[:, :, 0]).mean()
print(f"Overall MAE of Hybrid true against reconstructed raw data at offset {hb_start_idx}: {mae:.8f}")
