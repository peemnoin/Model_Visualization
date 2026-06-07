import pandas as pd
import numpy as np

# Load raw power grid data
df_raw = pd.read_csv(r"c:\Users\DELL\OneDrive\เดสก์ท็อป\Visualization_Experiment_PowerGrid\Crossformer\datasets\power_grid.csv")

# Window 1: target starts at raw index 27898 (idx = 0 of sliding windows on 20% test split)
w1 = df_raw.iloc[27898 : 27898 + 96]
print("--- Window 1 (starts at raw index 27898, targets Crossformer idx 0) ---")
print("Dates:", w1['date'].min(), "to", w1['date'].max())
print("Min={:.3f}, Max={:.3f}, Mean={:.3f}".format(w1['PV_Power'].min(), w1['PV_Power'].max(), w1['PV_Power'].mean()))

# Window 2: target starts at raw index 27994 (idx = 96 of sliding windows on 20% test split)
w2 = df_raw.iloc[27994 : 27994 + 96]
print("\n--- Window 2 (starts at raw index 27994, targets Crossformer idx 96) ---")
print("Dates:", w2['date'].min(), "to", w2['date'].max())
print("Min={:.3f}, Max={:.3f}, Mean={:.3f}".format(w2['PV_Power'].min(), w2['PV_Power'].max(), w2['PV_Power'].mean()))
