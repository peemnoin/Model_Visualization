import pandas as pd
import numpy as np

# Load raw power grid data
df_raw = pd.read_csv(r"c:\Users\DELL\OneDrive\เดสก์ท็อป\Visualization_Experiment_PowerGrid\Crossformer\datasets\power_grid.csv")

# Print timestamps for the target window
dates = df_raw['date'].values[27994 : 27994 + 96]
pv_power = df_raw['PV_Power'].values[27994 : 27994 + 96]

print("Index, Timestamp, PV_Power")
for i in range(0, 96, 4):  # print every hour (4 steps * 15 min = 1 hour)
    print(f"{i:2d}: {dates[i]} -> {pv_power[i]:.3f} W")
