import pandas as pd
import numpy as np

# Load predictions
cf_true_raw = np.load(r"c:\Users\DELL\OneDrive\เดสก์ท็อป\Visualization_Experiment_PowerGrid\visualization_model\model_predict_file\CrossFormer\true.npy")
cf_pred_raw = np.load(r"c:\Users\DELL\OneDrive\เดสก์ท็อป\Visualization_Experiment_PowerGrid\visualization_model\model_predict_file\CrossFormer\pred.npy")
pt_pred_raw = np.load(r"c:\Users\DELL\OneDrive\เดสก์ท็อป\Visualization_Experiment_PowerGrid\visualization_model\model_predict_file\PathTST\pred.npy")
hybrid_true = np.load(r"c:\Users\DELL\OneDrive\เดสก์ท็อป\Visualization_Experiment_PowerGrid\visualization_model\model_predict_file\HybridModel\test_predictions.npz")['trues']
hybrid_pred = np.load(r"c:\Users\DELL\OneDrive\เดสก์ท็อป\Visualization_Experiment_PowerGrid\visualization_model\model_predict_file\HybridModel\test_predictions.npz")['preds']

# Scaler stats
cf_mean = 22.61891609
cf_std = 51.7357462

def get_window_data(cf_idx, pt_idx, hb_idx):
    cf_true = cf_true_raw[cf_idx, :, 0] * cf_std + cf_mean
    cf_pred = cf_pred_raw[cf_idx, :, 0] * cf_std + cf_mean
    pt_pred = pt_pred_raw[pt_idx, :, 0] * cf_std + cf_mean
    hb_true = hybrid_true[hb_idx, :, 0]
    hb_pred = hybrid_pred[hb_idx, :, 0]
    return cf_true, cf_pred, pt_pred, hb_true, hb_pred

print("=== Window 1: CF idx 96, PT idx 96, HB idx 1528 ===")
cf_t1, cf_p1, pt_p1, hb_t1, hb_p1 = get_window_data(96, 96, 1528)
print("True Max:       {:.3f}".format(hb_t1.max()))
print("PatchTST Max:   {:.3f}".format(pt_p1.max()))
print("Crossformer Max:{:.3f}".format(cf_p1.max()))
print("Hybrid Max:     {:.3f}".format(hb_p1.max()))
print("PatchTST MAE:   {:.3f}".format(np.abs(pt_p1 - hb_t1).mean()))
print("Crossformer MAE:{:.3f}".format(np.abs(cf_p1 - hb_t1).mean()))
print("Hybrid MAE:     {:.3f}".format(np.abs(hb_p1 - hb_t1).mean()))

print("\n=== Window 2: CF idx 192, PT idx 192, HB idx 1624 ===")
cf_t2, cf_p2, pt_p2, hb_t2, hb_p2 = get_window_data(192, 192, 1624)
print("True Max:       {:.3f}".format(hb_t2.max()))
print("PatchTST Max:   {:.3f}".format(pt_p2.max()))
print("Crossformer Max:{:.3f}".format(cf_p2.max()))
print("Hybrid Max:     {:.3f}".format(hb_p2.max()))
print("PatchTST MAE:   {:.3f}".format(np.abs(pt_p2 - hb_t2).mean()))
print("Crossformer MAE:{:.3f}".format(np.abs(cf_p2 - hb_t2).mean()))
print("Hybrid MAE:     {:.3f}".format(np.abs(hb_p2 - hb_t2).mean()))
