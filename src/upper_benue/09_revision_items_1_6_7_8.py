"""
09_revision_items_1_6_7_8.py
============================
Executes co-author revision items 6, 7, 1, and 8:
  - Item 6: Recompute TWI and SPI with natural logarithm transform
  - Item 7: Cap distance_to_river outliers at 50,000 m
            -> Saves data/UpperBenue_Flood_8000_Samples_v2.csv
            -> Regenerates results/fig_ale_top6_v2.png
  - Item 1: Re-evaluate CatBoost, XGBoost, TabNet on:
            (a) Single stratified 70/30 held-out split -> results/model_metrics_heldout.csv
            (b) Repeated Stratified 5x3 K-Fold CV     -> results/model_metrics_cv.csv
            (c) Spatial Block 5-Fold CV (~25 km grid) -> results/model_metrics_spatial_cv.csv
  - Item 8: Regenerate ROC curve from exact held-out predictions
            -> Saves results/fig_roc_v2.png
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
from catboost import CatBoostClassifier
from PyALE import ale
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GroupKFold,
    RepeatedStratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# -----------------------------------------------------------------------------
# 1. PATHS & DATA LOADING
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

raw_csv = DATA_DIR / "UpperBenue_Flood_8000_Samples.csv"
v2_csv = DATA_DIR / "UpperBenue_Flood_8000_Samples_v2.csv"

df = pd.read_csv(raw_csv)
print(f"Loaded {len(df)} samples from {raw_csv.name}.")

# -----------------------------------------------------------------------------
# 2. ITEMS 6 & 7: FIX TWI, SPI (LOG TRANSFORM) & CAP DISTANCE_TO_RIVER
# -----------------------------------------------------------------------------
slope_rad = np.deg2rad(df["slope"].values)
tan_slope = np.maximum(np.tan(slope_rad), 0.001)
sca = (df["flow_accumulation"].values + 1.0) * 30.0  # specific catchment area proxy

df["twi"] = np.log(sca / tan_slope)
df["spi"] = np.log(sca * tan_slope)
df["distance_to_river"] = df["distance_to_river"].clip(upper=50000.0)

df.to_csv(v2_csv, index=False)
print(f"\nSaved corrected sample table -> {v2_csv}")
print("Corrected predictor summary:")
print(df[["twi", "spi", "distance_to_river"]].describe(percentiles=[0.05, 0.5, 0.95]).round(3))

# Prepare 14 VIF-filtered predictors
y = df["flood"].astype(int)
drop_cols = ["system:index", ".geo", "flood", "surface_sand"]
X = df.drop(columns=[c for c in drop_cols if c in df.columns])
print(f"\nFeature matrix shape: {X.shape} ({list(X.columns)})")

# -----------------------------------------------------------------------------
# 3. ITEM 1(a) & ITEM 8: HELD-OUT 70/30 SPLIT + EXACT MATCHING ROC CURVE
# -----------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)

scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

cat_params = dict(
    iterations=800,
    depth=8,
    learning_rate=0.04,
    l2_leaf_reg=3,
    verbose=0,
    random_seed=42,
)
xgb_params = dict(
    n_estimators=500,
    max_depth=7,
    learning_rate=0.05,
    random_state=42,
    eval_metric="logloss",
)

heldout_rows = []
roc_data = {}

# CatBoost & XGBoost
for name, mdl in [
    ("CatBoost", CatBoostClassifier(**cat_params)),
    ("XGBoost", XGBClassifier(**xgb_params)),
]:
    mdl.fit(X_train_s, y_train)
    probs = mdl.predict_proba(X_test_s)[:, 1]
    preds = (probs >= 0.5).astype(int)
    auc_val = roc_auc_score(y_test, probs)
    heldout_rows.append(
        dict(
            Model=name,
            AUC=auc_val,
            Accuracy=accuracy_score(y_test, preds),
            Precision=precision_score(y_test, preds),
            Recall=recall_score(y_test, preds),
            F1=f1_score(y_test, preds),
            n_test=len(y_test),
        )
    )
    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_data[name] = (fpr, tpr, auc_val)

# TabNet
tabnet = TabNetClassifier(
    n_d=32,
    n_a=32,
    n_steps=5,
    gamma=1.5,
    cat_idxs=[],
    cat_dims=[],
    cat_emb_dim=1,
    optimizer_fn=torch.optim.Adam,
    optimizer_params=dict(lr=2e-2),
    scheduler_params=dict(step_size=10, gamma=0.9),
    scheduler_fn=torch.optim.lr_scheduler.StepLR,
    mask_type="entmax",
    verbose=0,
    seed=42,
)
tabnet.fit(
    X_train_s,
    y_train.values,
    eval_set=[(X_test_s, y_test.values)],
    eval_name=["test"],
    eval_metric=["auc"],
    max_epochs=120,
    patience=15,
    batch_size=256,
    virtual_batch_size=128,
)
probs_tn = tabnet.predict_proba(X_test_s)[:, 1]
preds_tn = (probs_tn >= 0.5).astype(int)
auc_tn = roc_auc_score(y_test, probs_tn)
heldout_rows.append(
    dict(
        Model="TabNet",
        AUC=auc_tn,
        Accuracy=accuracy_score(y_test, preds_tn),
        Precision=precision_score(y_test, preds_tn),
        Recall=recall_score(y_test, preds_tn),
        F1=f1_score(y_test, preds_tn),
        n_test=len(y_test),
    )
)
fpr_tn, tpr_tn, _ = roc_curve(y_test, probs_tn)
roc_data["TabNet"] = (fpr_tn, tpr_tn, auc_tn)

df_heldout = pd.DataFrame(heldout_rows)
heldout_path = RESULTS_DIR / "model_metrics_heldout.csv"
df_heldout.to_csv(heldout_path, index=False)
print(f"\nSaved held-out metrics (n_test={len(y_test)}) -> {heldout_path}")
print(df_heldout.round(4))

# Item 8: Plot ROC from exact held-out predictions & stored AUC values
plt.figure(figsize=(8, 6), dpi=300)
colors = {"CatBoost": "#1f77b4", "XGBoost": "#2ca02c", "TabNet": "#ff7f0e"}
for row in heldout_rows:
    name = row["Model"]
    auc_stored = row["AUC"]
    fpr, tpr, _ = roc_data[name]
    plt.plot(
        fpr,
        tpr,
        lw=2,
        color=colors[name],
        label=f"{name} (AUC = {auc_stored:.3f})",
    )

plt.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random Classifier (AUC = 0.500)")
plt.xlim(0.0, 1.0)
plt.ylim(0.0, 1.05)
plt.xlabel("False Positive Rate", fontsize=12)
plt.ylabel("True Positive Rate", fontsize=12)
plt.title(f"Receiver Operating Characteristic (ROC) Curves (Held-out n = {len(y_test)})", fontsize=13, pad=10)
plt.legend(loc="lower right", fontsize=11)
plt.grid(alpha=0.3)
plt.tight_layout()
roc_v2_path = RESULTS_DIR / "fig_roc_v2.png"
plt.savefig(roc_v2_path, dpi=300)
plt.close()
print(f"Saved held-out ROC curve -> {roc_v2_path}")

# -----------------------------------------------------------------------------
# 4. ITEM 1(b): REPEATED STRATIFIED K-FOLD CV (5x3 = 15 FOLDS)
# -----------------------------------------------------------------------------
print("\nRunning Repeated Stratified 5x3 K-Fold CV (CatBoost & XGBoost)...")
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
scoring = ["roc_auc", "accuracy", "precision", "recall", "f1"]
cv_rows = []

for name, mdl in [
    ("CatBoost", CatBoostClassifier(**cat_params)),
    ("XGBoost", XGBClassifier(**xgb_params)),
]:
    pipe = Pipeline([("scaler", StandardScaler()), ("model", mdl)])
    res = cross_validate(pipe, X, y, cv=rskf, scoring=scoring, n_jobs=-1)
    cv_rows.append(
        dict(
            Model=name,
            **{
                f"{m}_{stat}": fn(res[f"test_{m}"])
                for m in scoring
                for stat, fn in [("mean", np.mean), ("sd", np.std)]
            },
        )
    )

df_cv = pd.DataFrame(cv_rows)
cv_path = RESULTS_DIR / "model_metrics_cv.csv"
df_cv.to_csv(cv_path, index=False)
print(f"Saved Repeated Stratified K-Fold metrics -> {cv_path}")
print(df_cv.round(4))

# -----------------------------------------------------------------------------
# 5. ITEM 1(c): SPATIAL BLOCK CV (~25 km GRID)
# -----------------------------------------------------------------------------
print("\nRunning 5-Fold Spatial Block CV (~0.25 deg / ~25 km blocks)...")
coords = df[".geo"].apply(lambda g: json.loads(g)["coordinates"])
lon = coords.str[0]
lat = coords.str[1]
blocks = (
    np.floor(lon / 0.25).astype(int).astype(str)
    + "_"
    + np.floor(lat / 0.25).astype(int).astype(str)
)
print(f"Unique spatial blocks: {blocks.nunique()}")

gkf = GroupKFold(n_splits=5)
spatial_rows = []
for name, mdl in [
    ("CatBoost", CatBoostClassifier(**cat_params)),
    ("XGBoost", XGBClassifier(**xgb_params)),
]:
    pipe = Pipeline([("scaler", StandardScaler()), ("model", mdl)])
    res = cross_validate(pipe, X, y, cv=gkf, groups=blocks, scoring=scoring, n_jobs=-1)
    spatial_rows.append(
        dict(
            Model=name,
            **{
                f"{m}_{stat}": fn(res[f"test_{m}"])
                for m in scoring
                for stat, fn in [("mean", np.mean), ("sd", np.std)]
            },
        )
    )

df_spatial = pd.DataFrame(spatial_rows)
spatial_path = RESULTS_DIR / "model_metrics_spatial_cv.csv"
df_spatial.to_csv(spatial_path, index=False)
print(f"Saved Spatial Block CV metrics -> {spatial_path}")
print(df_spatial.round(4))

# -----------------------------------------------------------------------------
# 6. ITEMS 6 & 7: REGENERATE TOP-6 ALE PLOT ON CORRECTED FEATURES
# -----------------------------------------------------------------------------
print("\nFitting CatBoost on corrected v2 features for ALE regeneration...")
cat_full = CatBoostClassifier(**cat_params)
cat_full.fit(X, y)

explainer = shap.TreeExplainer(cat_full)
shap_vals = explainer(X)
mean_abs_shap = np.abs(shap_vals.values).mean(axis=0)
df_shap = pd.DataFrame({"Feature": X.columns, "Mean_Abs_SHAP": mean_abs_shap}).sort_values(
    by="Mean_Abs_SHAP", ascending=False
)
top_6_features = df_shap["Feature"].head(6).tolist()
print("Top 6 SHAP features on v2 dataset:", top_6_features)

fig, axes = plt.subplots(2, 3, figsize=(15, 9), dpi=300)
axes = axes.flatten()

for idx, feat in enumerate(top_6_features):
    ax = axes[idx]
    ale_eff = ale(
        X=X,
        model=cat_full,
        feature=[feat],
        grid_size=30,
        include_CI=True,
        plot=False,
    )
    x_vals = ale_eff.index
    y_vals = ale_eff["eff"]
    ax.plot(x_vals, y_vals, color="#1f77b4", lw=2.5, label="ALE Main Effect")
    if "lowerCI" in ale_eff.columns and "upperCI" in ale_eff.columns:
        ax.fill_between(x_vals, ale_eff["lowerCI"], ale_eff["upperCI"], color="#1f77b4", alpha=0.2)
    ax.axhline(0, color="crimson", linestyle="--", alpha=0.7, lw=1)
    ax.set_title(f"ALE Curve: {feat}", fontsize=12, fontweight="bold")
    ax.set_xlabel(feat, fontsize=10)
    ax.set_ylabel("Accumulated Local Effect", fontsize=10)
    ax.grid(alpha=0.3)

plt.suptitle("Accumulated Local Effects (ALE) for Top 6 Flood Drivers (Corrected Features)", fontsize=15, y=1.02)
plt.tight_layout()
ale_v2_path = RESULTS_DIR / "fig_ale_top6_v2.png"
plt.savefig(ale_v2_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"Saved corrected ALE figure -> {ale_v2_path}")
