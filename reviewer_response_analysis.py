from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
)

# ============================================================
# PROJECT
# ============================================================
PROJECT_DIR = Path(r"C:\proyecto_app_etc")
OUT_DIR = PROJECT_DIR / "outputs_review"
OUT_DIR.mkdir(exist_ok=True)

# Allow imports from C:\proyecto_app_etc
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

# IMPORTANT:
# Reuse the SAME preprocessing, features, RF hyperparameters and
# LOSO splitting functions as the operational model.
from src.data_processor import load_and_clean
from src.model_trainer import (
    features_targets,
    _build_pipelines,
    _splits_for_task,
    _proba_class_one,
)

N_SPLITS = 6


# ============================================================
# METRICS
# ============================================================
def regression_metrics(y_true, y_pred):
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def classification_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)

    if len(np.unique(y_true)) >= 2:
        roc = float(roc_auc_score(y_true, y_prob))
        pr = float(average_precision_score(y_true, y_prob))
    else:
        roc = np.nan
        pr = np.nan

    return {
        "ROC_AUC": roc,
        "PR_AUC": pr,
        "Brier": float(brier_score_loss(y_true, y_prob)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "Rainy_pct": float(100 * np.mean(y_true)),
    }


# ============================================================
# LOAD EXACT DATA PIPELINE USED BY THE APPLICATION
# ============================================================
print("Loading data with src.data_processor.load_and_clean() ...")
df = load_and_clean()
df = df.sort_values(["id_estacion", "fecha"]).reset_index(drop=True)

# ETo dataset: exact target used by model_trainer.py
df_eto = df[df["etc_penman"].notna()].copy()

# Rainfall dataset: exact binary target prepared by data_processor.py
df_rain = df[df["lluvia_bin"].notna()].copy()
df_rain["lluvia_bin"] = df_rain["lluvia_bin"].astype("int8")

# Same station-validity rule used in model_trainer.py:
# rainfall LOSO is restricted to stations containing both classes.
has_pos = df_rain.groupby("id_estacion", observed=True)["lluvia_bin"].apply(
    lambda s: (s == 1).any()
)
has_neg = df_rain.groupby("id_estacion", observed=True)["lluvia_bin"].apply(
    lambda s: (s == 0).any()
)
valid_stations = has_pos[has_pos].index.intersection(has_neg[has_neg].index)

if len(valid_stations) >= 1:
    df_rain_cv = df_rain[df_rain["id_estacion"].isin(valid_stations)].copy()
else:
    df_rain_cv = df_rain.copy()


# ============================================================
# DATASET / COVERAGE
# ============================================================
coverage = (
    df_eto.groupby("id_estacion")["fecha"]
    .agg(["min", "max", "count"])
    .reset_index()
    .rename(
        columns={
            "id_estacion": "station",
            "min": "start_date",
            "max": "end_date",
            "count": "n_eto",
        }
    )
)

coverage.to_csv(OUT_DIR / "coverage_by_station_exact_model.csv", index=False)


# ============================================================
# ETo — EXACT SAME FEATURES, PIPELINE AND LOSO AS model_trainer
# ============================================================
X_e, y_e, _, g_e, feats = features_targets(df_eto)
splits_e, cv_strategy_e, unique_groups_e = _splits_for_task(
    X_e, g_e, N_SPLITS
)

eto_rows = []
eto_pred_parts = []

print("\nRunning ETo LOSO with exact model_trainer.py configuration ...")

for fold, (tr_idx, te_idx) in enumerate(splits_e, start=1):
    rfr_pipe, _ = _build_pipelines()

    rfr_pipe.fit(X_e.iloc[tr_idx], y_e[tr_idx])
    pred = rfr_pipe.predict(X_e.iloc[te_idx])

    y_true = y_e[te_idx]
    station = str(df_eto.iloc[te_idx]["id_estacion"].iloc[0])

    m = regression_metrics(y_true, pred)
    eto_rows.append(
        {
            "fold": fold,
            "station": station,
            "n": len(te_idx),
            "R2": m["R2"],
            "RMSE": m["RMSE"],
            "MAE": m["MAE"],
        }
    )

    eto_pred_parts.append(
        pd.DataFrame(
            {
                "station": station,
                "y_true": y_true,
                "y_pred": pred,
            }
        )
    )

    print(
        f"  {station}: n={len(te_idx):,}, "
        f"R2={m['R2']:.4f}, RMSE={m['RMSE']:.4f}, MAE={m['MAE']:.4f}"
    )

eto_by_station = pd.DataFrame(eto_rows).sort_values("station")
eto_by_station.to_csv(OUT_DIR / "eto_loso_by_station_exact_model.csv", index=False)

eto_all = pd.concat(eto_pred_parts, ignore_index=True)
eto_pooled = regression_metrics(
    eto_all["y_true"].to_numpy(),
    eto_all["y_pred"].to_numpy(),
)

eto_fold_mean = {
    "R2_mean": float(eto_by_station["R2"].mean()),
    "RMSE_mean": float(eto_by_station["RMSE"].mean()),
    "MAE_mean": float(eto_by_station["MAE"].mean()),
}


# ============================================================
# RAINFALL — EXACT SAME FEATURES, PIPELINE AND LOSO AS model_trainer
# NOTE: model_trainer.py evaluates the uncalibrated RF within LOSO;
# isotonic calibration is used only for the final full-data saved model.
# ============================================================
X_c, _, y_c, g_c, _ = features_targets(df_rain_cv)
splits_c, cv_strategy_c, unique_groups_c = _splits_for_task(
    X_c, g_c, N_SPLITS
)

rain_rows = []
rain_pred_parts = []

print("\nRunning rainfall LOSO with exact model_trainer.py configuration ...")

for fold, (tr_idx, te_idx) in enumerate(splits_c, start=1):
    _, rfc_pipe = _build_pipelines()

    rfc_pipe.fit(X_c.iloc[tr_idx], y_c[tr_idx])
    prob = _proba_class_one(rfc_pipe, X_c.iloc[te_idx])

    y_true = y_c[te_idx]
    station = str(df_rain_cv.iloc[te_idx]["id_estacion"].iloc[0])

    m = classification_metrics(y_true, prob)

    rain_rows.append(
        {
            "fold": fold,
            "station": station,
            "n": len(te_idx),
            "ROC_AUC": m["ROC_AUC"],
            "PR_AUC": m["PR_AUC"],
            "Brier": m["Brier"],
            "F1": m["F1"],
            "Rainy_pct": m["Rainy_pct"],
        }
    )

    rain_pred_parts.append(
        pd.DataFrame(
            {
                "station": station,
                "y_true": y_true,
                "y_prob": prob,
            }
        )
    )

    print(
        f"  {station}: n={len(te_idx):,}, "
        f"ROC-AUC={m['ROC_AUC']:.4f}, Brier={m['Brier']:.4f}"
    )

rain_by_station = pd.DataFrame(rain_rows).sort_values("station")
rain_by_station.to_csv(
    OUT_DIR / "rain_loso_by_station_exact_model.csv",
    index=False,
)

rain_all = pd.concat(rain_pred_parts, ignore_index=True)
rain_pooled = classification_metrics(
    rain_all["y_true"].to_numpy(),
    rain_all["y_prob"].to_numpy(),
)

rain_fold_mean = {
    "ROC_AUC_mean": float(rain_by_station["ROC_AUC"].mean()),
    "PR_AUC_mean": float(rain_by_station["PR_AUC"].mean()),
    "Brier_mean": float(rain_by_station["Brier"].mean()),
    "F1_mean": float(rain_by_station["F1"].mean()),
}


# ============================================================
# COMBINED TABLE FOR REVIEWER / SUPPLEMENTARY MATERIAL
# ============================================================
combined = eto_by_station[
    ["station", "n", "R2", "RMSE", "MAE"]
].rename(columns={"n": "n_ETo"})

rain_small = rain_by_station[
    ["station", "n", "ROC_AUC", "Brier"]
].rename(columns={"n": "n_rain"})

combined = combined.merge(rain_small, on="station", how="outer")
combined = combined.sort_values("station")

combined.to_csv(
    OUT_DIR / "Table_S2_station_specific_LOSO_exact_model.csv",
    index=False,
)


# ============================================================
# SUMMARY
# ============================================================
summary_rows = [
    {
        "task": "ETo_fold_mean",
        **eto_fold_mean,
    },
    {
        "task": "ETo_pooled",
        "R2_mean": eto_pooled["R2"],
        "RMSE_mean": eto_pooled["RMSE"],
        "MAE_mean": eto_pooled["MAE"],
    },
    {
        "task": "Rain_fold_mean",
        **rain_fold_mean,
    },
    {
        "task": "Rain_pooled",
        "ROC_AUC_mean": rain_pooled["ROC_AUC"],
        "PR_AUC_mean": rain_pooled["PR_AUC"],
        "Brier_mean": rain_pooled["Brier"],
        "F1_mean": rain_pooled["F1"],
    },
]
summary = pd.DataFrame(summary_rows)
summary.to_csv(OUT_DIR / "loso_summary_exact_model.csv", index=False)


# ============================================================
# EXCEL OUTPUT
# ============================================================
excel_path = OUT_DIR / "reviewer_station_LOSO_exact_model.xlsx"

with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
    combined.to_excel(writer, sheet_name="Table_S2", index=False)
    eto_by_station.to_excel(writer, sheet_name="ETo_by_station", index=False)
    rain_by_station.to_excel(writer, sheet_name="Rain_by_station", index=False)
    summary.to_excel(writer, sheet_name="Summary", index=False)
    coverage.to_excel(writer, sheet_name="Coverage", index=False)


# ============================================================
# CONSOLE REPORT
# ============================================================
print("\n============================================================")
print("EXACT MODEL CONFIGURATION")
print("============================================================")
print("Features:")
print(feats)
print(f"ETo CV strategy: {cv_strategy_e}")
print(f"Rain CV strategy: {cv_strategy_c}")

print("\n=== ETo station-specific LOSO ===")
print(eto_by_station.to_string(index=False))

print("\n=== ETo arithmetic mean across station folds ===")
print(
    f"R2={eto_fold_mean['R2_mean']:.6f} | "
    f"RMSE={eto_fold_mean['RMSE_mean']:.6f} | "
    f"MAE={eto_fold_mean['MAE_mean']:.6f}"
)

print("\n=== ETo pooled LOSO ===")
print(
    f"R2={eto_pooled['R2']:.6f} | "
    f"RMSE={eto_pooled['RMSE']:.6f} | "
    f"MAE={eto_pooled['MAE']:.6f}"
)

print("\n=== Rain station-specific LOSO ===")
print(rain_by_station.to_string(index=False))

print("\n=== Rain arithmetic mean across station folds ===")
print(
    f"ROC-AUC={rain_fold_mean['ROC_AUC_mean']:.6f} | "
    f"Brier={rain_fold_mean['Brier_mean']:.6f}"
)

print("\n=== Rain pooled LOSO ===")
print(
    f"ROC-AUC={rain_pooled['ROC_AUC']:.6f} | "
    f"Brier={rain_pooled['Brier']:.6f}"
)

print("\nFiles written to:")
print(OUT_DIR)
print("\nMain reviewer table:")
print(combined.to_string(index=False))
