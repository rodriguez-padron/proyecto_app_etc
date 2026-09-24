from __future__ import annotations

from pathlib import Path
import math
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import GroupKFold


# =========================
# CONFIG
# =========================
PROJECT_DIR = Path(r"C:\proyecto_app_etc")
DATA_FILE = PROJECT_DIR / "data" / "datos_estaciones.csv"
OUT_DIR = PROJECT_DIR / "outputs_review"
OUT_DIR.mkdir(exist_ok=True)

DATE_COL = "fecha"
STATION_COL = "id_estacion"
ETO_COL = "etc_penman"   # variable objetivo de ETo en tu base
RAIN_COL = "precip"

RANDOM_STATE = 42
N_SPLITS = 6

warnings.filterwarnings("ignore")


# =========================
# UTILITIES
# =========================
def extraterrestrial_radiation_mj(lat_deg: np.ndarray, doy: np.ndarray) -> np.ndarray:
    """
    FAO-56 extraterrestrial radiation (Ra) in MJ m-2 d-1
    """
    lat_rad = np.radians(lat_deg)
    dr = 1 + 0.033 * np.cos((2 * np.pi / 365) * doy)
    delta = 0.409 * np.sin((2 * np.pi / 365) * doy - 1.39)
    ws = np.arccos(np.clip(-np.tan(lat_rad) * np.tan(delta), -1.0, 1.0))
    gsc = 0.0820  # MJ m-2 min-1

    ra = (
        (24 * 60 / np.pi)
        * gsc
        * dr
        * (
            ws * np.sin(lat_rad) * np.sin(delta)
            + np.cos(lat_rad) * np.cos(delta) * np.sin(ws)
        )
    )
    return ra


def hargreaves_samani_eto(df: pd.DataFrame) -> np.ndarray:
    """
    Hargreaves-Samani baseline.
    Uses Ra converted from MJ m-2 d-1 to equivalent evaporation via 0.408.
    """
    tmax = df["temp_max"].to_numpy()
    tmin = df["temp_min"].to_numpy()
    tmean = (tmax + tmin) / 2.0
    td = np.maximum(tmax - tmin, 0.0)

    ra_mj = df["ra_mj"].to_numpy()
    ra_mm = 0.408 * ra_mj

    eto_hs = 0.0023 * (tmean + 17.8) * np.sqrt(td) * ra_mm
    return eto_hs


def safe_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return np.nan
    return roc_auc_score(y_true, y_prob)


def safe_pr_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return np.nan
    return average_precision_score(y_true, y_prob)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out[DATE_COL] = pd.to_datetime(out[DATE_COL], format="%m/%d/%Y", errors="coerce")

    out["tmean"] = (out["temp_max"] + out["temp_min"]) / 2.0
    out["tdiff"] = (out["temp_max"] - out["temp_min"]).clip(lower=0.0)

    out["doy"] = out[DATE_COL].dt.dayofyear
    out["sin_doy"] = np.sin(2 * np.pi * out["doy"] / 365.25)
    out["cos_doy"] = np.cos(2 * np.pi * out["doy"] / 365.25)

    out["ra_mj"] = extraterrestrial_radiation_mj(
        out["latitud"].to_numpy(), out["doy"].to_numpy()
    )

    # VPD con hr_media
    es_tmax = 0.6108 * np.exp((17.27 * out["temp_max"]) / (out["temp_max"] + 237.3))
    es_tmin = 0.6108 * np.exp((17.27 * out["temp_min"]) / (out["temp_min"] + 237.3))
    es = (es_tmax + es_tmin) / 2.0
    ea = es * (out["hr_media"] / 100.0)
    out["vpd"] = es - ea

    out["rain_occ"] = (out[RAIN_COL] >= 1.0).astype(int)

    return out


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    ref_brier: float | None = None,
) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    brier = float(brier_score_loss(y_true, y_prob))
    out = {
        "ROC_AUC": float(safe_roc_auc(y_true, y_prob)),
        "PR_AUC": float(safe_pr_auc(y_true, y_prob)),
        "Brier": brier,
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Rainy_pct": float(100 * np.mean(y_true)),
    }
    if ref_brier is not None and np.isfinite(ref_brier) and ref_brier > 0:
        out["Brier_skill_vs_climatology"] = float(1 - brier / ref_brier)
    else:
        out["Brier_skill_vs_climatology"] = np.nan
    return out


# =========================
# LOAD AND PREPARE DATA
# =========================
df_raw = pd.read_csv(DATA_FILE, sep=";")
df = add_engineered_features(df_raw)

required_cols = [
    DATE_COL, STATION_COL, "latitud", "longitud", "altitud",
    "temp_max", "temp_min", "hr_media", "viento", "rad_solar",
    RAIN_COL, ETO_COL, "tmean", "tdiff", "doy", "sin_doy", "cos_doy",
    "ra_mj", "vpd", "rain_occ"
]

df = df.dropna(subset=required_cols).copy()
df = df.sort_values([STATION_COL, DATE_COL]).reset_index(drop=True)

# cobertura por estación
coverage = (
    df.groupby(STATION_COL)[DATE_COL]
    .agg(["min", "max", "count"])
    .reset_index()
    .rename(columns={"min": "start_date", "max": "end_date", "count": "n_records"})
)
coverage["includes_2025_12_31"] = coverage["end_date"] >= pd.Timestamp("2025-12-31")
coverage.to_csv(OUT_DIR / "coverage_by_station.csv", index=False)

# quick dataset summary
summary = pd.DataFrame({
    "metric": ["n_rows", "n_stations", "start_date", "end_date"],
    "value": [len(df), df[STATION_COL].nunique(), df[DATE_COL].min(), df[DATE_COL].max()]
})
summary.to_csv(OUT_DIR / "dataset_summary.csv", index=False)


# =========================
# FEATURES
# =========================
eto_features = [
    "temp_max", "temp_min", "tmean", "hr_media", "viento", "rad_solar",
    "latitud", "longitud", "altitud", "ra_mj", "sin_doy", "cos_doy", "vpd"
]

rain_features = [
    "temp_max", "temp_min", "tmean", "hr_media", "viento", "rad_solar",
    "latitud", "longitud", "altitud", "ra_mj", "sin_doy", "cos_doy", "vpd"
]

X_eto = df[eto_features]
y_eto = df[ETO_COL].astype(float)
X_rain = df[rain_features]
y_rain = df["rain_occ"].astype(int)
groups = df[STATION_COL]


# =========================
# MODELS
# =========================
rf_reg = RandomForestRegressor(
    n_estimators=500,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    bootstrap=True,
)

lin_reg = LinearRegression()

rf_clf = RandomForestClassifier(
    n_estimators=500,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    bootstrap=True,
)

log_reg = LogisticRegression(
    max_iter=2000,
    random_state=RANDOM_STATE,
)

gkf = GroupKFold(n_splits=N_SPLITS)


# =========================
# LOSO ETo
# =========================
eto_fold_rows = []
eto_preds_all = []

for fold, (tr_idx, te_idx) in enumerate(gkf.split(X_eto, y_eto, groups=groups), start=1):
    train = df.iloc[tr_idx].copy()
    test = df.iloc[te_idx].copy()

    station_test = test[STATION_COL].iloc[0]

    # RF
    rf_reg.fit(X_eto.iloc[tr_idx], y_eto.iloc[tr_idx])
    pred_rf = rf_reg.predict(X_eto.iloc[te_idx])

    # Linear regression
    lin_reg.fit(X_eto.iloc[tr_idx], y_eto.iloc[tr_idx])
    pred_lin = lin_reg.predict(X_eto.iloc[te_idx])

    # Hargreaves-Samani
    pred_hs = hargreaves_samani_eto(test)

    for model_name, pred in [
        ("RandomForest", pred_rf),
        ("LinearRegression", pred_lin),
        ("HargreavesSamani", pred_hs),
    ]:
        m = regression_metrics(y_eto.iloc[te_idx].to_numpy(), pred)
        eto_fold_rows.append({
            "fold": fold,
            "station": station_test,
            "model": model_name,
            "n_test": len(te_idx),
            **m,
        })

        tmp = pd.DataFrame({
            "fold": fold,
            "station": station_test,
            "model": model_name,
            "date": test[DATE_COL].to_numpy(),
            "y_true": y_eto.iloc[te_idx].to_numpy(),
            "y_pred": pred,
        })
        eto_preds_all.append(tmp)

eto_fold_metrics = pd.DataFrame(eto_fold_rows)
eto_fold_metrics.to_csv(OUT_DIR / "eto_loso_fold_metrics.csv", index=False)

eto_preds_all = pd.concat(eto_preds_all, ignore_index=True)

eto_pooled_rows = []
for model_name in eto_preds_all["model"].unique():
    sub = eto_preds_all[eto_preds_all["model"] == model_name]
    m = regression_metrics(sub["y_true"].to_numpy(), sub["y_pred"].to_numpy())
    eto_pooled_rows.append({
        "model": model_name,
        "n_total": len(sub),
        **m,
    })

eto_pooled_metrics = pd.DataFrame(eto_pooled_rows)
eto_pooled_metrics.to_csv(OUT_DIR / "eto_pooled_metrics.csv", index=False)


# =========================
# LOSO RAIN
# =========================
rain_fold_rows = []
rain_preds_all = []

for fold, (tr_idx, te_idx) in enumerate(gkf.split(X_rain, y_rain, groups=groups), start=1):
    train = df.iloc[tr_idx].copy()
    test = df.iloc[te_idx].copy()

    station_test = test[STATION_COL].iloc[0]

    # Random Forest
    rf_clf.fit(X_rain.iloc[tr_idx], y_rain.iloc[tr_idx])
    prob_rf = rf_clf.predict_proba(X_rain.iloc[te_idx])[:, 1]

    # Logistic regression
    log_reg.fit(X_rain.iloc[tr_idx], y_rain.iloc[tr_idx])
    prob_log = log_reg.predict_proba(X_rain.iloc[te_idx])[:, 1]

    # Climatology baseline = training rainy-day frequency
    clim_prob = np.full(len(te_idx), y_rain.iloc[tr_idx].mean(), dtype=float)

    # Persistence baseline using previous-day rain occurrence within test station
    test_sorted = test.sort_values(DATE_COL).copy()
    test_sorted["persist_prob"] = test_sorted["rain_occ"].shift(1)
    test_sorted["persist_prob"] = test_sorted["persist_prob"].fillna(y_rain.iloc[tr_idx].mean())
    prob_persist = test_sorted["persist_prob"].to_numpy()

    ref_brier = brier_score_loss(y_rain.iloc[te_idx].to_numpy(), clim_prob)

    for model_name, prob in [
        ("RandomForest", prob_rf),
        ("LogisticRegression", prob_log),
        ("Climatology", clim_prob),
        ("Persistence", prob_persist),
    ]:
        m = classification_metrics(
            y_rain.iloc[te_idx].to_numpy(),
            prob,
            threshold=0.5,
            ref_brier=ref_brier,
        )
        rain_fold_rows.append({
            "fold": fold,
            "station": station_test,
            "model": model_name,
            "n_test": len(te_idx),
            **m,
        })

        tmp = pd.DataFrame({
            "fold": fold,
            "station": station_test,
            "model": model_name,
            "date": test_sorted[DATE_COL].to_numpy() if model_name == "Persistence" else test[DATE_COL].to_numpy(),
            "y_true": test_sorted["rain_occ"].to_numpy() if model_name == "Persistence" else y_rain.iloc[te_idx].to_numpy(),
            "y_prob": prob,
        })
        rain_preds_all.append(tmp)

rain_fold_metrics = pd.DataFrame(rain_fold_rows)
rain_fold_metrics.to_csv(OUT_DIR / "rain_loso_fold_metrics.csv", index=False)

rain_preds_all = pd.concat(rain_preds_all, ignore_index=True)

rain_pooled_rows = []
for model_name in rain_preds_all["model"].unique():
    sub = rain_preds_all[rain_preds_all["model"] == model_name]
    ref_brier = brier_score_loss(sub["y_true"].to_numpy(), np.full(len(sub), sub["y_true"].mean()))
    m = classification_metrics(
        sub["y_true"].to_numpy(),
        sub["y_prob"].to_numpy(),
        threshold=0.5,
        ref_brier=ref_brier,
    )
    rain_pooled_rows.append({
        "model": model_name,
        "n_total": len(sub),
        **m,
    })

rain_pooled_metrics = pd.DataFrame(rain_pooled_rows)
rain_pooled_metrics.to_csv(OUT_DIR / "rain_pooled_metrics.csv", index=False)


# =========================
# EXCEL REPORT
# =========================
with pd.ExcelWriter(OUT_DIR / "reviewer_tables.xlsx", engine="openpyxl") as writer:
    summary.to_excel(writer, sheet_name="dataset_summary", index=False)
    coverage.to_excel(writer, sheet_name="coverage_by_station", index=False)
    eto_fold_metrics.to_excel(writer, sheet_name="eto_fold_metrics", index=False)
    eto_pooled_metrics.to_excel(writer, sheet_name="eto_pooled_metrics", index=False)
    rain_fold_metrics.to_excel(writer, sheet_name="rain_fold_metrics", index=False)
    rain_pooled_metrics.to_excel(writer, sheet_name="rain_pooled_metrics", index=False)


# =========================
# CONSOLE SUMMARY
# =========================
print("\n=== DATASET SUMMARY ===")
print(summary)

print("\n=== COVERAGE BY STATION ===")
print(coverage)

print("\n=== ETO POOLED METRICS ===")
print(eto_pooled_metrics.sort_values("RMSE"))

print("\n=== RAIN POOLED METRICS ===")
print(rain_pooled_metrics.sort_values("Brier"))

print(f"\nFiles written to: {OUT_DIR}")

