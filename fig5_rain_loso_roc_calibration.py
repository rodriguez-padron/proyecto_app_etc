import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import LeaveOneGroupOut
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.calibration import calibration_curve

# =========================
# 1) CONFIG
# =========================
FILENAME = r"C:\proyecto_app_etc\data\datos_estaciones.csv"
SEP = ";"  # tu dataset venía con ';'
threshold_mm = 1.0  # estándar: día lluvioso si precip >= 1 mm

group_col = "id_estacion"  # mismo que usaste en ET0
date_col = "fecha"         # solo si necesitas derivar doy_sin/doy_cos

# Si ya tienes features pre-calculadas en el CSV, usa esas columnas.
# Si no, abajo se derivan doy_sin/doy_cos, ra y vpd igual que tu Fig4.
feature_cols = [
    "temp_max", "temp_min", "hr_media", "viento",
    "rad_solar", "vpd", "ra", "doy_sin", "doy_cos",
    "latitud", "longitud", "altitud"
]

# Candidatos típicos para columna precipitación
precip_candidates = [
    "precip", "precipitacion", "precip_mm", "ppt", "rain", "lluvia",
    "prec_mm", "precipitation"
]

# =========================
# 2) LOAD
# =========================
if not os.path.exists(FILENAME):
    raise FileNotFoundError(f"No se encontró el archivo: {FILENAME}")

df = pd.read_csv(FILENAME, sep=SEP)
df.columns = [c.strip() for c in df.columns]

# =========================
# 3) FIND PRECIP COLUMN
# =========================
precip_col = None
lower_map = {c.lower(): c for c in df.columns}
for cand in precip_candidates:
    if cand in lower_map:
        precip_col = lower_map[cand]
        break

if precip_col is None:
    raise ValueError(
        "No pude detectar la columna de precipitación. "
        f"Columnas disponibles: {list(df.columns)}\n"
        "Solución: define manualmente precip_col en el script."
    )

# =========================
# 4) FEATURE ENGINEERING (si falta algo)
# =========================
# Si ya tienes ra/vpd/doy_sin/doy_cos en el CSV, no recalcula.
# Si faltan, los crea usando el mismo esquema de tu Fig4.

if date_col in df.columns and (("doy_sin" not in df.columns) or ("doy_cos" not in df.columns)):
    df[date_col] = pd.to_datetime(df[date_col])
    doy = df[date_col].dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

# Ra (si falta)
if "ra" not in df.columns:
    if date_col not in df.columns:
        raise ValueError("Falta 'fecha' para calcular Ra. O incluye 'ra' en el CSV.")
    if "latitud" not in df.columns:
        raise ValueError("Falta 'latitud' para calcular Ra. O incluye 'ra' en el CSV.")

    doy = df[date_col].dt.dayofyear
    phi = np.radians(df["latitud"])
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365.0)
    delta = 0.409 * np.sin(2 * np.pi * doy / 365.0 - 1.39)
    omega_s = np.arccos(-np.tan(phi) * np.tan(delta))
    df["ra"] = (24 * 60 / np.pi) * 0.0820 * dr * (
        omega_s * np.sin(phi) * np.sin(delta) +
        np.cos(phi) * np.cos(delta) * np.sin(omega_s)
    )

# VPD (si falta)
if "vpd" not in df.columns:
    needed = {"temp_max", "temp_min", "hr_media"}
    if not needed.issubset(set(df.columns)):
        raise ValueError(f"Faltan columnas para VPD: {needed - set(df.columns)}")

    es_max = 0.6108 * np.exp((17.27 * df["temp_max"]) / (df["temp_max"] + 237.3))
    es_min = 0.6108 * np.exp((17.27 * df["temp_min"]) / (df["temp_min"] + 237.3))
    es = (es_max + es_min) / 2
    ea = es * (df["hr_media"] / 100.0)
    df["vpd"] = es - ea

# =========================
# 5) TARGET: y = rainy day (0/1)
# =========================
y_raw = df[precip_col]

# Detecta si ya es binaria
vals = pd.Series(y_raw.dropna().unique())
is_binary = set(vals.astype(float).unique()).issubset({0.0, 1.0})

if is_binary:
    y = y_raw.astype(int)
else:
    # Umbral estándar >= 1 mm
    y = (pd.to_numeric(y_raw, errors="coerce") >= threshold_mm).astype(int)

# =========================
# 6) CLEAN & PREP
# =========================
missing_features = [c for c in feature_cols if c not in df.columns]
if missing_features:
    raise ValueError(f"Faltan features en el CSV: {missing_features}")

if group_col not in df.columns:
    raise ValueError(f"Falta la columna de grupos '{group_col}' (para LOSO).")

df_model = df.dropna(subset=feature_cols + [group_col, precip_col]).copy()
X = df_model[feature_cols]
y = y.loc[df_model.index]
groups = df_model[group_col]

# =========================
# 7) LOSO PREDICTIONS
# =========================
logo = LeaveOneGroupOut()

y_true_all = []
p_pred_all = []

for train_idx, test_idx in logo.split(X, y, groups):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    clf = RandomForestClassifier(
        n_estimators=600,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample"
    )
    clf.fit(X_train, y_train)
    p = clf.predict_proba(X_test)[:, 1]

    y_true_all.extend(y_test.tolist())
    p_pred_all.extend(p.tolist())

y_true_all = np.array(y_true_all)
p_pred_all = np.array(p_pred_all)

# =========================
# 8) METRICS
# =========================
auc = roc_auc_score(y_true_all, p_pred_all)
# Brier score (calibración global)
brier = np.mean((p_pred_all - y_true_all) ** 2)

fpr, tpr, _ = roc_curve(y_true_all, p_pred_all)

# Reliability (calibration curve)
prob_true, prob_pred = calibration_curve(
    y_true_all, p_pred_all, n_bins=10, strategy="quantile"
)

# =========================
# 9) PLOT (Q1 clean)
# =========================
plt.rcParams.update({"font.family": "serif", "font.size": 10})

fig = plt.figure(figsize=(7.2, 3.6), dpi=600)

# Panel A: ROC
ax1 = fig.add_subplot(1, 2, 1)
ax1.plot(fpr, tpr, linewidth=1.6)
ax1.plot([0, 1], [0, 1], linestyle="--", linewidth=1.0, color="black")
ax1.set_xlabel("False positive rate")
ax1.set_ylabel("True positive rate")
ax1.set_title("A  ROC (LOSO)", fontsize=10)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

txtA = f"AUC = {auc:.3f}\n" + f"n = {len(y_true_all):,}"
ax1.text(
    0.05, 0.95, txtA, transform=ax1.transAxes,
    verticalalignment="top",
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.75, edgecolor="none"),
    fontsize=9
)

# Panel B: Reliability
ax2 = fig.add_subplot(1, 2, 2)
ax2.plot(prob_pred, prob_true, marker="o", linewidth=1.6)
ax2.plot([0, 1], [0, 1], linestyle="--", linewidth=1.0, color="black")
ax2.set_xlabel("Predicted probability")
ax2.set_ylabel("Observed frequency")
ax2.set_title("B  Reliability", fontsize=10)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

txtB = f"Brier = {brier:.3f}\n" + f"Rainy-day threshold = {threshold_mm:g} mm"
ax2.text(
    0.05, 0.95, txtB, transform=ax2.transAxes,
    verticalalignment="top",
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.75, edgecolor="none"),
    fontsize=9
)

plt.tight_layout()
plt.savefig("Fig5_Rain_LOSO_ROC_Calibration.png", dpi=600, bbox_inches="tight")
plt.savefig("Fig5_Rain_LOSO_ROC_Calibration.pdf", bbox_inches="tight")
plt.show()

print(f"OK ✅ Fig5 generada. AUC={auc:.3f} | Brier={brier:.3f} | n={len(y_true_all):,} | precip_col='{precip_col}'")