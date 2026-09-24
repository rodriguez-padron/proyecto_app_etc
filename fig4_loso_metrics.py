import pandas as pd
import numpy as np
import os
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt

# 1) Configuración de ruta y carga
FILENAME = r"C:\proyecto_app_etc\data\datos_estaciones.csv"
if not os.path.exists(FILENAME):
    print(f"Error: No se encontró el archivo en: {FILENAME}")
    exit()

df = pd.read_csv(FILENAME, sep=';')

# 2) Feature Engineering [cite: 3-11]
df['fecha'] = pd.to_datetime(df['fecha'])
doy = df['fecha'].dt.dayofyear
df['doy_sin'] = np.sin(2 * np.pi * doy / 365.25)
df['doy_cos'] = np.cos(2 * np.pi * doy / 365.25)

# Cálculo de Ra y VPD para el modelo [cite: 8-9]
phi = np.radians(df['latitud'])
dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
delta = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
omega_s = np.arccos(-np.tan(phi) * np.tan(delta))
df['ra'] = (24 * 60 / np.pi) * 0.0820 * dr * (omega_s * np.sin(phi) * np.sin(delta) +
            np.cos(phi) * np.cos(delta) * np.sin(omega_s))

es_max = 0.6108 * np.exp((17.27 * df['temp_max']) / (df['temp_max'] + 237.3))
es_min = 0.6108 * np.exp((17.27 * df['temp_min']) / (df['temp_min'] + 237.3))
df['vpd'] = ((es_max + es_min) / 2) - (((es_max + es_min) / 2) * (df['hr_media'] / 100))

# 3) Preparación LOSO
features = ["temp_max", "temp_min", "hr_media", "viento", "rad_solar", "vpd", "ra", "doy_sin", "doy_cos", "latitud", "longitud", "altitud"]
y_col, group_col = "etc_penman", "id_estacion"

df = df.dropna(subset=features + [y_col, group_col])
X, y, groups = df[features], df[y_col], df[group_col]

# 4) Validación Cruzada Espacial
logo = LeaveOneGroupOut()
y_true_all, y_pred_all = [], []

for train_idx, test_idx in logo.split(X, y, groups):
    model = RandomForestRegressor(n_estimators=400, random_state=42, n_jobs=-1)
    model.fit(X.iloc[train_idx], y.iloc[train_idx])
    y_true_all.extend(y.iloc[test_idx])
    y_pred_all.extend(model.predict(X.iloc[test_idx]))

# 5) Gráfico Estilo Journal (Ajustes Finales)
plt.rcParams.update({"font.family": "serif", "font.size": 10})
fig, ax = plt.subplots(figsize=(5, 5), dpi=600)

# Ajuste de densidad para n=92k
ax.scatter(y_true_all, y_pred_all, alpha=0.08, s=6, color="#2c3e50", edgecolors='none')

# Ejes Idénticos y Línea 1:1
max_val = max(max(y_true_all), max(y_pred_all))
lims = [0, max_val]
ax.plot(lims, lims, color="black", linestyle="--", linewidth=1, zorder=3)
ax.set_xlim(lims)
ax.set_ylim(lims)

# Etiquetas Académicas
ax.set_xlabel("Observed ET$_{0}$ (mm day$^{-1}$)")
ax.set_ylabel("Predicted ET$_{0}$ (mm day$^{-1}$)")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Métricas [cite: 14]
r2, rmse = r2_score(y_true_all, y_pred_all), np.sqrt(mean_squared_error(y_true_all, y_pred_all))
stats = f"R² = {r2:.3f}\nRMSE = {rmse:.2f} mm day⁻¹\nn = {len(y_true_all):,}"
ax.text(0.05, 0.95, stats, transform=ax.transAxes, fontsize=9, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='none'))

plt.tight_layout()
plt.savefig("Fig4_LOSO_Validation_Final.png", dpi=600, bbox_inches="tight")
plt.savefig("Fig4_LOSO_Validation_Final.pdf", bbox_inches="tight")
plt.show()