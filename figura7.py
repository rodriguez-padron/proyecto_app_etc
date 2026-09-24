import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# CONFIGURACIÓN (Rutas y Periodo)
# ==========================================
DATA_CSV = r"C:\proyecto_app_etc\data\datos_estaciones.csv"
OUT_PNG = "Fig7_Bucket_Drought_2022_2023.png"
OUT_PDF = "Fig7_Bucket_Drought_2022_2023.pdf"

ESTACION = "INIA Salto Grande"
START = "2022-12-01"
END = "2023-03-01"

# Parámetros FAO-56 (Suelo típico Uruguay)
Zr = 0.60  # Profundidad radicular (m)
p = 0.45  # Fracción de agotamiento
fc = 0.32  # Capacidad de campo (vol)
pwp = 0.15  # Punto de marchitez (vol)
KC = 1.0  # Coeficiente de cultivo
RAIN_EFF = 0.90  # Eficiencia de lluvia

# ==========================================
# CARGA Y PREPARACIÓN DE DATOS
# ==========================================
if not os.path.exists(DATA_CSV):
    raise FileNotFoundError(f"No se encontró: {DATA_CSV}")

df = pd.read_csv(DATA_CSV, sep=";")
df["fecha"] = pd.to_datetime(df["fecha"]).dt.normalize()

# Filtrado y limpieza rigurosa
sub = df[df["id_estacion"] == ESTACION].copy()
sub = sub[(sub["fecha"] >= pd.to_datetime(START)) & (sub["fecha"] <= pd.to_datetime(END))].copy()
sub["etc_penman"] = pd.to_numeric(sub["etc_penman"], errors="coerce")
sub["precip"] = pd.to_numeric(sub["precip"], errors="coerce").fillna(0.0)
sub = sub.dropna(subset=["etc_penman"]).sort_values("fecha").reset_index(drop=True)

# ==========================================
# MOTOR DE CÁLCULO DIRECTO (EVITA EL VALUERROR)
# ==========================================
TAW = 1000 * (fc - pwp) * Zr
RAW = TAW * p
Dr = 0.0  # Agotamiento inicial (suelo a capacidad de campo)

dr_series = []
irr_series = []
etc_series = []
pef_series = []

for i in range(len(sub)):
    etc_daily = sub.loc[i, "etc_penman"] * KC
    pef_daily = sub.loc[i, "precip"] * RAIN_EFF

    # Balance: Dr_i = Dr_{i-1} + ETc - Pef
    Dr = Dr + etc_daily - pef_daily
    Dr = max(0, min(Dr, TAW))  # Límites físicos

    # Gatillo de riego
    irr_applied = 0
    if Dr >= RAW:
        irr_applied = Dr  # Riego para volver a CC
        Dr = 0

    dr_series.append(Dr)
    irr_series.append(irr_applied)
    etc_series.append(etc_daily)
    pef_series.append(pef_daily)

# Sincronización garantizada de longitudes
sub["Dr"] = dr_series
sub["Irr_mm"] = irr_series
sub["ETc_act"] = etc_series
sub["Pef_act"] = pef_series
sub["RAW_line"] = RAW

# ==========================================
# GENERACIÓN DE GRÁFICO (MODO Q1)
# ==========================================
plt.rcParams.update({"font.family": "serif", "font.size": 11})
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, dpi=600)

# PANEL A: Demanda y Triggers
ax1.set_title("A) Atmospheric demand and irrigation events", loc="left", fontweight="bold")
ax1.bar(sub["fecha"], sub["Pef_act"], alpha=0.3, color='#3498db', label="Effective rainfall")
ax1.plot(sub["fecha"], sub["ETc_act"], color='#e74c3c', lw=2.0, label=r"Crop ET ($ET_c$)")

irr_mask = sub["Irr_mm"] > 0
ax1.scatter(sub.loc[irr_mask, "fecha"], [sub["ETc_act"].max()] * irr_mask.sum(),
            marker="v", color='#2ecc71', s=60, label="Irrigation trigger", zorder=5)
ax1.set_ylabel(r"mm day$^{-1}$")
ax1.legend(frameon=False, ncol=3, loc="upper right")

# PANEL B: Dinámica del Suelo
ax2.set_title("B) Soil water dynamics and stress avoidance", loc="left", fontweight="bold")
ax2.plot(sub["fecha"], sub["Dr"], color='black', lw=1.8, label=r"Root-zone depletion ($D_r$)")
ax2.axhline(RAW, color='#e67e22', ls="--", lw=1.5, label="RAW threshold")
ax2.fill_between(sub["fecha"], RAW, sub["Dr"], where=(sub["Dr"] >= RAW), color='#e67e22', alpha=0.1)

ax2.invert_yaxis()  # Estándar FAO: agotamiento aumenta hacia abajo
ax2.set_ylabel("Depletion (mm)")
ax2.set_xlabel("Summer period (Dec 2022 – Feb 2023)")
ax2.legend(frameon=False, loc="lower right")

for ax in [ax1, ax2]:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.2, ls="--")

plt.tight_layout()
plt.savefig(OUT_PNG, bbox_inches="tight")
plt.savefig(OUT_PDF, bbox_inches="tight")
plt.show()

print(f"ÉXITO: Figura 7 guardada como {OUT_PNG}")