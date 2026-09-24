import json
from pathlib import Path
import joblib
import numpy as np
import matplotlib.pyplot as plt

# Rutas de archivos
MODELS_DIR = Path("models")
REPORT = MODELS_DIR / "report.json"
MODEL = MODELS_DIR / "modelo_etc.pkl"

out_png = "Fig3_RF_VariableImportance.png"
out_pdf = "Fig3_RF_VariableImportance.pdf"

# 1) Diccionario de limpieza total (Elimina "doy_cos", "dia_sin", etc.)
traduccion_feats = {
    "latitud": "Latitude",
    "longitud": "Longitude",
    "altitud": "Elevation",
    "hr_media": "Relative humidity",
    "viento": "Wind speed",
    "temp_max": "Tmax",
    "temp_min": "Tmin",
    "rad_solar": "Solar radiation",
    "vpd": "VPD",
    "ra": "Ra",
    "dia_sin": "Day-of-year (sin)",
    "dia_cos": "Day-of-year (cos)",
    "doy_sin": "Day-of-year (sin)",
    "doy_cos": "Day-of-year (cos)",
    "daylength": "Daylight hours"
}

# 2) Leer y procesar nombres de variables
rep = json.loads(REPORT.read_text(encoding="utf-8"))
feats_raw = rep.get("ETC_RF", {}).get("features", None)
if not feats_raw:
    raise RuntimeError("No se encontraron variables en el reporte.")

# Aplicar limpieza: si no está en el diccionario, quita el "_" manualmente
feats = [traduccion_feats.get(f.lower(), f.replace("_", " ").capitalize()) for f in feats_raw]

# 3) Cargar modelo y extraer importancia
pipe = joblib.load(MODEL)
rf = pipe.named_steps.get("regressor") or pipe.named_steps.get("model") or pipe

if not hasattr(rf, "feature_importances_"):
    for step in getattr(pipe, "named_steps", {}).values():
        if hasattr(step, "feature_importances_"):
            rf = step
            break

imp = np.array(rf.feature_importances_, dtype=float)

# 4) Ordenar para el gráfico
top_n = min(15, len(feats))
idx = np.argsort(imp)[::-1][:top_n]
top_feats = [feats[i] for i in idx]
top_imp = imp[idx]

# 5) Generar gráfico estilo Journal (Nature/JH)
plt.rcParams.update({"font.family": "serif", "font.size": 9})
fig, ax = plt.subplots(figsize=(4.8, 4.0), dpi=600)

# Barras horizontales en gris grafito profesional
ax.barh(range(top_n)[::-1], top_imp[::-1], color="#34495e", height=0.7)

# Etiquetas y ejes (Sin títulos internos)
ax.set_yticks(range(top_n)[::-1])
ax.set_yticklabels(top_feats[::-1])
ax.set_xlabel("Relative Importance (Gini importance)")

# Limpieza quirúrgica de bordes
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="x", alpha=0.2, linestyle="--")

fig.tight_layout()
fig.savefig(out_png, dpi=600, bbox_inches="tight")
fig.savefig(out_pdf, bbox_inches="tight")

print(f"OK ✅ Gráfico limpio generado sin guiones bajos: {out_png}")