#app.py
import os, sys
import streamlit as st
import pandas as pd
from pathlib import Path
from PIL import Image
import json

# Configura la ruta raíz del proyecto para importaciones
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

# Define las rutas a tus archivos de logo y favicon
LOGO = ROOT / "assets" / "logo.png"
FAV = ROOT / "assets" / "favicon.png"

# --- Configuración de la Página de Streamlit ---
page_icon = "🌦️"
if FAV.exists():
    page_icon = Image.open(FAV)
elif LOGO.exists():
    page_icon = Image.open(LOGO)

st.set_page_config(page_title="Agroclima", page_icon=page_icon, layout="wide")

# Importa las funciones y módulos necesarios
# AHORA INCLUIMOS 'bucket'
from src.data_processor import load_and_clean
from src.ui.state import ensure_global_state
from src.views import explorer, stats, predict, maps, train, water_balance, bucket # <-- AGREGADO 'bucket'
from src.views import irrigation
from src.views import ask
from src.views import help as help_view


# --- Carga y Preprocesamiento de Datos (Cacheado) ---
@st.cache_data(show_spinner=False)
def get_processed_dataframe():
    df = load_and_clean()
    if df is None or df.empty:
        st.error(
            "No hay datos procesados. Por favor, asegúrate de que 'data/datos_estaciones.csv' existe y tiene contenido válido.")
        st.stop()
    df["anio"] = df["fecha"].dt.year
    df["mes"] = df["fecha"].dt.month
    return df


df = get_processed_dataframe()
ensure_global_state(df)

# --- Navegación en la Barra Lateral ---
with st.sidebar:
    if LOGO.exists():
        st.image(str(LOGO), use_column_width=True)

    st.title("🌦️ Agroclima")

    st.caption("Hidroinformática para gestión de riego")
    rep_path = ROOT / "models" / "report.json"
    if rep_path.exists():
        try:
            info = json.loads(rep_path.read_text(encoding="utf-8"))
            st.caption(f"Último entrenamiento: **{info.get('trained_at', '—')}**")
        except Exception:
            pass

    if not df.empty:
        st.caption(f"Estaciones: {df['id_estacion'].nunique()} • Registros: {len(df):,}")
    st.divider()

    # AGREGAMOS "Bucket (ejemplo)" A LAS OPCIONES DEL RADIO BUTTON
    section = st.radio("Sección",
                       ["Explorer", "Estadísticos", "Mapas", "Predicción", "Balance hídrico", "Riego (Kc+Bucket)",
                        "Bucket (ejemplo)", # <-- AGREGADO
                        "Asistente", "Entrenamiento", "Ayuda"], index=0)

# --- Renderiza la Sección Seleccionada ---
if section == "Explorer":
    explorer.render(df)
elif section == "Estadísticos":
    stats.render(df)
elif section == "Mapas":
    maps.render(df)
elif section == "Balance hídrico":
    from src.analysis.aggregations import ensure_time_cols
    df = ensure_time_cols(df)
    water_balance.render(df)
elif section == "Riego (Kc+Bucket)":
    irrigation.render(df)
elif section == "Bucket (ejemplo)": # <-- NUEVA CONDICIÓN PARA RENDERIZAR BUCKET
    bucket.render(df)
elif section == "Asistente":
    ask.render(df)
elif section == "Entrenamiento":
    train.render(df)
elif section == "Ayuda":
    help_view.render(df)
else: # Por defecto, si no se encuentra ninguna sección, va a Predicción
    predict.render(df)