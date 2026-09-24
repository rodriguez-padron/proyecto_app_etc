# src/views/help.py
import streamlit as st
import pandas as pd

def _resumen_dataset(df: pd.DataFrame) -> str:
    try:
        fmin = df["fecha"].min().date()
        fmax = df["fecha"].max().date()
    except Exception:
        fmin = df["fecha"].min()
        fmax = df["fecha"].max()
    n_sta = df["id_estacion"].nunique()
    n_rows = len(df)
    return f"**{n_sta} estaciones** · **{n_rows:,} registros** · período **{fmin} → {fmax}**"

FRIENDLY = {
    "etc_penman":"ETc (Penman) [mm/d]",
    "evap_piche":"Evap. Piché [mm]",
    "evap_tanque":"Evap. Tanque A [mm]",
    "precip":"Precipitación [mm]",
    "temp_max":"Temp. Máxima [°C]",
    "temp_min":"Temp. Mínima [°C]",
    "temp_med":"Temp. Media [°C]",
    "hr_media":"Humedad Relativa [%]",
    "viento":"Viento [km/día o m/s tipificado]",
    "rad_solar":"Radiación Solar [MJ/m²·d normalizada]",
    "lluvia_bin":"Día con lluvia (0/1)",
    "dias_sin_lluvia":"Días sin lluvia",
}

def render(df: pd.DataFrame):
    st.title("ℹ️ Ayuda / Descripción de la app")
    st.caption("Guía rápida de módulos, entradas y salidas. Pensada para hidroinformática y gestión de riego.")
    st.success(_resumen_dataset(df))

    st.markdown("### Navegación y módulos")
    with st.expander("👀 Explorer — inspección rápida de datos"):
        st.markdown("""
- **Qué hace:** Visualiza series temporales y climatología básica por estación/año/variable.
- **Para qué sirve:** Detectar outliers, huecos y validar rangos antes de modelar.
- **Salidas:** Gráfico interactivo y tablas con agregaciones mensuales; descarga CSV/PNG.
        """)

    with st.expander("📊 Estadísticos — correlaciones y resumen"):
        st.markdown("""
- **Qué hace:** Matriz de correlación (Pearson/Spearman), tabla `r` + *p-value*, dispersión con $R^2$,
  y **Desvío/CV** (anual sobre promedios mensuales; opcional intrames).
- **Tips:** Incluye **Días con lluvia** y **Días sin lluvia**; filtra columnas sin varianza para evitar NaN.
- **Útil para:** Selección de variables e hipótesis (¿qué explica mejor ETc/precip?).
        """)

    with st.expander("🗺️ Mapas — diario, histórico y proyección climatológica"):
        st.markdown("""
- **Diario:** Interpola meteo (IDW) y pinta **ETc** y **P(lluvia)** del día (o cercano).
- **Histórico:** Mapas anuales o por mes de **ETc media**, **Prob. de lluvia** y **Precip. media**.
- **Proyección:** Promedia un **horizonte** (p.ej. 7 días) según climatología DOY + modelos.
- **Interacción:** Capa de estaciones con **tooltip** (nombre, lat/lon, alt). Si tenés `streamlit-folium`, el **click copia** lat/lon a Predicción.
        """)

    with st.expander("🤖 Predicción — punto y serie mensual"):
        st.markdown("""
- **Punto (lat/lon + fecha):** devuelve **ETc (mm/d)** y **P(lluvia)**. Modo *auto*: si hay datos del día usa diario; si no, usa **climatología**.
- **Serie mensual:** genera la serie diaria **climatológica** para un mes dado en un punto.
- **Modelo:** Random Forest (ETc regresión, lluvia clasificación). Depende del último entrenamiento.
        """)

    with st.expander("🌊 Balance hídrico — ETc vs precip"):
        st.markdown("""
- **Qué hace:** Compara **ETc** (referencia o de cultivo) con **Precip** mensual; calcula **déficit/excedente**.
- **Agregación:** `mean/sum/min/max` para explorar extremos (invierno: mínimos < 0 °C en temperatura, etc.).
- **Uso:** Diagnóstico de sequía/recarga y soporte para programación de riego.
        """)

    with st.expander("🚿 Riego (Kc + Bucket) — recomendación simple"):
        st.markdown("""
- **Kc:** Curvas FAO-56 por cultivo y fecha de siembra → **ETc de cultivo = ETo × Kc**.
- **Bucket diario:** Entrada (Pp) – Salida (ETc) con capacidad de almacenamiento del suelo → **recomendación de riego** (cuándo y cuánto).
- **Salida:** Serie de humedad del suelo y eventos sugeridos de riego.
        """)

    with st.expander("💬 Asistente — preguntas en lenguaje natural"):
        st.markdown("""
- **Qué hace:** Responde consultas como “mes de **máxima** ETc en *Las Brujas*” o “**días con lluvia** en 2021”.
- **Flujo:** Elegís estación ➜ usás **preguntas sugeridas** o escribís la tuya ➜ devuelve valor + gráfico mensual.
- **Ejemplos:**
  - “Mes con **máxima** **ETc** en {estación}”
  - “**Días con lluvia** en {estación} en **{año}**”
  - “**Suma** de **precipitación** en {estación} en **{mes}**”
  - “**Promedio** de **ETc** en {estación} en **{mes}**”
        """)

    with st.expander("🧠 Entrenamiento — modelos y reporte"):
        st.markdown("""
- **Qué hace:** Entrena RF para **ETc** y **P(lluvia)**; opcionalmente **Evap. Tanque A ~ Piché + meteo**.
- **Reporte:** Guarda métricas de CV (RMSE/MAE/R², AUC/PR-AUC/Brier), *features* usadas y timestamp en `models/report.json`.
- **Cuándo re-entrenar:** al actualizar datos, cambiar features o si las métricas caen.
        """)

    st.markdown("### Glosario / etiquetas amigables")
    st.dataframe(
        pd.DataFrame(
            [{"Columna": k, "Etiqueta": v} for k, v in FRIENDLY.items()]
        ),
        use_container_width=True
    )

    st.markdown("### Notas de calidad y buenas prácticas")
    st.info(
        "• Revisá unidades y normalizaciones (viento, radiación) en la carga de datos.\n"
        "• Los mapas interpolan con IDW; zonas lejos de estaciones tienen más incertidumbre.\n"
        "• La probabilidad de lluvia se calibra y puede suavizarse con climatología estacional.\n"
        "• Si faltan modelos, el módulo de mapas mostrará solo estaciones y base cartográfica."
    )

    with st.sidebar.expander("ℹ️ Ayuda rápida", expanded=False):
        st.markdown(
            "- ¿El mapa se ve vacío? Generá el mapa desde el botón **‘Generar mapa’** o limpiá el cache con **‘🧹 Limpiar’**.\n"
            "- ¿No aparecen estaciones? Verificá que `latitud/longitud` no sean NaN.\n"
            "- ¿Predicción vacía? Entrená modelos en **Entrenamiento**."
        )
