# src/views/predict.py
import streamlit as st
import pandas as pd
from src.visualizer import point_forecast, monthly_climatology_point, monthly_series_point
import matplotlib.pyplot as plt
import numpy as np
import folium
from streamlit_folium import st_folium
import io  # Importar la librería io para el CSV


def render(df):
    st.header("🔮 Predicción puntual (demo)")

    st.subheader("📍 Selección rápida de ubicación (clic en el mapa)")

    # Obtener las coordenadas medias del DataFrame para un mapa inicial
    c_lat = float(df["latitud"].mean())
    c_lon = float(df["longitud"].mean())

    # Crear y renderizar un mapa Folium en la pestaña de Predicción
    # El mapa en esta pestaña permite hacer clic para guardar nuevas coordenadas en la sesión
    m = folium.Map(location=[c_lat, c_lon], zoom_start=6, control_scale=True)
    map_state = st_folium(m, height=320, width=None, use_container_width=True, key="predict_map")

    # Si el usuario hace clic en este mapa, se actualizan las coordenadas en la sesión.
    # Estas coordenadas se utilizarán para pre-llenar los number_input de latitud y longitud.
    if map_state and map_state.get("last_clicked"):
        lat_clicked = map_state["last_clicked"]["lat"]
        lon_clicked = map_state["last_clicked"]["lng"]
        st.session_state["predict_lat"] = lat_clicked  # Almacenar en predict_lat
        st.session_state["predict_lon"] = lon_clicked  # Almacenar en predict_lon

    # Obtener los valores por defecto para los campos de latitud y longitud.
    # Prioriza los valores de la sesión (del clic en el mapa), si no existen, usa los valores por defecto.
    default_lat = float(st.session_state.get("predict_lat", -34.0))  # Valor por defecto si no hay clic previo
    default_lon = float(st.session_state.get("predict_lon", -56.0))  # Valor por defecto si no hay clic previo

    col1, col2 = st.columns(2)
    # Campos de entrada para latitud y longitud, pre-llenados con los valores por defecto
    lat = col1.number_input("Latitud", value=default_lat, format="%.6f", key="input_lat")
    lon = col2.number_input("Longitud", value=default_lon, format="%.6f", key="input_lon")

    fecha = st.date_input("Fecha", key="predict_date_input").isoformat()
    metodo = st.selectbox("Método", ["auto", "exact", "nearest", "climatology"], key="predict_method_select")

    if st.button("Predecir día", key="predict_day_button"):
        try:
            out = point_forecast(lat, lon, fecha, method=metodo)

            # --- MEJORA 1: Mini-panel de métricas ---
            c1, c2, c3 = st.columns(3)
            c1.metric("ETc (mm/d)", f"{out['ETc_mm']:.2f}")
            c2.metric("Prob. lluvia", f"{out['Prob_lluvia']:.0%}")
            c3.metric("Fecha usada", out["date_used"])

            with st.expander("JSON completo"):
                st.json(out)
        except Exception as e:
            st.error(str(e))

    with st.expander("📆 Serie diaria del mes (climatología)"):
        colm1, colm2 = st.columns(2)
        y = colm1.number_input("Año", value=int(df["anio"].max()), key="monthly_series_year")
        m = colm2.slider("Mes", 1, 12, 12, key="monthly_series_month")

        # Guardar la serie en la sesión para que el botón de descarga pueda acceder a ella
        if "monthly_series" not in st.session_state:
            st.session_state["monthly_series"] = None

        if st.button("Calcular serie mensual", key="calculate_monthly_series_button"):
            try:
                ser = monthly_series_point(lat, lon, y, m)
                st.session_state["monthly_series"] = ser  # Guardar la serie
                if ser.empty:
                    st.info("Sin datos para ese mes.")
                else:
                    fig, ax1 = plt.subplots(figsize=(12, 4))
                    ax1.plot(ser["fecha"], ser["etc_mm_d"], lw=2, marker="o", label="ETc (mm/d)")
                    ax1.set_ylabel("ETc (mm/d)")
                    ax1.grid(alpha=.2, linestyle="--")
                    ax2 = ax1.twinx()
                    ax2.bar(ser["fecha"], ser["rain_prob"], alpha=.3, label="P(lluvia)")
                    ax2.set_ylabel("Prob. lluvia")
                    ax1.set_title(f"Serie diaria — {y}-{m:02d}")
                    st.pyplot(fig, use_container_width=True)

                    st.caption(f"ETc total mes: {ser['etc_mm_d'].sum():.1f} mm • "
                               f"ETc media: {ser['etc_mm_d'].mean():.2f} mm/d • "
                               f"Días esperados con lluvia: {ser['rain_prob'].sum():.1f}")
            except Exception as e:
                st.error(str(e))

        # --- MEJORA 2: Botón de descarga de CSV ---
        # El botón de descarga solo aparece si la serie mensual ha sido calculada
        if st.session_state["monthly_series"] is not None and not st.session_state["monthly_series"].empty:
            ser_to_download = st.session_state["monthly_series"]
            csv_buffer = io.StringIO()
            ser_to_download.to_csv(csv_buffer, index=False, float_format="%.2f")

            st.download_button(
                "📥 Descargar serie mensual (CSV)",
                data=csv_buffer.getvalue().encode("utf-8"),
                file_name=f"serie_mensual_{lat:.4f}_{lon:.4f}_{y}-{m:02d}.csv",
                mime="text/csv"
            )

    with st.expander("Climatología mensual (resumen en punto)"):
        y2 = st.number_input("Año (resumen)", value=int(df["anio"].max()), key="monthly_clima_year")
        m2 = st.slider("Mes (resumen)", 1, 12, 12, key="monthly_clima_month")
        if st.button("Calcular resumen", key="calculate_clima_summary_button"):
            try:
                out = monthly_climatology_point(lat, lon, y2, m2)
                st.json(out)
            except Exception as e:
                st.error(str(e))