# src/views/water_balance.py
from __future__ import annotations
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from src.models.etp_thornthwaite import thornthwaite_from_df
from src.analysis.aggregations import (
    ensure_time_cols, monthly_sum, monthly_mean, monthly_rain_days, add_month_labels
)


# Nueva función auxiliar para aplicar Thornthwaite y cachear el resultado
@st.cache_data(ttl=3600, show_spinner=False)
def _apply_thornthwaite(df_station: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula la ETP de Thornthwaite para el DataFrame de una estación
    y la fusiona de nuevo, cacheando el resultado.
    """
    df_temp = df_station.copy()  # Hacer una copia para trabajar

    # Asegurarse de que las columnas necesarias para Thornthwaite estén presentes
    required_cols_thorn = ['fecha', 'temp_max', 'temp_min', 'latitud']
    if not all(col in df_temp.columns for col in required_cols_thorn):
        st.warning(
            f"Faltan columnas requeridas para Thornthwaite en la estación: {', '.join(required_cols_thorn)}. No se puede calcular ETP.")
        return df_station.assign(ETP_mm_d=np.nan)

    # Asegurarse de que 'anio' y 'mes' estén presentes en df_temp para la fusión
    # La función `ensure_time_cols` en `render` ya debería haber añadido 'anio' y 'mes'
    # pero lo verificamos de nuevo aquí para robustez.
    if 'fecha' in df_temp.columns and 'anio' not in df_temp.columns:
        df_temp['anio'] = df_temp['fecha'].dt.year
    if 'fecha' in df_temp.columns and 'mes' not in df_temp.columns:
        df_temp['mes'] = df_temp['fecha'].dt.month

    # Si aún faltan 'anio' o 'mes', algo va mal con el preprocesamiento
    if 'anio' not in df_temp.columns or 'mes' not in df_temp.columns:
        st.error(
            "Error interno: `df_station` no tiene las columnas 'anio' o 'mes' después de preprocesamiento para la fusión de Thornthwaite.")
        return df_station.assign(ETP_mm_d=np.nan)

    # Calcula ETP_Thornthwaite. Ahora devolverá un DataFrame con 'anio', 'mes', 'ETP_mm_d'.
    etp_thorn = thornthwaite_from_df(
        df_temp)  # Pasa df_temp, que tiene las columnas requeridas por thornthwaite_from_df

    # Fusionar ETP_mm_d de nuevo al DataFrame original de la estación, usando 'anio' y 'mes'
    df_station_with_etp = df_temp.merge(  # Fusionar en df_temp
        etp_thorn[['anio', 'mes', 'ETP_mm_d']],  # <--- CORRECCIÓN: Seleccionar 'anio' y 'mes'
        on=['anio', 'mes'],  # <--- CORRECCIÓN: Fusionar por 'anio' y 'mes'
        how='left'
    )
    return df_station_with_etp


@st.cache_data(ttl=3600, show_spinner=False)
def _monthly_cached(df_est: pd.DataFrame, anio: int, agg: str, etc_col: str, precip_col: str):
    """
    Calcula y cachea las estadísticas mensuales para el balance hídrico.
    """
    dfy = df_est[df_est["anio"] == anio]

    out = pd.DataFrame({'mes': np.arange(1, 13)})

    if agg == "Suma (mensual)":
        m_etc = monthly_sum(dfy, etc_col).rename(columns={etc_col: "ETc"}) if etc_col in dfy.columns else pd.DataFrame(
            {'mes': np.arange(1, 13), 'ETc': np.nan})
        m_pp = monthly_sum(dfy, precip_col).rename(columns={precip_col: "Pp"})
    else:  # Promedio mensual
        m_etc = monthly_mean(dfy, etc_col).rename(columns={etc_col: "ETc"}) if etc_col in dfy.columns else pd.DataFrame(
            {'mes': np.arange(1, 13), 'ETc': np.nan})
        m_pp = monthly_mean(dfy, precip_col).rename(columns={precip_col: "Pp"})

    m_rd = monthly_rain_days(dfy, precip_col).rename(columns={"llueve": "dias_lluvia"})

    out = out.merge(m_etc, on='mes', how='left')
    out = out.merge(m_pp, on='mes', how='left')
    out = out.merge(m_rd, on='mes', how='left')

    out = out.fillna(0)
    out["balance"] = out["Pp"] - out["ETc"]
    return add_month_labels(out)


def render(df: pd.DataFrame):
    st.title("💧 Balance hídrico (ET₀ vs Precip)")
    if df is None or df.empty:
        st.warning("No hay datos.")
        return

    df = ensure_time_cols(df)  # Asegura que 'anio' y 'mes' están en df

    c1, c2, c3, c4 = st.columns([1, 1, 1, 1])
    estacion = c1.selectbox("Estación", sorted(df["id_estacion"].unique()), key="wb_station")

    df_est = df[df["id_estacion"] == estacion]

    anio = c2.selectbox("Año", sorted(df_est["anio"].unique()), key="wb_year")
    agg = c3.selectbox("Agregación", ["Suma (mensual)", "Promedio (mensual)"], key="wb_agg")

    eto_source = c4.selectbox(
        "Fuente de ET₀",
        ["RF-Penman (modelo)", "Thornthwaite", "Climatología"],
        key="eto_source_select"
    )

    precip_col = "precip"
    etc_col = "etc_penman"

    processed_df_est = df_est.copy()

    if eto_source == "Thornthwaite":
        processed_df_est = _apply_thornthwaite(df_est)  # Pasa df_est, que ya tiene 'anio' y 'mes'
        etc_col = "ETP_mm_d"

        if etc_col not in processed_df_est.columns or processed_df_est[etc_col].isnull().all():
            st.warning(
                "No se pudo calcular ET₀ con Thornthwaite para esta estación. Verifique los datos (temperatura, latitud).")
            etc_col = "etc_penman"
            st.info("Usando 'RF-Penman (modelo)' como fuente de ET₀ por defecto.")
    elif eto_source == "Climatología":
        st.info("La fuente 'Climatología' utiliza actualmente 'RF-Penman (modelo)' como ET₀.")
        etc_col = "etc_penman"

    dat = _monthly_cached(processed_df_est, int(anio), agg, etc_col, precip_col)

    fig, ax = plt.subplots(figsize=(12, 4))
    idx = np.arange(1, 13)
    width = 0.42

    ax.bar(idx - width / 2, dat["ETc"], width=width, label=f"ET₀ ({eto_source.split(' ')[0]})", alpha=0.8)
    ax.bar(idx + width / 2, dat["Pp"], width=width, label="Precip", alpha=0.8)

    ax2 = ax.twinx()
    ax2.plot(idx, dat["balance"], color="#d62728", lw=2, marker="o", label="Balance (Pp - ET₀)")

    ax.set_xticks(idx)
    ax.set_xticklabels(dat["mes_lbl"])
    ax.grid(axis="y", alpha=0.2, linestyle="--")
    ax.set_ylabel("mm/mes" if "Suma" in agg else "mm/d (promedio)")
    ax2.set_ylabel("Balance (mm)")

    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, loc="upper left")
    st.pyplot(fig, use_container_width=True)

    st.subheader("Resumen mensual y anual")
    tabla = dat[["mes_lbl", "ETc", "Pp", "dias_lluvia", "balance"]].copy()
    tabla.columns = ["Mes", "ET₀", "Pp", "Días con lluvia", "Balance"]
    st.dataframe(tabla, use_container_width=True)

    tot = pd.DataFrame([{
        "Año": int(anio),
        "ET₀_total_mm": float(dat["ETc"].sum()),
        "Pp_total_mm": float(dat["Pp"].sum()),
        "Balance_mm": float(dat["balance"].sum()),
        "Días_lluvia": int(dat["dias_lluvia"].sum())
    }])
    st.caption("Totales del año")
    st.dataframe(tot, use_container_width=True)