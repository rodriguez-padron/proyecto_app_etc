# src/views/explorer.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from src.ui.state import station_year_picker
from src.analysis.stats import clima_mensual, MESES
from src.ui.help_snippets import tip
tip("Usá el selector de estación y año; descargá CSV/PNG al pie de cada gráfico.")


VAR_META = {
    "ETc (Penman)": {"col":"etc_penman","unit":"mm"},
    "Evap. Piché":  {"col":"evap_piche","unit":"mm"},
    "Evap. Tanque A":{"col":"evap_tanque","unit":"mm"},
    "Temp. Máx.":   {"col":"temp_max","unit":"°C"},
    "Temp. Mín.":   {"col":"temp_min","unit":"°C"},
    "HR. Media":    {"col":"hr_media","unit":"%"},
    "Vel. Viento":  {"col":"viento","unit":"km/día"},
    "Rad. Solar":   {"col":"rad_solar","unit":"cal/cm²·día"},
    "Precip. Acum": {"col":"precip","unit":"mm"},
}
GRUPO_EVAP = ["Evap. Piché","Evap. Tanque A","ETc (Penman)"]
GRUPO_TEMP = ["Temp. Máx.","Temp. Mín.","Temp. Media"]  # Temp. Media se calcula

def _smooth(y, kind):
    if kind == "ninguno": return y
    w = 5 if "5" in kind else 3
    return pd.Series(y).rolling(w, center=True, min_periods=1).mean().to_numpy()

def _serie_mensual_agg(df_est, anio, col, agg):
    # agg in {"mean","min","max"}
    out = (df_est[df_est["fecha"].dt.year==anio]
             .groupby(df_est["fecha"].dt.month)[col]
             .agg(agg)
             .reindex(range(1,13), fill_value=np.nan)
             .reset_index())
    out.columns = ["mes", col]
    return out

def render(df):
    st.header("📈 Explorer histórico")

    estacion, anio = station_year_picker(df)
    df_est = df[df["id_estacion"]==estacion].copy()

    # Metadatos
    try:
        ALT = float(df_est["altitud"].dropna().iloc[0])
        LAT = float(df_est["latitud"].dropna().iloc[0])
        LON = float(df_est["longitud"].dropna().iloc[0])
        st.caption(f"**{estacion}** • Altitud: {ALT:.0f} m • Lat/Lon: {LAT:.3f}, {LON:.3f}")
    except Exception:
        st.caption(f"**{estacion}**")

    # Controles
    colA, colB, colC = st.columns([1.2,1,1])
    with colA:
        modo = st.selectbox("Modo", ["Individual","Evaporaciones (3 en 1)","Temperaturas (3 en 1)"])
    with colB:
        suav = st.selectbox("Suavizado", ["ninguno","media(3)","media(5)"])
    with colC:
        agg_lbl = st.selectbox("Agregación mensual", ["Media","Mínimo","Máximo"])
    agg = {"Media":"mean","Mínimo":"min","Máximo":"max"}[agg_lbl]

    # Opciones de climatología/mediana
    show = st.multiselect("Mostrar (climatología histórica)", ["Mediana","Banda P10–P90"],
                          default=["Mediana","Banda P10–P90"]) if modo=="Individual" else []

    # Comparación con otro año
    comparar = st.checkbox("Comparar con otro año")
    anio_ref = None
    if comparar:
        unique_years = sorted(df_est["fecha"].dt.year.unique())
        alt = [a for a in unique_years if a != anio]
        if alt:
            anio_ref = st.selectbox("Año de referencia", alt)

    fig, ax = plt.subplots(figsize=(13,4))
    x = np.arange(1,13)

    def _plot_individual(label):
        meta = VAR_META.get(label, {"col":"temp_med","unit":"°C"})
        col, unit = meta["col"], meta["unit"]

        # Climatología (solo para Individual)
        clim = clima_mensual(df_est.assign(mes=df_est["fecha"].dt.month), col)
        if "Banda P10–P90" in show:
            ax.fill_between(clim["mes"], clim["p10"], clim["p90"], color="#bbd0f7", alpha=0.5, label="p10–p90 (hist.)")
        if "Mediana" in show:
            ax.plot(clim["mes"], clim["mediana"], color="#2f6db3", lw=2, label="Mediana (hist.)")

        # Serie anual agregada
        year_df = _serie_mensual_agg(df_est, anio, col, agg)
        y = _smooth(year_df[col].to_numpy(), suav)
        ax.plot(year_df["mes"], y, color="#d62728", marker="o", lw=2, label=str(anio))

        # Comparación
        if anio_ref:
            yref_df = _serie_mensual_agg(df_est, anio_ref, col, agg)
            yref = _smooth(yref_df[col].to_numpy(), suav)
            ax.plot(yref_df["mes"], yref, color="#999999", marker="o", lw=2, label=str(anio_ref))

        ax.set_ylabel(unit)

    def _plot_multi(labels):
        units = []
        for i, lab in enumerate(labels):
            if lab == "Temp. Media":
                if "temp_med" not in df_est.columns:
                    df_est["temp_med"] = (df_est["temp_max"] + df_est["temp_min"]) / 2.0
                col, unit = "temp_med", "°C"
            else:
                meta = VAR_META.get(lab);
                if not meta:
                    continue
                col, unit = meta["col"], meta["unit"]

            units.append(unit)
            ydf = _serie_mensual_agg(df_est, anio, col, agg)
            y = _smooth(ydf[col].to_numpy(), suav)
            ax.plot(ydf["mes"], y, lw=2, marker="o", label=lab)

        ax.set_ylabel(units[0] if len(set(units))==1 else "")

    if modo == "Evaporaciones (3 en 1)":
        _plot_multi(GRUPO_EVAP)
    elif modo == "Temperaturas (3 en 1)":
        _plot_multi(GRUPO_TEMP)
    else:
        var = st.selectbox("Variable", list(VAR_META.keys()) + ["Temp. Media"])
        _plot_individual(var)

    ax.set_xlim(1,12); ax.set_xticks(x); ax.set_xticklabels(MESES)
    ax.grid(alpha=.2, linestyle="--"); ax.legend(loc="upper left")
    ax.set_title(f"{estacion} • {anio} • {agg_lbl}")
    st.pyplot(fig, use_container_width=True)

    # Descarga ligera (solo serie del año visible)
    with st.expander("📥 Descargas"):
        if modo == "Individual":
            meta = VAR_META.get(var, {"col":"temp_med"})
            col = meta["col"]
            out = _serie_mensual_agg(df_est, anio, col, agg)
            st.download_button(
                "Serie mensual visible",
                out.to_csv(index=False).encode("utf-8"),
                file_name=f"serie_{estacion}_{col}_{anio}_{agg}.csv",
                mime="text/csv",
            )
