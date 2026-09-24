# src/views/ask.py
# Consultas guiadas (sin NLP): estación, variable, métrica, mes/año
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Para estimación por coordenadas (opcional)
try:
    from src.visualizer import point_forecast, monthly_climatology_point
    _HAS_FORECAST = True
except Exception:
    _HAS_FORECAST = False

MESES = ["Ene","Feb","Mar","Abr","May","Jun","Jul","Ago","Set","Oct","Nov","Dic"]

# Etiquetas amigables -> columnas reales del DataFrame
VAR_META = {
    "ETc (Penman)"     : ("etc_penman", "mm/d"),
    "Evap. Tanque A"   : ("evap_tanque", "mm"),
    "Evap. Piché"      : ("evap_piche", "mm"),
    "Precipitación"    : ("precip", "mm"),
    "Temp. máxima"     : ("temp_max", "°C"),
    "Temp. mínima"     : ("temp_min", "°C"),
    "Temp. media"      : ("temp_med", "°C"),  # si no existe, la calculamos
    "HR media"         : ("hr_media", "%"),
    "Vel. viento"      : ("viento", "km/día"),
    "Radiación solar"  : ("rad_solar", "cal/cm²·día"),
}

METRIC_OPTS = [
    "Máximo", "Mínimo", "Promedio (mensual)", "Suma (mensual)", "Días con lluvia (mensual)",
    "Año más lluvioso", "Mes más lluvioso",
]

def _ensure_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "anio" not in df.columns:
        df["anio"] = df["fecha"].dt.year
    if "mes" not in df.columns:
        df["mes"] = df["fecha"].dt.month
    if "temp_med" not in df.columns and {"temp_max","temp_min"}.issubset(df.columns):
        df["temp_med"] = (df["temp_max"] + df["temp_min"]) / 2.0
    return df

def _bar(df_plot: pd.DataFrame, xcol: str, ycol: str, ylabel: str):
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.bar(df_plot[xcol], df_plot[ycol])
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    st.pyplot(fig, use_container_width=True)

def _calc_days_with_rain(df: pd.DataFrame, month: int | None) -> tuple[str, pd.DataFrame]:
    base = df.copy()
    base["llueve"] = (base["precip"] > 0).astype(int)
    if month:
        sel = base[base["mes"] == month]
        n = int(sel["llueve"].sum())
        msg = f"Días con lluvia (histórico) en **{MESES[month-1]}**: **{n} días**"
        table = pd.DataFrame({"Mes":[MESES[month-1]], "Días con lluvia":[n]})
        return msg, table
    # mensual (todo el histórico)
    g = base.groupby("mes")["llueve"].sum().reindex(range(1,13), fill_value=0)
    out = pd.DataFrame({"Mes": [MESES[i-1] for i in g.index], "Días con lluvia": g.values})
    top_i = int(g.idxmax()); top_v = int(g.max())
    msg = f"Mes más lluvioso (por # de días con lluvia): **{MESES[top_i-1]}** con **{top_v} días**"
    return msg, out

def _calc_monthly(df: pd.DataFrame, col: str, metric: str, month: int | None) -> tuple[str, pd.DataFrame]:
    # Calcula métrica mensual; si se elige un mes, devuelve valor único.
    agg_map = {
        "Máximo": "max",
        "Mínimo": "min",
        "Promedio (mensual)": "mean",
        "Suma (mensual)": "sum",
    }
    how = agg_map[metric]
    if month:
        sel = df[df["mes"] == month][col]
        val = sel.aggregate(how)
        msg = f"{metric.replace('(mensual)','').strip()} en **{MESES[month-1]}**: **{val:.2f}**"
        table = pd.DataFrame({"Mes":[MESES[month-1]], "Valor":[val]})
        return msg, table

    g = df.groupby("mes")[col].aggregate(how).reindex(range(1,13), fill_value=np.nan)
    out = pd.DataFrame({"Mes":[MESES[i-1] for i in g.index], "Valor": g.values})
    # resalta mes top según métrica
    if metric.startswith("Máx"):
        idx = int(np.nanargmax(g.values)); best = "máximo"
    elif metric.startswith("Mín"):
        idx = int(np.nanargmin(g.values)); best = "mínimo"
    else:
        idx = int(np.nanargmax(g.values)); best = "más alto"  # para promedio/suma
    msg = f"Mes con {best} **{metric.replace('(mensual)','').strip()}**: **{out.iloc[idx]['Mes']}** (valor **{out.iloc[idx]['Valor']:.2f}**)"
    return msg, out

def _calc_rainiest_year(df: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    g = df.groupby("anio")["precip"].sum().sort_values(ascending=False)
    msg = f"Año más lluvioso: **{int(g.index[0])}** con **{g.iloc[0]:.1f} mm**"
    out = g.reset_index().rename(columns={"anio":"Año","precip":"Pp (mm)"})
    return msg, out

def _calc_rainiest_month(df: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    g = df.groupby("mes")["precip"].sum().reindex(range(1,13), fill_value=0)
    imax = int(g.idxmax())
    msg = f"Mes con mayor precipitación acumulada: **{MESES[imax-1]}** (**{g.max():.1f} mm**)"
    out = pd.DataFrame({"Mes":[MESES[i-1] for i in g.index], "Pp (mm)": g.values})
    return msg, out

def _run_station_query(df: pd.DataFrame, estacion: str, var_label: str, metric: str,
                       month: int | None, year: int | None):
    df2 = _ensure_derived_columns(df)
    df2 = df2[df2["id_estacion"] == estacion].copy()
    if year:
        df2 = df2[df2["anio"] == year]

    if df2.empty:
        st.warning("No hay datos para ese filtro.")
        return

    # Métricas “especiales”
    if metric == "Días con lluvia (mensual)":
        msg, tab = _calc_days_with_rain(df2, month)
        st.success(msg)
        st.dataframe(tab, use_container_width=True)
        _bar(tab, "Mes", "Días con lluvia", "Días")
        return

    if metric == "Año más lluvioso":
        msg, tab = _calc_rainiest_year(df2)
        st.success(msg)
        st.dataframe(tab, use_container_width=True)
        _bar(tab, "Año", "Pp (mm)", "mm")
        return

    if metric == "Mes más lluvioso":
        msg, tab = _calc_rainiest_month(df2)
        st.success(msg)
        st.dataframe(tab, use_container_width=True)
        _bar(tab, "Mes", "Pp (mm)", "mm")
        return

    # Métricas sobre variable seleccionada
    col, unit = VAR_META[var_label]
    if col not in df2.columns:
        st.error(f"La columna '{col}' no existe en la tabla.")
        return

    msg, tab = _calc_monthly(df2, col, metric, month)
    st.success(msg + f"  ({var_label}, {unit})")
    st.dataframe(tab, use_container_width=True)
    _bar(tab, "Mes", "Valor", unit)

def render(df: pd.DataFrame):
    st.header("🧠 Consultas guiadas")

    st.markdown(
        "Seleccioná **estación**, **variable**, **métrica** y (opcional) **mes/año**. "
        "Debajo tienes atajos de preguntas comunes."
    )

    stations = sorted(df["id_estacion"].unique().tolist())
    years = sorted(df["fecha"].dt.year.unique().tolist())
    years_disp = ["(Todos)"] + [int(y) for y in years]

    tab1, tab2 = st.tabs(["🔎 Por estación", "📍 Por coordenadas (opcional)"])

    # ----------------- Por estación -----------------
    with tab1:
        c1, c2 = st.columns([1,1])
        estacion = c1.selectbox("Estación", stations, index=0)
        var_label = c2.selectbox("Variable", list(VAR_META.keys()), index=0)

        c3, c4, c5 = st.columns([1,1,1])
        metric = c3.selectbox("Métrica", METRIC_OPTS, index=2)
        mes_opt = ["(Todos)"] + MESES
        mes_sel = c4.selectbox("Mes", mes_opt, index=0)
        month = None if mes_sel == "(Todos)" else (mes_opt.index(mes_sel))
        year_sel = c5.selectbox("Año", years_disp, index=0)
        year = None if year_sel == "(Todos)" else int(year_sel)

        run = st.button("Calcular")
        if run:
            _run_station_query(df, estacion, var_label, metric, month, year)

        st.divider()
        st.caption("🧩 Atajos (click para ejecutar directamente):")
        colA, colB, colC = st.columns(3)
        if colA.button("Mes con **máxima** ETc"):
            _run_station_query(df, estacion, "ETc (Penman)", "Máximo", None, None)
        if colB.button("**Año** más lluvioso"):
            _run_station_query(df, estacion, "Precipitación", "Año más lluvioso", None, None)
        if colC.button("**Días con lluvia** (mensual)"):
            _run_station_query(df, estacion, "Precipitación", "Días con lluvia (mensual)", None, None)

        with st.expander("📝 Plantillas de consulta (orientación)"):
            st.markdown(
                "- “Mes con **máxima** {variable} en {estación}”  \n"
                "- “**Días con lluvia** en {estación} en {mes}”  \n"
                "- “**Suma** de **precipitación** en {estación} en {año}”  \n"
                "- “**Promedio** de **ETc** en {estación} en {mes}”"
            )

    # ----------------- Por coordenadas -----------------
    with tab2:
        if not _HAS_FORECAST:
            st.info("Para usar esta pestaña se requiere `point_forecast` / `monthly_climatology_point` en src/visualizer.py")
            return

        st.write("Estimación climatológica por punto (coordenadas).")
        c1, c2, c3 = st.columns([1,1,1])
        lat = c1.number_input("Latitud", value=float(df["latitud"].median()), step=0.01, format="%.4f")
        lon = c2.number_input("Longitud", value=float(df["longitud"].median()), step=0.01, format="%.4f")
        mes_c = c3.selectbox("Mes", MESES, index=0)
        month_c = MESES.index(mes_c) + 1

        if st.button("Estimar (climatología mensual)"):
            try:
                res = monthly_climatology_point(lat, lon, year=int(df["fecha"].dt.year.max()), month=month_c)
                st.success(
                    f"ETc media: **{res.get('etc_mean_mm_d', np.nan):.2f} mm/d** · "
                    f"Prob. lluvia: **{100*res.get('rain_prob_mean', np.nan):.1f}%** · "
                    f"Días lluviosos esperados: **{res.get('exp_rainy_days', np.nan):.1f} d/mes**"
                )
            except Exception as e:
                st.error(f"No se pudo estimar: {e}")

        st.caption("También puedes usar la vista **Mapas** y hacer click en el mapa para copiar lat/lon a Predicción.")
