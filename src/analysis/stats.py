# src/analysis/stats.py
import numpy as np
import pandas as pd
import streamlit as st

MESES = ["Ene","Feb","Mar","Abr","May","Jun","Jul","Ago","Set","Oct","Nov","Dic"]

@st.cache_data(show_spinner=False)
def clima_mensual(df_est, col):
    return (df_est.dropna(subset=[col])
            .groupby("mes")[col]
            .agg(mediana="median",
                 p10=lambda s: np.nanpercentile(s,10),
                 p90=lambda s: np.nanpercentile(s,90))
            .reindex(range(1,13), fill_value=np.nan)
            .reset_index())

@st.cache_data(show_spinner=False)
def serie_mensual(df_est, anio, col):
    return (df_est[df_est["anio"]==anio]
            .groupby("mes")[col].mean()
            .reindex(range(1,13), fill_value=np.nan)
            .reset_index())

def resumen_mensual(df_mensual, col="valor"):
    out = (df_mensual.groupby("mes")[col]
           .agg(promedio="mean", minimo="min", maximo="max", desvio="std")
           .reset_index())
    out["CV_%"] = (out["desvio"]/out["promedio"]).replace([np.inf,-np.inf], np.nan)*100
    out["mes"] = out["mes"].map(lambda i: MESES[i-1])
    return out.round({"promedio":2,"minimo":2,"maximo":2,"desvio":2,"CV_%":1})

def precip_lluvia_mensual(df_est, year, thresh=0.1):
    sub = df_est[df_est["anio"]==year].copy()
    sub["rainy"] = sub["precip"].fillna(0) > float(thresh)
    return (sub.groupby("mes")
               .agg(pp_mm=("precip","sum"),
                    dias_lluvia=("rainy","sum"))
               .reset_index())

def resumen_mensual(df_mes: pd.DataFrame, col: str) -> pd.DataFrame:
    """
    df_mes: DataFrame con columnas ['mes', col] a nivel mensual (una fila por mes del año seleccionado).
    Calcula promedio, mínimo, máximo, desvío y CV%.
    """
    out = (df_mes.groupby("mes")[col]
           .agg(promedio="mean", minimo="min", maximo="max", desvio="std")
           .reset_index())
    out["CV_%"] = np.where(out["promedio"].abs() > 1e-9,
                           (out["desvio"] / out["promedio"]) * 100,
                           np.nan)
    # Mes como 1..12; si viene 0..11 ajusta aquí según tu pipeline
    return out
