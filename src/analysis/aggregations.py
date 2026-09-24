# src/analysis/aggregations.py
from __future__ import annotations
import streamlit as st
import numpy as np
import pandas as pd
from src.ui.labels import MESES

MESES = ["Ene","Feb","Mar","Abr","May","Jun","Jul","Ago","Set","Oct","Nov","Dic"]

def ensure_time_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Asegura que las columnas 'anio' y 'mes' estén presentes."""
    d = df.copy()
    if 'fecha' in d.columns:
        if pd.api.types.is_datetime64_any_dtype(d['fecha']):
            d['anio'] = d['fecha'].dt.year
            d['mes'] = d['fecha'].dt.month
        else:
            try:
                d['fecha'] = pd.to_datetime(d['fecha'])
                d['anio'] = d['fecha'].dt.year
                d['mes'] = d['fecha'].dt.month
            except Exception:
                st.error("La columna 'fecha' no pudo convertirse a formato de fecha y hora.")
                d['anio'] = np.nan
                d['mes'] = np.nan
    else:
        st.warning("La columna 'fecha' no se encontró en el DataFrame.")
        d['anio'] = np.nan
        d['mes'] = np.nan
    return d.dropna(subset=['anio', 'mes']) # Eliminar filas con anio/mes nulos

def monthly_sum(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Calcula la suma mensual de una columna."""
    return df.groupby("mes")[col].sum().reset_index()

def monthly_mean(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Calcula el promedio mensual de una columna."""
    return df.groupby("mes")[col].mean().reset_index()

def monthly_rain_days(df: pd.DataFrame, precip_col: str, threshold: float = 0.1) -> pd.DataFrame:
    """Calcula el número de días con lluvia al mes."""
    d = df.copy()
    d['llueve'] = (d[precip_col] > threshold).astype(int)
    return d.groupby("mes")['llueve'].sum().reset_index()

def add_month_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Añade etiquetas de meses (Ene, Feb, etc.) al DataFrame."""
    df['mes_lbl'] = df['mes'].map(lambda i: MESES[i-1])
    return df

@st.cache_data(show_spinner=False, ttl=600)
def _historical_avg_mensual(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Calcula el promedio mensual histórico para una variable."""
    # Asegurarse de que 'mes' esté en el df y que la columna 'col' exista
    if 'mes' not in df.columns or col not in df.columns:
        # Devolver meses numéricos, la UI se encargará de las etiquetas
        return pd.DataFrame({'mes': np.arange(1, 13), 'promedio_historico': np.nan})

    out = df.groupby("mes")[col].agg(promedio_historico="mean").reset_index()
    # stats.py se encarga de mapear 'mes' a etiquetas o utilizarlo numéricamente para el gráfico.
    return out