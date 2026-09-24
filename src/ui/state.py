#src/ui/state.py
import streamlit as st
import pandas as pd

def ensure_global_state(df: pd.DataFrame):
    """Inicializa variables de estado compartidas."""
    if "df" not in st.session_state:
        st.session_state.df = df
    if "station" not in st.session_state:
        st.session_state.station = df["id_estacion"].iloc[0]
    if "year" not in st.session_state:
        st.session_state.year = int(df["fecha"].dt.year.iloc[0])

def station_year_picker(df: pd.DataFrame):
    est = st.sidebar.selectbox("Estación", sorted(df["id_estacion"].unique()), key="station")
    years = sorted(df.loc[df["id_estacion"] == est, "fecha"].dt.year.unique())
    anio  = st.sidebar.selectbox("Año", years, key="year")
    return est, anio
# The function's signature must be changed to accept a DataFrame.