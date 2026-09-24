# src/qa/indexer.py
import pandas as pd
import numpy as np
import streamlit as st

@st.cache_data(ttl=3600, show_spinner=False)
def build_cubes(df: pd.DataFrame):
    """
    Devuelve:
      - meta: info de estación (lat, lon, alt)
      - monthly: agregados por estación/mes
      - yearly: agregados por estación/año
    """
    d = df.copy()
    d["anio"] = d["fecha"].dt.year
    d["mes"]  = d["fecha"].dt.month
    d["rain_day"] = (d["precip"] > 0).astype(int)

    # metadatos por estación
    meta = (d.groupby("id_estacion")
              .agg(latitud=("latitud","first"),
                   longitud=("longitud","first"),
                   altitud=("altitud","first"))
              .reset_index())

    # agregados mensuales
    def agg_map(var):
        return {
            f"{var}_mean": (var, "mean"),
            f"{var}_min":  (var, "min"),
            f"{var}_max":  (var, "max"),
        }

    vars_mean_min_max = ["etc_penman","evap_piche","evap_tanque",
                         "temp_min","temp_med","temp_max","hr_media",
                         "viento","rad_solar"]

    agg_pairs = []
    for v in vars_mean_min_max:
        agg_pairs.extend(list(agg_map(v).items()))
    agg_dict = {k:v for k,v in agg_pairs}
    # precip: suma y también min/max/mean por si se pide
    agg_dict.update({
        "precip_sum": ("precip","sum"),
        "precip_mean":("precip","mean"),
        "precip_min": ("precip","min"),
        "precip_max": ("precip","max"),
        "rain_days":  ("rain_day","sum")
    })

    monthly = (d.groupby(["id_estacion","anio","mes"])
                 .agg(**agg_dict)
                 .reset_index())

    # agregados anuales (útil si preguntan por año)
    yearly = (d.groupby(["id_estacion","anio"])
                .agg(**{
                    "etc_penman_mean": ("etc_penman","mean"),
                    "etc_penman_max":  ("etc_penman","max"),
                    "etc_penman_min":  ("etc_penman","min"),
                    "precip_sum":      ("precip","sum"),
                    "rain_days":       ("rain_day","sum")
                })
                .reset_index())

    return meta, monthly, yearly
