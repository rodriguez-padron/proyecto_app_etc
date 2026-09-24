# src/qa/engine.py
import pandas as pd
import numpy as np
from typing import Optional, Tuple
from src.qa.patterns import parse_query, MESES
from src.qa.indexer import build_cubes

# Unidades por variable base
UNITS = {
    "etc_penman":"mm/d",
    "evap_piche":"mm",
    "evap_tanque":"mm",
    "precip":"mm",
    "temp_max":"°C","temp_min":"°C","temp_med":"°C",
    "hr_media":"%","viento":"km/día","rad_solar":"cal/cm²·día",
    "rain_days":"días"
}

def _pretty_month(m: int) -> str:
    inv = {v:k for k,v in MESES.items()}
    # Capitalizar primera letra
    return inv.get(m,"").capitalize()

def answer(query: str, df: pd.DataFrame) -> dict:
    """Devuelve un dict con: ok(bool), message(str), value, unit, context(dict), chart_df(pd.DataFrame|None)"""
    station_names = sorted(df["id_estacion"].unique().tolist())
    tokens = parse_query(query, station_names)

    meta, monthly, yearly = build_cubes(df)

    st_name = tokens["station"]
    if not st_name:
        return {"ok": False, "message":"No encontré la estación en la pregunta. Especificá el nombre.", "value": None, "unit": None, "context": {}, "chart_df": None}

    var = tokens["variable"]
    metric = tokens["metric"]
    month = tokens["month"]
    year = tokens["year"]
    clim = tokens["climatologia"]

    if (var is None) and (metric == "count_rain_days"):
        # si pidieron "días con lluvia" sin decir precip, ya está cubierto
        var = "precip"

    if var is None:
        return {"ok": False, "message":"No pude identificar la variable (ETc, precipitación, temperatura...).", "value": None, "unit": None, "context": {}, "chart_df": None}

    # Selección de df base
    dfm = monthly[monthly["id_estacion"] == st_name]
    if dfm.empty:
        return {"ok": False, "message": f"No hay datos para la estación «{st_name}».", "value": None, "unit": None, "context": {}, "chart_df": None}

    # Si pide CLIMATOLOGÍA (promedio mensual histórico)
    if clim and (month is None) and (year is None):
        # promedio mensual de la métrica solicitada
        if metric == "count_rain_days":
            base_col = "rain_days"
            df_mm = (dfm.groupby("mes")[base_col].mean().reset_index())
            mes_top = int(df_mm.sort_values(base_col, ascending=False).iloc[0]["mes"])
            val = float(df_mm[df_mm["mes"]==mes_top][base_col].iloc[0])
            msg = f"En la climatología de «{st_name}», el mes con **más días con lluvia** es **{_pretty_month(mes_top)}** con **{val:.1f} días** promedio."
            return {"ok": True, "message": msg, "value": val, "unit": "días", "context":{"station":st_name,"scope":"climatología","month":mes_top}, "chart_df": df_mm.rename(columns={"mes":"Mes", base_col:"Valor"})}

        # Métrica genérica para variable (mean/min/max/sum)
        if metric in ("max","min","mean"):
            col = f"{var}_{metric}"
            if col not in dfm.columns:
                return {"ok": False, "message": f"No puedo calcular {metric} de {var} en climatología.", "value": None, "unit": None, "context": {}, "chart_df": None}
            df_mm = (dfm.groupby("mes")[col].mean().reset_index())
            asc = (metric=="min")
            row = df_mm.sort_values(col, ascending=asc).iloc[0]
            mes_top = int(row["mes"]); val = float(row[col])
            unit = UNITS.get(var, tokens["unit"])
            msg = f"En la climatología de «{st_name}», el mes con **{metric}** de **{var}** es **{_pretty_month(mes_top)}** con **{val:.2f} {unit}**."
            return {"ok": True, "message": msg, "value": val, "unit": unit, "context":{"station":st_name,"scope":"climatología","month":mes_top}, "chart_df": df_mm.rename(columns={"mes":"Mes", col:"Valor"})}

        if metric == "sum":
            if var != "precip":
                return {"ok": False, "message":"La suma climatológica aplica típicamente a precipitación.", "value": None, "unit": None, "context": {}, "chart_df": None}
            df_mm = (dfm.groupby("mes")["precip_sum"].mean().reset_index())
            row = df_mm.sort_values("precip_sum", ascending=False).iloc[0]
            mes_top = int(row["mes"]); val = float(row["precip_sum"])
            msg = f"En la climatología de «{st_name}», el mes más lluvioso (suma) es **{_pretty_month(mes_top)}** con **{val:.1f} mm**."
            return {"ok": True, "message": msg, "value": val, "unit":"mm", "context":{"station":st_name,"scope":"climatología","month":mes_top}, "chart_df": df_mm.rename(columns={"mes":"Mes", "precip_sum":"Valor"})}

    # Si especifican AÑO (y opcionalmente MES)
    if year is not None:
        dfy = dfm[dfm["anio"] == year]
        if dfy.empty:
            return {"ok": False, "message": f"No hay datos para {st_name} en {year}.", "value": None, "unit": None, "context": {}, "chart_df": None}

        if metric == "count_rain_days":
            base_col = "rain_days"
            if month is not None:
                val = float(dfy[dfy["mes"]==month][base_col].sum())
                msg = f"En {year}, **{st_name}** tuvo **{val:.0f} días con lluvia** en **{_pretty_month(month)}**."
                df_plot = dfy.groupby("mes")[base_col].sum().reset_index().rename(columns={"mes":"Mes", base_col:"Valor"})
                return {"ok": True, "message": msg, "value": val, "unit":"días", "context":{"station":st_name,"year":year,"month":month}, "chart_df": df_plot}
            else:
                val = float(dfy[base_col].sum())
                msg = f"En {year}, **{st_name}** tuvo **{val:.0f} días con lluvia**."
                df_plot = dfy.groupby("mes")[base_col].sum().reset_index().rename(columns={"mes":"Mes", base_col:"Valor"})
                return {"ok": True, "message": msg, "value": val, "unit":"días", "context":{"station":st_name,"year":year}, "chart_df": df_plot}

        # otras métricas/variables
        if month is not None:
            # mensual del año
            if metric == "sum" and var == "precip":
                val = float(dfy[dfy["mes"]==month]["precip_sum"].sum())
                msg = f"En {year}-{_pretty_month(month)}, **{st_name}** tuvo **{val:.1f} mm** de precipitación acumulada."
                df_plot = dfy.groupby("mes")["precip_sum"].sum().reset_index().rename(columns={"mes":"Mes","precip_sum":"Valor"})
                return {"ok": True, "message": msg, "value": val, "unit":"mm", "context":{"station":st_name,"year":year,"month":month}, "chart_df": df_plot}
            col = f"{var}_{metric}" if metric in ("mean","min","max") else None
            if col and col in dfy.columns:
                val = float(dfy[dfy["mes"]==month][col].mean())
                unit = UNITS.get(var, "")
                msg = f"En {year}-{_pretty_month(month)}, **{st_name}** tuvo **{metric}** de **{var}** = **{val:.2f} {unit}**."
                df_plot = dfy.groupby("mes")[col].mean().reset_index().rename(columns={"mes":"Mes",col:"Valor"})
                return {"ok": True, "message": msg, "value": val, "unit": unit, "context":{"station":st_name,"year":year,"month":month}, "chart_df": df_plot}
        else:
            # anual
            if metric == "sum" and var == "precip":
                val = float(dfy["precip_sum"].sum())
                msg = f"En {year}, **{st_name}** acumuló **{val:.1f} mm** de precipitación."
                df_plot = dfy.groupby("mes")["precip_sum"].sum().reset_index().rename(columns={"mes":"Mes","precip_sum":"Valor"})
                return {"ok": True, "message": msg, "value": val, "unit":"mm", "context":{"station":st_name,"year":year}, "chart_df": df_plot}
            col = f"{var}_{metric}" if metric in ("mean","min","max") else None
            if col and col in dfy.columns:
                val = float(dfy[col].mean())
                unit = UNITS.get(var, "")
                msg = f"En {year}, **{st_name}** tuvo **{metric}** anual de **{var}** = **{val:.2f} {unit}**."
                df_plot = dfy.groupby("mes")[col].mean().reset_index().rename(columns={"mes":"Mes",col:"Valor"})
                return {"ok": True, "message": msg, "value": val, "unit": unit, "context":{"station":st_name,"year":year}, "chart_df": df_plot}

    # Si sólo piden “mes X” (sin año) → climatología de ese mes
    if (month is not None) and (year is None):
        if metric == "count_rain_days":
            val = float(dfm[dfm["mes"]==month]["rain_days"].mean())
            msg = f"Climatología en **{st_name}** para **{_pretty_month(month)}**: **{val:.1f} días con lluvia** (promedio)."
            df_plot = dfm.groupby("mes")["rain_days"].mean().reset_index().rename(columns={"mes":"Mes","rain_days":"Valor"})
            return {"ok": True, "message": msg, "value": val, "unit":"días", "context":{"station":st_name,"month":month,"scope":"climatología"}, "chart_df": df_plot}

        if metric == "sum" and var == "precip":
            val = float(dfm[dfm["mes"]==month]["precip_sum"].mean())
            msg = f"Climatología en **{st_name}** para **{_pretty_month(month)}**: **{val:.1f} mm** de precipitación acumulada mensual (promedio)."
            df_plot = dfm.groupby("mes")["precip_sum"].mean().reset_index().rename(columns={"mes":"Mes","precip_sum":"Valor"})
            return {"ok": True, "message": msg, "value": val, "unit":"mm", "context":{"station":st_name,"month":month,"scope":"climatología"}, "chart_df": df_plot}

        col = f"{var}_{metric}" if metric in ("mean","min","max") else None
        if col and col in dfm.columns:
            val = float(dfm[dfm["mes"]==month][col].mean())
            unit = UNITS.get(var, "")
            msg = f"Climatología en **{st_name}** para **{_pretty_month(month)}**: **{metric}** de **{var}** = **{val:.2f} {unit}**."
            df_plot = dfm.groupby("mes")[col].mean().reset_index().rename(columns={"mes":"Mes",col:"Valor"})
            return {"ok": True, "message": msg, "value": val, "unit": unit, "context":{"station":st_name,"month":month,"scope":"climatología"}, "chart_df": df_plot}

    # Fallback simple
    return {"ok": False, "message":"No pude interpretar del todo la consulta. Probá indicando: estación, variable y métrica (máximo/mínimo/promedio/suma o 'días con lluvia').", "value": None, "unit": None, "context": {}, "chart_df": None}
