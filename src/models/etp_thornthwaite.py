# src/models/etp_thornthwaite.py
import numpy as np
import pandas as pd
import calendar

# --- Astronomía: fotoperiodo (FAO-56) ---
def _daylength_hours(lat_deg: float, doy: int) -> float:
    phi = np.deg2rad(lat_deg)
    delta = 0.409 * np.sin((2*np.pi/365.0)*doy - 1.39)         # declinación solar (rad)
    ws = np.arccos(np.clip(-np.tan(phi)*np.tan(delta), -1, 1)) # ángulo horario ocaso (rad)
    return 24.0/np.pi * ws                                     # horas

def _mid_doy(year: int, month: int) -> int:
    # DOY aproximando al día 15 de cada mes
    days_prev = sum(calendar.monthrange(year, m)[1] for m in range(1, month))
    return days_prev + min(15, calendar.monthrange(year, month)[1])

# --- Índice térmico anual de Thornthwaite e "a" ---
def thornthwaite_I_and_a(monthly_T: np.ndarray) -> tuple[float, float]:
    # monthly_T: 12 valores (°C). T<0 se truncan a 0 según Thornthwaite.
    T = np.asarray(monthly_T, dtype=float)
    T = np.where(T > 0, T, 0.0)
    I = np.sum((T/5.0)**1.514)
    a = (6.75e-7)*I**3 - (7.71e-5)*I**2 + (1.792e-2)*I + 0.49239
    return I, a

# --- Cálculo mensual (mm/mes) con corrección por día/mes y fotoperiodo ---
def thornthwaite_monthly_etp(Tm: float, lat: float, year: int, month: int,
                             I: float, a: float) -> float:
    if (Tm is None) or np.isnan(Tm) or (Tm <= 0) or (I <= 0):
        return 0.0
    n_days = calendar.monthrange(year, month)[1]
    doy = _mid_doy(year, month)
    L = _daylength_hours(lat, doy)           # horas de luz
    # ETP_mensual (mm/mes) – fórmula original con factores (L/12)*(N/30)
    return 16.0 * (L/12.0) * (n_days/30.0) * ((10.0*Tm/I)**a)

# --- API principal: desde un DataFrame diario por estación ---
def thornthwaite_from_df(df_est: pd.DataFrame,
                         temp_col: str = "temp_med",
                         lat_col: str = "latitud") -> pd.DataFrame:
    """
    Devuelve tabla mensual con ETP (mm/mes) y ETP media diaria (mm/d).
    df_est: DataFrame de UNA estación con columnas 'fecha', temp_col, lat_col.
    """
    d = df_est.copy()
    d["fecha"] = pd.to_datetime(d["fecha"])
    # CORRECCIÓN VERIFICADA: Usar 'anio' y 'mes' para consistencia en todo el proyecto
    d["anio"]  = d["fecha"].dt.year
    d["mes"] = d["fecha"].dt.month
    if temp_col not in d.columns:
        if {"temp_max","temp_min"}.issubset(set(d.columns)):
            d[temp_col] = (d["temp_max"] + d["temp_min"])/2.0
        else:
            raise ValueError("No se encontró temp_med ni (temp_max,temp_min).")

    # Asegurarse de que latitud no sea NaN antes de usar iloc[0]
    if d[lat_col].dropna().empty:
        raise ValueError(f"La columna '{lat_col}' no tiene valores válidos en el DataFrame.")
    lat = float(d[lat_col].dropna().iloc[0])


    # temperaturas medias mensuales por año
    tmon = (d.groupby(["anio","mes"], as_index=False) # CORRECCIÓN VERIFICADA: Agrupar por 'anio', 'mes'
              [temp_col].mean()
              .rename(columns={temp_col:"Tmes"}))

    out = []
    for yr, g in tmon.groupby("anio"): # CORRECCIÓN VERIFICADA: Agrupar por 'anio'
        # construimos el vector de 12 meses (faltantes como 0)
        T12 = np.zeros(12, dtype=float)
        for _, row in g.iterrows():
            T12[int(row["mes"])-1] = row["Tmes"] # Usar 'mes'
        I, a = thornthwaite_I_and_a(T12)

        for _, row in g.iterrows():
            m  = int(row["mes"]) # Usar 'mes'
            Tm = float(row["Tmes"])
            etp_m = thornthwaite_monthly_etp(Tm, lat, int(yr), m, I, a)
            n_days = calendar.monthrange(int(yr), m)[1]
            out.append({
                "anio": int(yr), # CORRECCIÓN VERIFICADA: Usar 'anio'
                "mes": m,      # CORRECCIÓN VERIFICADA: Usar 'mes'
                "lat": lat,
                "Tmes": Tm,
                "ETP_mm_mes": etp_m,
                "ETP_mm_d":  etp_m / n_days if n_days > 0 else np.nan
            })
    return pd.DataFrame(out).sort_values(["anio","mes"]).reset_index(drop=True)