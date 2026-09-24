# src/models/bucket.py
from __future__ import annotations
import numpy as np
import pandas as pd

def simulate_bucket(
    df_daily: pd.DataFrame,
    eto_col: str = "etc_penman",   # ETo (o ETref). Si ya tienes ETc, pon etc_col y usa kc=1.
    precip_col: str = "precip",
    kc: pd.Series | float = 1.0,   # Serie diaria (index fecha) o constante
    fc: float = 0.32,               # θ_FC (m3/m3)
    pwp: float = 0.15,              # θ_PWP (m3/m3)
    zr: float = 0.60,               # profundidad de raíces (m)
    p: float = 0.45,                # fracción RAW (readily available water)
    rain_eff: float = 0.90,         # eficiencia de lluvia efectiva
    refill_to_fc: bool = True       # cuando riegue: rellenar a FC (Dr=0) o a RAW
):
    """
    Modelo 'cubeta' diario tipo FAO-56 simplificado.
    Devuelve un DataFrame con: fecha, ETo, Kc, ETc, Pef, Dr, RAW, TAW, Irr_mm, deficit.
    """
    df = df_daily.copy()
    df["fecha"] = pd.to_datetime(df["fecha"]).dt.normalize()
    df = df.sort_values("fecha")

    # ETc = ETo * Kc
    if isinstance(kc, pd.Series):
        kc = kc.reindex(df["fecha"]).fillna(method="ffill").fillna(method="bfill").to_numpy()
    else:
        kc = float(kc)
    ETo = df[eto_col].fillna(0).to_numpy(dtype=float)
    ETc = ETo * kc

    P = df[precip_col].fillna(0).to_numpy(dtype=float)
    Pef = P * float(rain_eff)

    # TAW & RAW (mm)
    TAW = 1000.0 * max(fc - pwp, 0.0) * float(zr)
    RAW = float(p) * TAW

    # Dr = depleción (0 en FC, crece con evapotranspiración)
    Dr = np.zeros(len(df), dtype=float)
    Irr = np.zeros(len(df), dtype=float)

    for i in range(len(df)):
        # lluvia efectiva primero (entra al suelo)
        inf = Pef[i]
        # consumo por ETc
        dnext = (Dr[i-1] if i>0 else 0.0) + ETc[i] - inf
        dnext = np.clip(dnext, 0.0, TAW)

        # ¿Regar? si dnext > RAW
        if dnext > RAW:
            if refill_to_fc:
                irr = dnext  # relleno hasta FC -> Dr=0
                dnext = 0.0
            else:
                irr = dnext - RAW  # relleno hasta RAW
                dnext = RAW
        else:
            irr = 0.0

        Irr[i] = irr
        Dr[i]  = dnext

    out = pd.DataFrame({
        "fecha": df["fecha"].to_numpy(),
        "ETo": ETo,
        "Kc": np.atleast_1d(kc),
        "ETc": ETc,
        "Pef": Pef,
        "TAW": TAW,
        "RAW": RAW,
        "Dr": Dr,
        "Irr_mm": Irr,
        "deficit": Dr - RAW   # >0 déficit “no confortable”
    })
    return out
