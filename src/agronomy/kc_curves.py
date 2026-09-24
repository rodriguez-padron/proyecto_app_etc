# src/agronomy/kc_curves.py
from __future__ import annotations
import numpy as np
import pandas as pd

# Kc aproximados (FAO-56). Ajusta a tu zona si querés.
CROPS = {
    "Maíz": {"stages": [20, 30, 40, 30], "kc": [0.30, 1.15, 1.15, 0.60]},
    "Soja": {"stages": [15, 25, 45, 25], "kc": [0.35, 1.05, 1.05, 0.70]},
    "Trigo": {"stages": [20, 30, 40, 30], "kc": [0.40, 1.05, 1.05, 0.85]},
}


def kc_series(crop: str, sowing_date, dates: pd.Series | list) -> pd.Series:
    """
    Devuelve una serie diaria de Kc para 'dates' a partir de la fecha de siembra.
    Stages = [L_ini, L_dev, L_mid, L_late]
    kc = [kc_ini, kc_mid, kc_mid, kc_end] (crece lineal en desarrollo y decrece en late)
    """
    spec = CROPS[crop]
    Lini, Ldev, Lmid, Llate = spec["stages"]
    kc_ini, kc_mid, kc_end = spec["kc"][0], spec["kc"][1], spec["kc"][3]

    d = pd.to_datetime(dates).dt.normalize()
    dsow = pd.to_datetime(sowing_date).normalize()

    # ➡️ Corrección: Usar el accesorio .dt para acceder a los días de la serie de timedelta ⬅️
    t = (d - dsow).dt.days.astype(int)

    kc = np.full(len(t), kc_ini, dtype=float)
    # Desarrollo: 0..Lini -> kc_ini ; Lini..Lini+Ldev -> lineal hasta kc_mid
    t_dev0, t_dev1 = Lini, Lini + Ldev
    mask_dev = (t >= t_dev0) & (t < t_dev1)
    frac = (t[mask_dev] - t_dev0) / max(Ldev, 1e-9)
    kc[mask_dev] = kc_ini + frac * (kc_mid - kc_ini)

    # Medio (pleno): t_dev1..t_dev1+Lmid -> kc_mid
    t_mid0, t_mid1 = t_dev1, t_dev1 + Lmid
    kc[(t >= t_mid0) & (t < t_mid1)] = kc_mid

    # Final (senescencia): t_mid1..t_mid1+Llate -> decae lineal a kc_end
    t_late0, t_late1 = t_mid1, t_mid1 + Llate
    mask_late = (t >= t_late0) & (t < t_late1)
    frac2 = (t[mask_late] - t_late0) / max(Llate, 1e-9)
    kc[mask_late] = kc_mid + frac2 * (kc_end - kc_mid)

    # Fuera del ciclo: antes siembra = kc_ini; después t_late1 = kc_end
    kc[t >= t_late1] = kc_end

    return pd.Series(kc, index=d, name="Kc")