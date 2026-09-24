# src/ui/labels.py
from __future__ import annotations
import pandas as pd

# === Diccionario maestro (código_interno: (nombre_amigable, unidad)) ===
VAR_META = {
    # Meteo y derivados
    "etc_penman":   ("ETc (Penman)", "mm/día"),
    "evap_piche":   ("Evaporación Piché", "mm/día"),
    "evap_tanque":  ("Evaporación Tanque A", "mm/día"),
    "temp_max":     ("Temp. máxima", "°C"),
    "temp_min":     ("Temp. mínima", "°C"),
    "temp_med":     ("Temp. media", "°C"),
    "hr_media":     ("HR media", "%"),
    "viento":       ("Vel. del viento", "km/día"),
    "rad_solar":    ("Radiación solar", "cal/cm²·día"),
    "vpd":          ("Déficit de presión de vapor", "kPa"),
    "ra":           ("Radiación extraterrestre", "MJ·m⁻²·día⁻¹"),
    "daylength":    ("Horas de luz", "h"),
    "precip":       ("Precipitación diaria", "mm"),
    "lluvia_bin":   ("Día con lluvia", "0/1"),
    "dias_con_lluvia": ("Días con lluvia", "d"), # Consolidado
    "dias_sin_lluvia": ("Días sin lluvia", "d"),
    "dias_secos":    ("Días sin lluvia", "d"),
    "dias_lluvia":  ("Días con lluvia", "d"), # Consolidado

    # Ubicación
    "latitud":      ("Latitud", "°"),
    "longitud":     ("Longitud", "°"),
    "altitud":      ("Altitud", "m"),

    # Features temporales
    "anio":         ("Año", ""),
    "year":         ("Año", ""), # Mantener 'year' si se usa como feature raw
    "mes":          ("Mes", ""),
    "doy":          ("Día del año", ""),
    "doy_sin":      ("Seno(Día del año)", ""),
    "doy_cos":      ("Coseno(Día del año)", ""),

    # Derivados de ventana móvil
    "precip_7d":    ("Precip. 7 días", "mm"),
    "temp_med_7d":  ("Temp. media 7 días", "°C"),
    "viento_7d":    ("Vel. viento 7 días", "km/día"),
    "hr_media_7d":  ("HR media 7 días", "%"),
    "t_range":      ("Rango térmico", "°C"),

    # Métricas de entrenamiento y reporte
    "rmse_cv_mean":    ("RMSE (CV)", ""),
    "mae_cv_mean":     ("MAE (CV)", ""),
    "r2_cv_mean":      ("R² (CV)", ""),
    "roc_auc_cv_mean": ("ROC-AUC (CV)", ""),
    "pr_auc_cv_mean":  ("PR-AUC (CV)", ""),
    "brier_cv_mean":   ("Brier (CV)", ""),
    "f1_cv_mean":      ("F1 (CV)", ""),
    "folds_total":     ("Folds totales", ""),
    "folds_auc_valid": ("Folds con ROC-AUC válido", ""),
    "folds_f1_valid":  ("Folds con F1 válido", ""),
    "cv_strategy":     ("Estrategia CV", ""),
    "n_groups":        ("Nº grupos", ""),
    "unique_stations": ("Estaciones usadas", ""),
    "note":            ("Nota", ""),
    "trained_at":      ("Fecha de entrenamiento", ""),

    # Agregados mensuales para tablas
    "pp_mm":        ("Precipitación mensual", "mm"),
    "promedio":     ("Promedio", ""),
    "minimo":       ("Mínimo", ""),
    "maximo":       ("Máximo", ""),
    "desvio":       ("Desvío", ""),
    "CV_%":         ("CV %", "%"),
    "promedio_historico":  ("Promedio Histótico", ""), # Consolidado
}

MESES = ["Ene","Feb","Mar","Abr","May","Jun","Jul","Ago","Set","Oct","Nov","Dic"]
MES_MAP = {i+1: n for i, n in enumerate(MESES)}

def var_label(code: str) -> str:
    """Devuelve el nombre amigable de una variable."""
    return VAR_META.get(code, (code, ""))[0]

def var_unit(code: str) -> str:
    """Devuelve la unidad de una variable."""
    return VAR_META.get(code, ("", ""))[1]

# Funciones friendly_var y friendly_metric que se estaban importando
friendly_var = var_label
friendly_metric = var_label # Asumimos que las métricas también usan los nombres amigables de VAR_META

def to_internal(label: str) -> str:
    """Inverso: de nombre amigable (label) a nombre de columna interna (code)."""
    # Crear un mapeo inverso dinámicamente desde VAR_META
    inverse_mapper = {v[0]: k for k, v in VAR_META.items()}

    # Intentar buscar la etiqueta directamente
    if label in inverse_mapper:
        return inverse_mapper[label]

    # Si no se encuentra, devolver la etiqueta original como último recurso
    # Esto es útil si se pasa una etiqueta que no está en VAR_META
    return label


def relabel_df(df: pd.DataFrame, *, axis: int = 1) -> pd.DataFrame:
    """Renombra columnas/índices con nombres amigables (solo display)."""
    mapper = {k: v[0] for k, v in VAR_META.items()}
    return df.rename(columns=mapper) if axis == 1 else df.rename(index=mapper)

def relabel_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Renombra las columnas de un DataFrame con nombres amigables."""
    return relabel_df(df, axis=1)

def relabel_idx(df: pd.DataFrame) -> pd.DataFrame:
    """Renombra el índice de un DataFrame con nombres amigables."""
    return relabel_df(df, axis=0)