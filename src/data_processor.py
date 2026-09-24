# src/data_processor.py
import pandas as pd
import numpy as np
from pathlib import Path

# Suponiendo que estas funciones helper existen en tu proyecto
def _standardize_columns(df):
    return df
def _auto_fix_decimals(df):
    return df
def _coerce_weird_numeric_strings(df, cols):
    return df
def _parse_fecha_col(df):
    return pd.to_datetime(df['fecha'], errors='coerce')
def _auto_normalize_rad_solar(df):
    return df

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "datos_estaciones.csv"

# Column alias mapping for robustness
ALIASES = {
    'fecha': ['fecha','date','dia','day'],
    'id_estacion': ['id_estacion','estacion','station','id','id-estacion','id_est'],
    'altitud': ['altitud','elev','elevacion','altitude','msnm'],
    'latitud': ['latitud','lat','latitude'],
    'longitud': ['longitud','lon','long','longitude'],
    'temp_max': ['temp_max','tmax','tempmax','t_max','temperatura_max','tx'],
    'temp_min': ['temp_min','tmin','tempmin','t_min','temperatura_min','tn'],
    'hr_media': ['hr_media','humedad_relativa','hr','rh','hr_prom','hum_rel'],
    'viento': ['viento','vel_viento','wind','velocidad_viento'],
    'rad_solar': ['rad_solar','radiacion','radiacion_solar','rs','rad','rg'],
    'precip': ['precip','pp','precipitacion','lluvia','rain'],
    'evap_piche': ['evap_piche','evap_p','piche'],
    'evap_tanque': ['evap_tanque','evap_t','tanque','evap_class_a','evap_clase_a'],
    'etc_penman': ['etc_penman','etc','eto','eto_penman','etr','eto_pm']
}

def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c.strip().lower().replace(' ', '_') for c in df.columns]
    df.columns = cols
    mapping = {}
    for std, alts in ALIASES.items():
        for alt in alts:
            if alt in df.columns:
                mapping[alt] = std
                break
    return df.rename(columns=mapping)

def _parse_fecha_col(df: pd.DataFrame) -> pd.Series:
    """Intenta parsear 'fecha' probando dayfirst y monthfirst, elige el que más válidos dé."""
    s = df['fecha'].astype(str).str.strip()
    p_dayfirst   = pd.to_datetime(s, dayfirst=True,  errors='coerce')
    p_monthfirst = pd.to_datetime(s, dayfirst=False, errors='coerce')
    parsed = p_monthfirst if p_monthfirst.notna().sum() > p_dayfirst.notna().sum() else p_dayfirst
    return parsed.dt.normalize()

def _auto_fix_decimals(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte '1.234,5' → '1234.5' cuando hay coma decimal en una fracción relevante de filas."""
    for c in df.columns:
        if df[c].dtype == object:
            try:
                frac_with_comma = df[c].str.contains(',', regex=False).mean()
            except Exception:
                frac_with_comma = 0
            if frac_with_comma and frac_with_comma > 0.3:
                try:
                    df[c] = (df[c]
                             .str.replace('.', '', regex=False)
                             .str.replace(',', '.', regex=False))
                except Exception:
                    pass
    return df

def _auto_normalize_rad_solar(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza rad_solar a MJ/m²/día según rango típico detectado."""
    if 'rad_solar' not in df.columns:
        return df
    rs = pd.to_numeric(df['rad_solar'], errors='coerce')
    med = rs.median()
    if pd.isna(med):
        return df
    # Heurísticas:
    # - MJ/m²/día típico: 8..60 -> no tocar
    # - cal/cm²/día típico: 200..1200 -> ×0.04184
    # - Wh/m²/día típico: 2000..10000 -> ×0.0036
    # - W/m² promedio diario: 100..1000 -> ×0.0864
    if 8 <= med <= 60:
        return df
    elif 200 <= med <= 1200:
        df['rad_solar'] = rs * 0.04184
    elif 2000 <= med <= 10000:
        df['rad_solar'] = rs * 0.0036
    elif 100 <= med <= 1000:
        conv = rs * 0.0864
        df['rad_solar'] = conv if conv.median() <= 45 else rs * 0.04184
    return df

def load_and_clean(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """
    Carga, limpia y estandariza los datos de un archivo CSV de estaciones.
    Maneja múltiples separadores y problemas de codificación.
    """
    # 🔴 MANEJO DE CODIFICACIÓN
    try:
        # Intenta leer asumiendo que el separador es ';' y la codificación es UTF-8
        df = pd.read_csv(csv_path, sep=';')
    except UnicodeDecodeError:
        # Si falla, intenta con la codificación 'latin-1' que es común para caracteres especiales.
        try:
            df = pd.read_csv(csv_path, sep=';', encoding='latin-1')
        except Exception:
            # Si aún así falla, prueba con detección automática (aunque menos fiable)
            try:
                df = pd.read_csv(csv_path, sep=None, engine='python', encoding='latin-1')
            except Exception as e:
                raise ValueError(f"No se pudo leer el archivo CSV. Error: {e}")

    df = _standardize_columns(df)
    df = _auto_fix_decimals(df)

    # --- helper: marcar strings raros como NaN en columnas numéricas ---
    def _coerce_weird_numeric_strings(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        for c in cols:
            if c in df.columns and df[c].dtype == object:
                df[c] = (df[c].astype(str)
                             .str.replace('−','-', regex=False)
                             .str.replace('–','-', regex=False)
                             .str.replace('—','-', regex=False))
        num_regex = r'^\s*[+-]?(\d+([.,]\d*)?|[.,]\d+)\s*$'
        for c in cols:
            if c in df.columns and df[c].dtype == object:
                s = df[c].astype(str)
                ok = s.str.match(num_regex, na=False)
                df.loc[~ok, c] = np.nan
        return df

    # Parseo de fecha robusto
    if 'fecha' not in df.columns:
        raise ValueError("No se encontró la columna 'fecha'. Verificá encabezados.")
    df['fecha'] = _parse_fecha_col(df)
    df = df.dropna(subset=['fecha'])

    # Chequear columnas requeridas
    required = ['id_estacion','latitud','longitud','altitud',
                'temp_max','temp_min','hr_media','viento','rad_solar','precip','etc_penman']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {missing}. Encabezados detectados: {list(df.columns)}")

    # Columnas numéricas objetivo
    num_cols = ['altitud','latitud','longitud','temp_max','temp_min','hr_media',
                'viento','rad_solar','precip','evap_piche','evap_tanque','etc_penman']

    # 1) strings raros -> NaN y convertir a numérico
    df = _coerce_weird_numeric_strings(df, num_cols)
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')

    # 2) sentinels -> NaN
    SENTINELS = {-99, -999, -9999}
    for c in num_cols:
        if c in df.columns:
            df[c] = df[c].replace(list(SENTINELS), np.nan)

    # 3) limpieza por rangos plausibles
    if 'hr_media' in df.columns:
        df.loc[(df['hr_media'] < 0) | (df['hr_media'] > 100), 'hr_media'] = np.nan
    for c in ['viento','rad_solar','precip','evap_piche','evap_tanque','etc_penman','altitud']:
        if c in df.columns:
            df.loc[df[c] < 0, c] = np.nan
    if 'latitud' in df.columns:
        df.loc[(df['latitud'] < -90) | (df['latitud'] > 90), 'latitud'] = np.nan
    if 'longitud' in df.columns:
        df.loc[(df['longitud'] < -180) | (df['longitud'] > 180), 'longitud'] = np.nan

    # 4) normalización de unidades
    if 'viento' in df.columns:
        v = df['viento'].dropna()
        if not v.empty and (v > 50).mean() > 0.2:
            df['viento'] = df['viento'] / 86.4
    df = _auto_normalize_rad_solar(df)

    # 5) derivadas temporales + VPD + lluvia_bin
    df['year'] = df['fecha'].dt.year
    df['doy'] = df['fecha'].dt.dayofyear
    df['doy_sin'] = np.sin(2 * np.pi * df['doy'] / 365.25)
    df['doy_cos'] = np.cos(2 * np.pi * df['doy'] / 365.25)
    phi = np.deg2rad(df['latitud'].astype(float))
    doy_rad = 2 * np.pi * df['doy'] / 365.25
    delta = 0.409 * np.sin(doy_rad - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0))
    df['daylength'] = (24 / np.pi) * ws
    dr = 1 + 0.033 * np.cos(2 * np.pi * df['doy'] / 365.0)
    Gsc = 0.0820
    df['ra'] = (24 * 60 / np.pi) * Gsc * dr * (ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws))
    tmean = (df['temp_max'] + df['temp_min']) / 2.0
    es = 0.6108 * np.exp((17.27 * tmean) / (tmean + 237.3))
    ea = es * (df['hr_media'] / 100.0)
    df['vpd'] = (es - ea).clip(lower=0)
    maskp = df['precip'].notna()
    df['lluvia_bin'] = np.nan
    df.loc[maskp, 'lluvia_bin'] = (df.loc[maskp, 'precip'] >= 1.0).astype('int8')

    # 6) limpieza mínima final
    df['id_estacion'] = df['id_estacion'].astype(str).str.strip()
    df = df.drop_duplicates(subset=['id_estacion', 'fecha'], keep='last')
    df = df.dropna(subset=['latitud', 'longitud'])
    df = df.sort_values(['id_estacion', 'fecha']).reset_index(drop=True)

    # === Features derivados para modelado ===
    g = df.groupby('id_estacion', group_keys=False)
    # medias móviles (7d)
    df['temp_med'] = ((df['temp_max'] + df['temp_min'])/2.0).astype('float32')
    for col, new in [
        ('precip', 'precip_7d'),
        ('temp_med', 'temp_med_7d'),
        ('viento', 'viento_7d'),
        ('hr_media', 'hr_media_7d'),
    ]:
        if col in df.columns:
            df[new] = g[col].rolling(7, min_periods=1).mean().reset_index(level=0, drop=True).astype('float32')
    # rango térmico diario
    if 'temp_max' in df.columns and 'temp_min' in df.columns:
        df['t_range'] = (df['temp_max'] - df['temp_min']).astype('float32')
    # días sin lluvia (desde última precip > 0)
    def _days_since_rain(s):
        s = s.fillna(0).to_numpy()
        out = []
        cnt = 0
        for x in s:
            if x > 0: cnt = 0
            else:     cnt += 1
            out.append(cnt)
        return pd.Series(out)
    if 'precip' in df.columns:
        df['dias_sin_lluvia'] = g['precip'].apply(_days_since_rain).reset_index(level=0, drop=True).astype('int16')

    # 7) compactar dtypes
    float_cols = ['altitud', 'latitud', 'longitud', 'temp_max', 'temp_min', 'hr_media',
                  'viento', 'rad_solar', 'precip', 'evap_piche', 'evap_tanque', 'etc_penman',
                  'doy_sin', 'doy_cos', 'vpd']
    for c in float_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce').astype('float32', copy=False)
    if 'year' in df.columns:
        df['year'] = pd.to_numeric(df['year'], errors='coerce').fillna(0).astype('int16', copy=False)
    if 'doy' in df.columns:
        df['doy'] = pd.to_numeric(df['doy'], errors='coerce').fillna(0).astype('int16', copy=False)
    df['id_estacion'] = df['id_estacion'].astype('category')
    return df

def basic_stats(df: pd.DataFrame) -> dict:
    out = {}
    out['periodo'] = {'min_fecha': str(df['fecha'].min().date()), 'max_fecha': str(df['fecha'].max().date())}
    out['n_estaciones'] = int(df['id_estacion'].nunique())
    out['estaciones'] = sorted(df['id_estacion'].unique().tolist())
    out['registros'] = int(len(df))
    out['missing_por_columna'] = {k: float(v) for k,v in df.isna().mean().round(3).to_dict().items()}
    agg = df.groupby('id_estacion').agg(
        registros=('fecha','count'),
        lat=('latitud','first'), lon=('longitud','first'),
        alt=('altitud','first'),
        etc_mean=('etc_penman','mean'),
        precip_mean=('precip','mean')
    ).reset_index()
    out['por_estacion'] = agg.to_dict(orient='records')
    return out

if __name__ == '__main__':
    df = load_and_clean()
    print(basic_stats(df))