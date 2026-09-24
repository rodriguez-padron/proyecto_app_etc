# src/visualizer.py
from __future__ import annotations

import json
import warnings
from pathlib import Path

import folium
import joblib
import numpy as np
import pandas as pd
from folium.plugins import HeatMap

from .data_processor import load_and_clean

warnings.filterwarnings("ignore", category=FutureWarning)

# Rutas del proyecto / modelos
ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

# -------------------- utilidades base --------------------

def _bbox(df: pd.DataFrame) -> dict:
    """Bounding box del dataset."""
    return dict(
        min_lat=float(df["latitud"].min()),
        max_lat=float(df["latitud"].max()),
        min_lon=float(df["longitud"].min()),
        max_lon=float(df["longitud"].max()),
    )


try:
    from scipy.spatial import cKDTree
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


def idw_interpolate(
    df_date: pd.DataFrame,
    var: str,
    lats: np.ndarray,
    lons: np.ndarray,
    power: float = 2.0,
    k: int | None = None,
) -> np.ndarray:
    """
    Interpolación IDW (vectorizada). Usa SciPy si está disponible (cKDTree).
    """
    vals = df_date[var].to_numpy(dtype=float)
    ys = df_date["latitud"].to_numpy(dtype=float)
    xs = df_date["longitud"].to_numpy(dtype=float)
    grid_lon, grid_lat = np.meshgrid(lons, lats)
    pts = np.c_[grid_lat.ravel(), grid_lon.ravel()]

    if _HAS_SCIPY and k is not None:
        k = int(min(k, len(vals)))
        tree = cKDTree(np.c_[ys, xs])
        d, idx = tree.query(pts, k=k)
        w = 1.0 / np.maximum(d, 1e-12) ** power
        sel = vals[idx]
        num = (w * sel).sum(axis=1)
        den = w.sum(axis=1)
        out = (num / np.maximum(den, 1e-12)).reshape(grid_lat.shape)
        return out

    dy = grid_lat[None, :, :] - ys[:, None, None]
    dx = grid_lon[None, :, :] - xs[:, None, None]
    d = np.hypot(dy, dx)
    w = 1.0 / np.maximum(d, 1e-12) ** power
    num = (w * vals[:, None, None]).sum(axis=0)
    den = w.sum(axis=0)
    return num / np.maximum(den, 1e-12)


def make_grid(df: pd.DataFrame, n: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Crea grilla regular en el bounding box del dataset."""
    bb = _bbox(df)
    lats = np.linspace(bb["min_lat"], bb["max_lat"], n)
    lons = np.linspace(bb["min_lon"], bb["max_lon"], n)
    return lats, lons


def _pick_day_or_nearest(df: pd.DataFrame, day: pd.Timestamp) -> tuple[pd.Timestamp, pd.DataFrame]:
    """Devuelve (día usado, subset) para el día exacto o el más cercano con datos."""
    dsel = df[df["fecha"] == day]
    if not dsel.empty:
        return day, dsel

    all_days = np.sort(df["fecha"].dt.normalize().unique())
    if len(all_days) == 0:
        raise ValueError("No hay fechas en el dataset.")
    idx = np.argmin(np.abs(all_days - np.datetime64(day)))
    used_day = pd.to_datetime(all_days[idx])
    dsel = df[df["fecha"] == used_day]
    if dsel.empty:
        raise ValueError("No hay datos en fechas cercanas.")
    return used_day, dsel


def _ensure_models():
    """Carga modelos entrenados o lanza FileNotFoundError si faltan."""
    m1 = MODELS_DIR / "modelo_etc.pkl"
    m2 = MODELS_DIR / "modelo_precipitacion.pkl"
    if not m1.exists() or not m2.exists():
        raise FileNotFoundError("Faltan modelos. Ejecutá el entrenamiento (src/model_trainer.py).")
    return joblib.load(m1), joblib.load(m2)


def _add_base_tiles(m: folium.Map) -> None:
    """Proveedores de mapas base."""
    folium.TileLayer(
        tiles="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
        attr="&copy; OpenStreetMap contributors",
        name="OpenStreetMap",
    ).add_to(m)
    folium.TileLayer(
        tiles="https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png",
        attr="&copy; OpenStreetMap contributors, &copy; CARTO",
        name="CartoDB Positron",
    ).add_to(m)


def _station_points(df: pd.DataFrame) -> pd.DataFrame:
    """Lat/Lon/Alt por estación (medianas robustas)."""
    return (
        df.dropna(subset=["latitud", "longitud"])
        .groupby("id_estacion")
        .agg(
            latitud=("latitud", "median"),
            longitud=("longitud", "median"),
            altitud=("altitud", "median"),
        )
        .reset_index()
    )


def _add_station_markers(
    m: folium.Map, df_all: pd.DataFrame, name: str = "Estaciones", show: bool = True
) -> None:
    """Capa de marcadores con tooltip/popup informativo."""
    fg = folium.FeatureGroup(name=name, show=show)
    for _, r in _station_points(df_all).iterrows():
        tip = (
            f"{r['id_estacion']}<br>"
            f"Altitud: {r['altitud']:.0f} m<br>"
            f"Lat: {r['latitud']:.4f}, Lon: {r['longitud']:.4f}"
        )
        folium.CircleMarker(
            [r["latitud"], r["longitud"]],
            radius=6,
            color="#111",
            weight=1,
            fill=True,
            fill_color="#fff",
            fill_opacity=0.95,
            tooltip=folium.Tooltip(tip, sticky=True),
            popup=folium.Popup(tip, max_width=250),
        ).add_to(fg)
    fg.add_to(m)


def _to_heatmap_points_raw(lat_arr, lon_arr, val_arr):
    """Convierte (lat,lon,val) → lista de puntos para HeatMap, filtrando NaN."""
    lat = np.asarray(lat_arr, dtype=float)
    lon = np.asarray(lon_arr, dtype=float)
    val = np.asarray(val_arr, dtype=float)
    pts = np.column_stack([lat, lon, val])
    pts = pts[~np.isnan(pts).any(axis=1)]
    vmin = float(np.nanmin(val))
    vmax = float(np.nanmax(val))
    return pts.tolist(), (vmin, vmax)

# -------------------- features del modelo --------------------

def _expected_features() -> list[str]:
    rep_path = MODELS_DIR / "report.json"
    if rep_path.exists():
        try:
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            feats = rep.get("ETC_RF", {}).get("features", None)
            if isinstance(feats, list) and len(feats) > 0:
                return feats
        except Exception:
            pass
    # Fallback
    return [
        "latitud",
        "longitud",
        "altitud",
        "temp_max",
        "temp_min",
        "hr_media",
        "viento",
        "rad_solar",
        "vpd",
        "doy_sin",
        "doy_cos",
        "year",
    ]


def _proba_one_from_pipeline(pipe, X: pd.DataFrame) -> np.ndarray:
    proba = pipe.predict_proba(X)
    if proba.ndim == 1:
        proba = proba.reshape(-1, 1)
    if proba.shape[1] >= 2:
        return proba[:, 1].astype(float)
    classes = getattr(pipe, "classes_", np.array([0]))
    return (
        np.ones(len(X)) if (len(classes) and int(classes[0]) == 1) else np.zeros(len(X))
    ).astype(float)


def _astro_features(lat: float, doy: int, year: int) -> tuple[float, float]:
    """Duración del día (h) y radiación astronómica (Ra) para un punto."""
    phi = np.deg2rad(float(lat))
    delta = 0.409 * np.sin(2 * np.pi * doy / 365.25 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0))
    daylength = (24 / np.pi) * ws
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365.0)
    Gsc = 0.0820
    ra = (24 * 60 / np.pi) * Gsc * dr * (
        ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws)
    )
    return float(daylength), float(ra)


def _grid_features(
    lats: np.ndarray,
    lons: np.ndarray,
    grids: dict[str, np.ndarray],
    year: int,
    doy_sin: float,
    doy_cos: float,
    doy: int | None = None,
) -> pd.DataFrame:
    """DataFrame de features por celda de la grilla (orden exacto que espera el modelo)."""
    glon, glat = np.meshgrid(lons, lats)
    n = glon.size
    base = {
        "latitud": glat.ravel(),
        "longitud": glon.ravel(),
        "altitud": grids["altitud"].ravel(),
        "temp_max": grids["temp_max"].ravel(),
        "temp_min": grids["temp_min"].ravel(),
        "hr_media": grids["hr_media"].ravel(),
        "viento": grids["viento"].ravel(),
        "rad_solar": grids["rad_solar"].ravel(),
        "vpd": grids["vpd"].ravel(),
        "doy_sin": np.full(n, doy_sin, dtype=float),
        "doy_cos": np.full(n, doy_cos, dtype=float),
        "year": np.full(n, year, dtype=int),
    }

    feats = _expected_features()

    # Si el modelo usa variables astronómicas y nos dieron DOY, calcúlalas
    if (("daylength" in feats) or ("ra" in feats)) and (doy is not None):
        phi = np.deg2rad(base["latitud"])
        delta = 0.409 * np.sin(2 * np.pi * doy / 365.25 - 1.39)
        ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0))
        daylength = (24 / np.pi) * ws
        dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365.0)
        Gsc = 0.0820
        ra = (24 * 60 / np.pi) * Gsc * dr * (
            ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws)
        )
        base.setdefault("daylength", daylength.astype(float))
        base.setdefault("ra", ra.astype(float))

    X = pd.DataFrame(base)

    # Completar columnas faltantes como 0.0
    for c in feats:
        if c not in X.columns:
            X[c] = 0.0

    return X[feats]

# -------------------- mapas: histórico / diario / proyección --------------------

def station_climatology(
    df: pd.DataFrame,
    mode: str = "annual",
    month: int | None = None,
) -> pd.DataFrame:
    """
    Climatología por estación:
      - mode='annual'   → todo el año
      - mode='monthly'  → filtra por mes (1..12)
    Retorna: etc_mean, precip_mean, rain_prob por estación.
    """
    sub = df.copy()
    if mode == "monthly":
        if month is None:
            raise ValueError("Para 'monthly' especificá month=1..12")
        sub = sub[sub["fecha"].dt.month == int(month)]
        if sub.empty:
            raise ValueError(f"No hay datos para el mes {month}.")
    agg = (
        sub.groupby("id_estacion")
        .agg(
            lat=("latitud", "median"),
            lon=("longitud", "median"),
            etc_mean=("etc_penman", "mean"),
            precip_mean=("precip", "mean"),
            rain_prob=("lluvia_bin", "mean"),
        )
        .reset_index()
    )
    return agg


def historical_map(
    kind: str = "etc_mean",
    mode: str = "annual",
    month: int | None = None,
    ngrid: int = 40,
) -> folium.Map:
    """
    Mapa histórico de una métrica ('etc_mean', 'precip_mean', 'rain_prob').
    Si mode='monthly', pasar month=1..12.
    """
    df = load_and_clean()
    clim = station_climatology(df, mode=mode, month=month)
    if kind not in ("etc_mean", "rain_prob", "precip_mean"):
        raise ValueError("kind debe ser uno de: 'etc_mean', 'rain_prob', 'precip_mean'")

    tmp = clim[["lat", "lon", kind]].rename(
        columns={"lat": "latitud", "lon": "longitud", kind: "value"}
    )
    lats, lons = make_grid(df, n=ngrid)
    grid = idw_interpolate(tmp[["latitud", "longitud", "value"]], "value", lats, lons)

    center = [df["latitud"].mean(), df["longitud"].mean()]
    m = folium.Map(location=center, zoom_start=6, tiles=None, control_scale=True)
    _add_base_tiles(m)

    label = {
        "etc_mean": "ETc media (mm/d)",
        "rain_prob": "Prob. lluvia",
        "precip_mean": "Precip media (mm/d)",
    }[kind]

    # puntos para HeatMap
    lats_mesh, lons_mesh = np.meshgrid(lats, lons, indexing="ij")
    pts, _ = _to_heatmap_points_raw(lats_mesh.ravel(), lons_mesh.ravel(), grid.ravel())
    HeatMap(
        pts,
        name=f"{label} {'(anual)' if mode=='annual' else f'(mes {month})'}",
        radius=15,
        blur=25,
        max_zoom=7,
    ).add_to(m)

    # estaciones siempre visibles
    _add_station_markers(m, df, name="Estaciones", show=True)

    # límite país si existe
    geo_path = ROOT / "data" / "uruguay.geojson"
    if geo_path.exists():
        with open(geo_path, "r", encoding="utf-8") as f:
            gj = json.load(f)
        folium.GeoJson(
            gj,
            name="Límite Uruguay",
            style_function=lambda f: {"color": "#222", "weight": 1, "fillOpacity": 0},
        ).add_to(m)

    folium.LayerControl().add_to(m)
    return m


def map_prediction_for_date(
    date_str: str, ngrid: int = 40, use_nearest: bool = True, return_meta: bool = False
):
    """
    Mapa diario con predicción de ETc y P(lluvia) para la fecha dada.
    Si faltan modelos, devuelve mapa base + estaciones.
    """
    df = load_and_clean()

    # Intentar cargar modelos; si faltan, devolver mapa con estaciones
    try:
        model_etc, model_rain = _ensure_models()
    except FileNotFoundError:
        center = [df["latitud"].mean(), df["longitud"].mean()]
        m = folium.Map(location=center, zoom_start=6, tiles=None, control_scale=True)
        _add_base_tiles(m)
        _add_station_markers(m, df, name="Estaciones", show=True)
        folium.LayerControl().add_to(m)
        meta = {"date_requested": date_str, "date_used": "—"}
        return (m, meta) if return_meta else m

    day = pd.to_datetime(date_str).normalize()
    used_day, dsel = _pick_day_or_nearest(df, day) if use_nearest else (day, df[df["fecha"] == day])
    if dsel.empty:
        raise ValueError(f"No hay datos para la fecha {date_str}")

    lats, lons = make_grid(df, n=ngrid)

    vars_interp = ["temp_max", "temp_min", "hr_media", "viento", "rad_solar", "vpd", "altitud"]
    grids = {}
    for v in vars_interp:
        dv = dsel[["latitud", "longitud", v]].dropna()
        if dv.empty:
            raise ValueError(f"La variable '{v}' no tiene datos para {used_day.date()}.")
        grids[v] = idw_interpolate(dv, v, lats, lons)

    year = used_day.year
    doy = used_day.dayofyear
    doy_sin = np.sin(2 * np.pi * doy / 365.25)
    doy_cos = np.cos(2 * np.pi * doy / 365.25)

    Xgrid = _grid_features(lats, lons, grids, year=year, doy_sin=doy_sin, doy_cos=doy_cos, doy=doy)

    preds_etc = model_etc.predict(Xgrid).astype(float)
    preds_rain = np.clip(_proba_one_from_pipeline(model_rain, Xgrid).astype(float), 0.0, 1.0)

    center = [dsel["latitud"].mean(), dsel["longitud"].mean()]
    m = folium.Map(location=center, zoom_start=6, tiles=None, control_scale=True)
    _add_base_tiles(m)

    fecha_txt = used_day.strftime("%Y-%m-%d")
    pts_etc, _ = _to_heatmap_points_raw(Xgrid["latitud"].values, Xgrid["longitud"].values, preds_etc)
    pts_rain, _ = _to_heatmap_points_raw(Xgrid["latitud"].values, Xgrid["longitud"].values, preds_rain)

    HeatMap(pts_etc, name=f"ETc (mm) {fecha_txt}", radius=12, blur=20, max_zoom=7).add_to(m)
    HeatMap(pts_rain, name=f"Prob. Lluvia {fecha_txt}", radius=12, blur=20, max_zoom=7).add_to(m)

    _add_station_markers(m, df, name="Estaciones", show=True)

    geo_path = ROOT / "data" / "uruguay.geojson"
    if geo_path.exists():
        with open(geo_path, "r", encoding="utf-8") as f:
            gj = json.load(f)
        folium.GeoJson(
            gj,
            name="Límite Uruguay",
            style_function=lambda f: {"color": "#222", "weight": 1, "fillOpacity": 0},
        ).add_to(m)

    folium.LayerControl().add_to(m)
    meta = {"date_requested": pd.to_datetime(date_str).strftime("%Y-%m-%d"), "date_used": used_day.strftime("%Y-%m-%d")}
    return (m, meta) if return_meta else m


def _per_station_doy_medians(df: pd.DataFrame, vars_interp: list[str]) -> pd.DataFrame:
    """Medianas por estación y DOY para variables meteorológicas."""
    cols = ["id_estacion", "doy", "latitud", "longitud"] + vars_interp
    med = df[cols].groupby(["id_estacion", "doy"]).median(numeric_only=True).reset_index()
    return med


def _select_nearest_doy_block(med: pd.DataFrame, target_doy: int, window: int = 7) -> pd.DataFrame:
    """Devuelve bloque para DOY, o cercano en ventana ±window si no existe."""
    sel = med[med["doy"] == target_doy]
    if not sel.empty:
        return sel
    for k in range(1, window + 1):
        for d in ((target_doy - k - 1) % 365 + 1, (target_doy + k - 1) % 365 + 1):
            sel = med[med["doy"] == d]
            if not sel.empty:
                return sel
    return pd.DataFrame(columns=med.columns)


def projection_map(start_date: str, horizon_days: int = 7, ngrid: int = 40) -> folium.Map:
    """
    Proyección climatológica simple promediando el horizonte [start, start+h].
    """
    df = load_and_clean()
    model_etc, model_rain = _ensure_models()

    vars_interp = ["temp_max", "temp_min", "hr_media", "viento", "rad_solar", "vpd", "altitud"]
    med = _per_station_doy_medians(df, vars_interp)
    if med.empty:
        raise ValueError("No hay suficiente historial para calcular medianas por DOY.")

    lats, lons = make_grid(df, n=ngrid)
    acc_etc = np.zeros((len(lats), len(lons)), dtype=float)
    acc_rain = np.zeros_like(acc_etc)
    used_days = 0

    start = pd.to_datetime(start_date).normalize()
    for off in range(int(horizon_days)):
        day = start + pd.to_timedelta(off, unit="D")
        doy = day.dayofyear
        dsel = _select_nearest_doy_block(med, doy, window=7)
        if dsel.empty:
            continue

        grids = {}
        ok = True
        for v in vars_interp:
            dv = dsel[["latitud", "longitud", v]].dropna()
            if dv.empty:
                ok = False
                break
            grids[v] = idw_interpolate(dv, v, lats, lons)
        if not ok:
            continue

        doy_sin = np.sin(2 * np.pi * doy / 365.25)
        doy_cos = np.cos(2 * np.pi * doy / 365.25)
        Xgrid = _grid_features(lats, lons, grids, year=day.year, doy_sin=doy_sin, doy_cos=doy_cos, doy=doy)

        etc_preds = model_etc.predict(Xgrid).reshape(len(lats), len(lons))
        rain_preds = _proba_one_from_pipeline(model_rain, Xgrid).reshape(len(lats), len(lons))

        acc_etc += etc_preds
        acc_rain += rain_preds
        used_days += 1

    if used_days == 0:
        raise ValueError("No se pudo generar la proyección: faltan medianas por DOY en el horizonte.")

    mean_etc = acc_etc / used_days
    mean_rain = np.clip(acc_rain / used_days, 0.0, 1.0)

    center = [df["latitud"].mean(), df["longitud"].mean()]
    m = folium.Map(location=center, zoom_start=6, tiles=None, control_scale=True)
    _add_base_tiles(m)

    lats_mesh, lons_mesh = np.meshgrid(lats, lons, indexing="ij")
    pts_etc, _ = _to_heatmap_points_raw(lats_mesh.ravel(), lons_mesh.ravel(), mean_etc.ravel())
    pts_rain, _ = _to_heatmap_points_raw(lats_mesh.ravel(), lons_mesh.ravel(), mean_rain.ravel())

    HeatMap(pts_etc, name=f"ETc media horizonte {horizon_days}d", radius=15, blur=25, max_zoom=7).add_to(m)
    HeatMap(pts_rain, name=f"P(lluvia) media horizonte {horizon_days}d", radius=15, blur=25, max_zoom=7).add_to(m)

    _add_station_markers(m, df, name="Estaciones", show=True)

    geo_path = ROOT / "data" / "uruguay.geojson"
    if geo_path.exists():
        with open(geo_path, "r", encoding="utf-8") as f:
            gj = json.load(f)
        folium.GeoJson(
            gj,
            name="Límite Uruguay",
            style_function=lambda f: {"color": "#222", "weight": 1, "fillOpacity": 0},
        ).add_to(m)

    folium.LayerControl().add_to(m)
    return m

# -------------------- utilidades “punto” --------------------

def _predict_from_fields(x: dict, model_etc, model_rain, feats: list[str]) -> tuple[float, float]:
    Xrow = pd.DataFrame([{k: x.get(k, 0.0) for k in feats}], columns=feats)
    etc = float(model_etc.predict(Xrow)[0])
    pr = float(_proba_one_from_pipeline(model_rain, Xrow)[0])
    pr = float(np.clip(pr, 1e-3, 1 - 1e-3))
    return etc, pr


def point_forecast(lat: float, lon: float, date_str: str, method: str = "auto") -> dict:
    """
    Predice ETc y P(lluvia) en un punto (lat, lon) y fecha.
    method: "auto" | "exact" | "nearest" | "climatology"
    """
    df = load_and_clean()
    model_etc, model_rain = _ensure_models()
    feats = _expected_features()

    day = pd.to_datetime(date_str).normalize()
    dmin, dmax = df["fecha"].min(), df["fecha"].max()
    vars_interp = ["temp_max", "temp_min", "hr_media", "viento", "rad_solar", "vpd", "altitud"]

    def _from_daily(dsel: pd.DataFrame, used_day: pd.Timestamp):
        def idw_one(var):
            dv = dsel[["latitud", "longitud", var]].dropna()
            if dv.empty:
                raise ValueError(f"La variable '{var}' no tiene datos para {used_day.date()}.")
            return float(idw_interpolate(dv, var, np.array([lat]), np.array([lon]))[0, 0])

        doy = used_day.dayofyear
        x = {
            "latitud": float(lat),
            "longitud": float(lon),
            "altitud": idw_one("altitud"),
            "temp_max": idw_one("temp_max"),
            "temp_min": idw_one("temp_min"),
            "hr_media": idw_one("hr_media"),
            "viento": idw_one("viento"),
            "rad_solar": idw_one("rad_solar"),
            "vpd": idw_one("vpd"),
            "doy_sin": float(np.sin(2 * np.pi * doy / 365.25)),
            "doy_cos": float(np.cos(2 * np.pi * doy / 365.25)),
            "year": int(used_day.year),
        }
        if ("daylength" in feats) or ("ra" in feats):
            dl, ra = _astro_features(lat, doy, used_day.year)
            if "daylength" in feats:
                x["daylength"] = float(dl)
            if "ra" in feats:
                x["ra"] = float(ra)

        etc, pr = _predict_from_fields(x, model_etc, model_rain, feats)
        return etc, pr, used_day.strftime("%Y-%m-%d"), "observed_day"

    def _from_climatology(target_day: pd.Timestamp):
        med = _per_station_doy_medians(df, vars_interp)
        doy = target_day.dayofyear
        dsel = _select_nearest_doy_block(med, doy, window=7)
        if dsel.empty:
            raise ValueError("No hay suficientes medianas por DOY para la climatología.")

        def idw_one(var):
            dv = dsel[["latitud", "longitud", var]].dropna()
            return float(idw_interpolate(dv, var, np.array([lat]), np.array([lon]))[0, 0])

        x = {
            "latitud": float(lat),
            "longitud": float(lon),
            "altitud": idw_one("altitud"),
            "temp_max": idw_one("temp_max"),
            "temp_min": idw_one("temp_min"),
            "hr_media": idw_one("hr_media"),
            "viento": idw_one("viento"),
            "rad_solar": idw_one("rad_solar"),
            "vpd": idw_one("vpd"),
            "doy_sin": float(np.sin(2 * np.pi * doy / 365.25)),
            "doy_cos": float(np.cos(2 * np.pi * doy / 365.25)),
            "year": int(target_day.year),
        }
        if ("daylength" in feats) or ("ra" in feats):
            dl, ra = _astro_features(lat, doy, target_day.year)
            if "daylength" in feats:
                x["daylength"] = float(dl)
            if "ra" in feats:
                x["ra"] = float(ra)

        etc, pr = _predict_from_fields(x, model_etc, model_rain, feats)
        return etc, pr, f"DOY {doy} (climatología)", "climatology_doy"

    dsel_exact = df[df["fecha"] == day]
    if method == "exact":
        if dsel_exact.empty:
            raise ValueError(f"No hay datos exactos para {date_str}.")
        etc, pr, used, src = _from_daily(dsel_exact, day)
    elif method == "nearest":
        used_day, dsel = _pick_day_or_nearest(df, day)
        etc, pr, used, src = _from_daily(dsel, used_day)
    elif method == "climatology":
        etc, pr, used, src = _from_climatology(day)
    else:  # auto
        if (day >= dmin) and (day <= dmax) and not dsel_exact.empty:
            etc, pr, used, src = _from_daily(dsel_exact, day)
        else:
            etc, pr, used, src = _from_climatology(day)

    return {
        "lat": float(lat),
        "lon": float(lon),
        "date_requested": day.strftime("%Y-%m-%d"),
        "date_used": used,
        "source": src,
        "ETc_mm": etc,
        "Prob_lluvia": pr,
    }


# añade esto en src/visualizer.py si te falta
def monthly_series_point(lat: float, lon: float, year: int, month: int, k_window: int = 7):
    """
    Serie diaria (climatología DOY + RF) en un punto (lat, lon) para un (year, month).
    Devuelve DataFrame con columnas: ['fecha', 'etc_mm_d', 'rain_prob'].
    """
    import numpy as np
    import pandas as pd

    df = load_and_clean()
    model_etc, model_rain = _ensure_models()
    feats = _expected_features()

    vars_interp = ['temp_max','temp_min','hr_media','viento','rad_solar','vpd','altitud']
    med = _per_station_doy_medians(df, vars_interp)
    if med.empty:
        return pd.DataFrame(columns=["fecha","etc_mm_d","rain_prob"])

    start = pd.Timestamp(year=year, month=month, day=1)
    end = start + pd.offsets.MonthEnd(1)
    days = pd.date_range(start, end, freq='D')

    rows = []
    for day in days:
        doy = int(day.dayofyear)
        dsel = _select_nearest_doy_block(med, doy, window=int(k_window))
        if dsel.empty:
            continue

        def idw_one(var):
            dv = dsel[['latitud','longitud', var]].dropna()
            if dv.empty:
                return np.nan
            return float(idw_interpolate(dv, var, np.array([lat]), np.array([lon]))[0,0])

        x = {
            'latitud':  float(lat),
            'longitud': float(lon),
            'altitud':  idw_one('altitud'),
            'temp_max': idw_one('temp_max'),
            'temp_min': idw_one('temp_min'),
            'hr_media': idw_one('hr_media'),
            'viento':   idw_one('viento'),
            'rad_solar':idw_one('rad_solar'),
            'vpd':      idw_one('vpd'),
            'doy_sin':  float(np.sin(2*np.pi*doy/365.25)),
            'doy_cos':  float(np.cos(2*np.pi*doy/365.25)),
            'year':     int(day.year),
        }
        if ('daylength' in feats) or ('ra' in feats):
            dl, ra = _astro_features(lat, doy, day.year)
            if 'daylength' in feats: x['daylength'] = float(dl)
            if 'ra' in feats:        x['ra'] = float(ra)

        row = {k: x.get(k, 0.0) for k in feats}
        Xrow = pd.DataFrame([row], columns=feats)

        etc = float(model_etc.predict(Xrow)[0])
        pr  = float(_proba_one_from_pipeline(model_rain, Xrow)[0])
        pr  = float(np.clip(pr, 0.0, 1.0))

        rows.append({"fecha": day.normalize(), "etc_mm_d": etc, "rain_prob": pr})

    return pd.DataFrame(rows, columns=["fecha","etc_mm_d","rain_prob"])



def monthly_climatology_point(lat: float, lon: float, year: int, month: int, k_window: int = 7) -> dict:
    """Resumen mensual climatológico en (lat,lon)."""
    df = load_and_clean()
    model_etc, model_rain = _ensure_models()
    feats = _expected_features()

    vars_interp = ["temp_max", "temp_min", "hr_media", "viento", "rad_solar", "vpd", "altitud"]
    med = _per_station_doy_medians(df, vars_interp)
    if med.empty:
        raise ValueError("No hay suficiente historial para calcular medianas por DOY.")

    start = pd.Timestamp(year=year, month=month, day=1)
    end = start + pd.offsets.MonthEnd(1)
    days = pd.date_range(start, end, freq="D")

    etc_values, rain_probs = [], []
    used = 0

    for day in days:
        doy = int(day.dayofyear)
        dsel = _select_nearest_doy_block(med, doy, window=int(k_window))
        if dsel.empty:
            continue

        def idw_one(var):
            dv = dsel[["latitud", "longitud", var]].dropna()
            return float(idw_interpolate(dv, var, np.array([lat]), np.array([lon]))[0, 0])

        x = {
            "latitud": float(lat),
            "longitud": float(lon),
            "altitud": idw_one("altitud"),
            "temp_max": idw_one("temp_max"),
            "temp_min": idw_one("temp_min"),
            "hr_media": idw_one("hr_media"),
            "viento": idw_one("viento"),
            "rad_solar": idw_one("rad_solar"),
            "vpd": idw_one("vpd"),
            "doy_sin": float(np.sin(2 * np.pi * doy / 365.25)),
            "doy_cos": float(np.cos(2 * np.pi * doy / 365.25)),
            "year": int(day.year),
        }
        if ("daylength" in feats) or ("ra" in feats):
            dl, ra = _astro_features(lat, doy, day.year)
            if "daylength" in feats:
                x["daylength"] = float(dl)
            if "ra" in feats:
                x["ra"] = float(ra)

        row = {k: x.get(k, 0.0) for k in feats}
        Xrow = pd.DataFrame([row], columns=feats)
        etc = float(model_etc.predict(Xrow)[0])
        pr = float(_proba_one_from_pipeline(model_rain, Xrow)[0])

        etc_values.append(etc)
        rain_probs.append(np.clip(pr, 0, 1))
        used += 1

    etc_arr = np.asarray(etc_values, dtype=float)
    pr_arr = np.asarray(rain_probs, dtype=float)

    return {
        "lat": float(lat),
        "lon": float(lon),
        "year": int(year),
        "month": int(month),
        "etc_sum_mm": float(etc_arr.sum()),
        "etc_mean_mm_d": float(etc_arr.mean()) if used else np.nan,
        "rain_prob_mean": float(pr_arr.mean()) if used else np.nan,
        "exp_rainy_days": float(pr_arr.sum()),
        "days_used": int(used),
        "note": "Climatología mensual a partir de medianas DOY + RF.",
    }


# ---- prueba local opcional ----
if __name__ == "__main__":
    m = historical_map(kind="etc_mean", mode="annual")
    m.save("test_hist.html")
