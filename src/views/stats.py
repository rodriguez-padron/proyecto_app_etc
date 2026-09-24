# src/views/stats.py
import io
import json
import joblib
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr, spearmanr

# smoothing opcional
try:
    from scipy.signal import savgol_filter

    _HAS_SAVGOL = True
except Exception:
    _HAS_SAVGOL = False

# labels & helpers UI
from src.ui.labels import (
    friendly_var, var_label, var_unit, to_internal, relabel_df, VAR_META, MESES
)
# Importar _historical_avg_mensual y add_month_labels desde aggregations
from src.analysis.aggregations import _historical_avg_mensual, add_month_labels

# --- NUEVO: imports para benchmark y RF ---
MODELS_DIR = Path("models")


def _expected_features_from_report() -> list[str]:
    """
    Lee las características esperadas por el modelo RF de ETc del report.json.
    Retorna una lista de features o un fallback clásico.
    """
    rep = MODELS_DIR / "report.json"
    if rep.exists():
        try:
            j = json.loads(rep.read_text(encoding="utf-8"))
            feats = j.get("ETC_RF", {}).get("features", None)
            if isinstance(feats, list) and feats:
                return feats
        except Exception:
            pass
    # fallback "clásico" si no hay reporte o falla
    return [
        "latitud", "longitud", "altitud",
        "temp_max", "temp_min", "hr_media", "viento", "rad_solar", "vpd",
        "doy_sin", "doy_cos", "year", "daylength", "ra"
    ]


def _astro_daylength_ra_vec(latitudes: pd.Series, doy: pd.Series, years: pd.Series):
    """
    Calcula la duración del día (daylength) y la radiación extraterrestre (Ra)
    vectorialmente para un DataFrame.
    """
    phi = np.deg2rad(latitudes.astype(float))
    delta = 0.409 * np.sin(2 * np.pi * doy.astype(float) / 365.25 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0))
    daylength = (24 / np.pi) * ws
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy.astype(float) / 365.0)
    Gsc = 0.0820
    ra = (24 * 60 / np.pi) * Gsc * dr * (ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws))
    return daylength.astype(float), ra.astype(float)


def _build_X_for_rf(df_slice: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """
    Crea el DataFrame de características (X) para el modelo RF,
    respetando el orden de features del modelo y calculando las derivadas necesarias.
    """
    d = df_slice.copy()
    d["doy"] = d["fecha"].dt.dayofyear
    d["year"] = d["fecha"].dt.year
    d["doy_sin"] = np.sin(2 * np.pi * d["doy"] / 365.25)
    d["doy_cos"] = np.cos(2 * np.pi * d["doy"] / 365.25)

    if ("daylength" in feats) or ("ra" in feats):
        dl, ra = _astro_daylength_ra_vec(d["latitud"], d["doy"], d["year"])
        d["daylength"] = dl
        d["ra"] = ra

    X = pd.DataFrame()
    for c in feats:
        if c in d.columns:
            X[c] = d[c]
        else:
            X[c] = 0.0  # "dummy" seguro para no romper el pipeline
    return X[feats]


def _rf_predict_etc(df_scope: pd.DataFrame) -> pd.Series | None:
    """
    Devuelve la predicción RF de ETc alineada al índice de df_scope.
    Si no hay modelo o falla la predicción, retorna None.
    """
    pkl = MODELS_DIR / "modelo_etc.pkl"
    if not pkl.exists():
        return None
    try:
        model = joblib.load(pkl)
        feats = _expected_features_from_report()
        # Columnas "reales" que, si faltan, invalida la fila para la predicción
        real_needed = [c for c in feats if c not in {"doy_sin", "doy_cos", "year", "daylength", "ra"}]
        X = _build_X_for_rf(df_scope, feats)
        mask = ~X[real_needed].isna().any(axis=1)
        yhat = pd.Series(np.nan, index=df_scope.index, dtype=float)
        if mask.any():
            yhat.loc[mask] = model.predict(X.loc[mask])
        return yhat
    except Exception:
        return None


def _metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    """
    Calcula métricas de rendimiento (RMSE, MAE, Bias, R2) entre series.
    """
    mask = y_true.notna() & y_pred.notna()
    if mask.sum() < 3:  # Se necesitan al menos 3 puntos para un cálculo significativo
        return {"rmse": np.nan, "mae": np.nan, "bias": np.nan, "r2": np.nan, "n": int(mask.sum())}
    yt, yp = y_true[mask].astype(float), y_pred[mask].astype(float)
    return {
        "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
        "mae": float(mean_absolute_error(yt, yp)),
        "bias": float((yp - yt).mean()),
        "r2": float(r2_score(yt, yp)),
        "n": int(mask.sum())
    }


# =========================
# Utils
# =========================
def _smooth(y: np.ndarray, how: str) -> np.ndarray:
    if how == "ninguno":
        return y
    if how.startswith("media"):
        w = 5 if "5" in how else 3
        return pd.Series(y).rolling(w, center=True, min_periods=1).mean().to_numpy()
    if how == "savgol" and _HAS_SAVGOL:
        w = 7 if len(y) >= 7 else (len(y) // 2 * 2 + 1)
        return savgol_filter(y, window_length=max(3, w), polyorder=2, mode="interp")
    return y


@st.cache_data(show_spinner=False, ttl=600)
def _prep(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["anio"] = d["fecha"].dt.year
    d["mes"] = d["fecha"].dt.month

    # temp media si no existe
    if "temp_med" not in d.columns and {"temp_max", "temp_min"}.issubset(d.columns):
        d["temp_med"] = (d["temp_max"] + d["temp_min"]) / 2.0

    # lluvia_bin garantizada
    if "lluvia_bin" not in d.columns:
        d["lluvia_bin"] = (d.get("precip", 0).fillna(0) > 0).astype("int8")
    else:
        d["lluvia_bin"] = d["lluvia_bin"].fillna(0).astype("int8")

    return d


def _numeric_candidates(df: pd.DataFrame) -> List[str]:
    """
    Retorna una lista de columnas numéricas candidatas para análisis estadístico
    en la sección de Estadísticos, enfocándose exclusivamente en variables directas de la BD
    y derivadas muy básicas y fundamentales.
    """
    # Definir explícitamente las variables que queremos INCLUIR para las estadísticas descriptivas.
    # Estas son las variables de la base de datos original (según tu schema)
    # y las derivadas básicas como 'temp_med' y 'lluvia_bin'.
    desired_core_variables = [
        "etc_penman", "evap_piche", "evap_tanque",
        "temp_max", "temp_min", "temp_med", "hr_media",
        "viento", "rad_solar", "precip", "lluvia_bin"
    ]

    # Filtrar esta lista para incluir solo las columnas que realmente existen en el DataFrame
    final_candidates = [c for c in desired_core_variables if c in df.columns]

    # Asegurar unicidad
    final_candidates = list(dict.fromkeys(final_candidates))

    return final_candidates


def _mensual_stats(df_anio: pd.DataFrame, col: str) -> pd.DataFrame:
    out = (df_anio.groupby("mes")[col]
           .agg(promedio="mean", minimo="min", maximo="max")
           .reset_index())
    # CORRECCIÓN: NO mapear 'mes' a etiquetas aquí. Mantener como int.
    # out["mes"] = out["mes"].map(lambda i: MESES[i - 1])
    return out


def _add_desvio_cv(df_mes: pd.DataFrame) -> pd.DataFrame:
    df2 = df_mes.copy()
    if 'promedio' in df2.columns:
        sd = df2["promedio"].std(ddof=1)
        mu = df2["promedio"].mean()
        df2["desvio"] = sd
        df2["CV_%"] = (sd / mu * 100) if mu else np.nan
    else:
        df2["desvio"] = np.nan
        df2["CV_%"] = np.nan
    return df2.round({"promedio": 2, "minimo": 2, "maximo": 2, "desvio": 2, "CV_%": 1})


@st.cache_data(show_spinner=False, ttl=600)
def _corr_matrix(df: pd.DataFrame, cols: List[str], method: str = "pearson") -> pd.DataFrame:
    # quitar columnas sin varianza
    cols = [c for c in cols if c in df.columns and df[c].std(skipna=True) > 0]
    if len(cols) < 2:
        return pd.DataFrame()
    return df[cols].corr(method=method)


def _pair_r_p(x: pd.Series, y: pd.Series, method: str = "pearson"):
    x = x.astype(float);
    y = y.astype(float)
    mask = x.replace([np.inf, -np.inf], np.nan).notna() & y.replace([np.inf, -np.inf], np.nan).notna()
    x, y = x[mask], y[mask]
    if len(x) < 3:
        return np.nan, np.nan
    if method == "spearman":
        r, p = spearmanr(x, y)
    else:
        r, p = pearsonr(x, y)
    return float(r), float(p)


def _r_table(df: pd.DataFrame, feats: List[str], target: str, method: str = "pearson") -> pd.DataFrame:
    rows = []
    if target not in df.columns:
        return pd.DataFrame()
    for c in feats:
        if c not in df.columns:
            continue
        try:
            r, p = _pair_r_p(df[c], df[target], method=method)
        except Exception:
            r, p = np.nan, np.nan
        rows.append({
            "Variable": var_label(c),
            "r": r,
            "p-value": p,
            "Significativa": "Sí (p<0.05)" if pd.notna(p) and p < 0.05 else "No"
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["abs_r"] = out["r"].abs()
        out = out.sort_values("abs_r", ascending=False).drop(columns=["abs_r"])
    return out


@st.cache_data(show_spinner=False, ttl=600)
def _monthly_corr_history(df_est: pd.DataFrame, feat: str, target: str, method: str = "pearson") -> pd.DataFrame:
    """
    Correlación por mes (1..12) usando toda la historia de la estación.
    Devuelve columnas: mes(nombre), r, n.
    """
    recs = []
    for m in range(1, 13):
        dsel = df_est[df_est["mes"] == m]
        if feat in dsel.columns and target in dsel.columns and len(dsel) >= 3:
            r, p = _pair_r_p(dsel[feat], dsel[target], method=method)
            n = dsel[[feat, target]].dropna().shape[0]
        else:
            r, p, n = np.nan, np.nan, 0
        recs.append({"mes": MESES[m - 1], "r": r, "n": int(n)})
    return pd.DataFrame(recs)


# =========================
# View
# =========================
def render(df: pd.DataFrame):
    st.header("📊 Estadísticos")

    d = _prep(df)

    estaciones = sorted(d["id_estacion"].dropna().unique().tolist())
    if not estaciones:
        st.warning("No hay estaciones disponibles.")
        return

    c1, c2 = st.columns([2, 1])
    estacion = c1.selectbox("Estación", estaciones)
    anios = sorted(d.loc[d["id_estacion"] == estacion, "anio"].unique().tolist())
    anio = c2.selectbox("Año", anios)

    # contexto para limpiar tabla calculada si cambian filtros
    ctx = (estacion, anio)
    if st.session_state.get("stats_ctx") != ctx:
        st.session_state.pop("stats_table", None)
    st.session_state["stats_ctx"] = ctx

    sub = d[(d["id_estacion"] == estacion) & (d["anio"] == anio)].copy()
    hist_est = d[d["id_estacion"] == estacion].copy()  # toda la historia de esa estación

    if sub.empty:
        st.info("Sin datos para esa combinación.")
        return

    st.caption(f"**{estacion}** • Año: {anio}")

    # ========== Serie mensual ==========
    numeric_cols_for_summary = _numeric_candidates(sub)
    if not numeric_cols_for_summary:
        st.info("No hay variables numéricas adecuadas para el resumen mensual en esta selección.")
        return

    var_label_sel = st.selectbox(
        "Variable para resumen mensual",
        [var_label(c) for c in numeric_cols_for_summary],
        index=0
    )
    var = to_internal(var_label_sel)

    smooth_opt = st.selectbox("Suavizado (serie mensual)",
                              ["ninguno", "media(3)", "media(5)"] + (["savgol"] if _HAS_SAVGOL else []), index=0)

    df_mes = _mensual_stats(sub, var)
    df_hist_avg = _historical_avg_mensual(hist_est, var)
    # _historical_avg_mensual ahora devuelve 'mes' como int.

    st.subheader("Serie mensual")
    fig, ax = plt.subplots(figsize=(10, 4))

    # actual (con smoothing)
    y_smooth = _smooth(df_mes["promedio"].to_numpy(dtype=float), smooth_opt)
    # CORRECCIÓN: Usar 'mes' (int) para el eje x, y mapear etiquetas en el eje
    ax.plot(df_mes["mes"], y_smooth, marker="o", lw=2, label=f"Promedio {anio}")
    ax.fill_between(df_mes["mes"], df_mes["minimo"], df_mes["maximo"], alpha=0.15, label="Rango anual")

    # histórico
    # CORRECCIÓN: Usar 'mes' (int) para el eje x, y mapear etiquetas en el eje
    ax.plot(df_hist_avg["mes"], df_hist_avg["promedio_historico"], lw=2, linestyle="--", color="gray",
            label="Promedio histórico")

    ax.set_ylabel(var_unit(var))
    ax.grid(alpha=0.2, linestyle="--")
    ax.set_title(f"Serie de {var_label(var)} — {estacion}")
    ax.legend(loc="best")

    # CORRECCIÓN: Setear las etiquetas del eje X después de graficar
    ax.set_xticks(np.arange(1, 13))
    ax.set_xticklabels(MESES)
    st.pyplot(fig, use_container_width=True)

    # ========== Resumen mensual (tabla) ==========
    st.subheader("Resumen mensual")

    # días con lluvia y días secos (del año actual)
    tmp = sub.assign(mes=sub["fecha"].dt.month)  # 'mes' es int aquí
    lluvia_mes = (tmp.groupby("mes")["lluvia_bin"]
                  .agg(dias_lluvia="sum", dias_total="count")
                  .reset_index())
    lluvia_mes["dias_secos"] = lluvia_mes["dias_total"] - lluvia_mes["dias_lluvia"]
    # CORRECCIÓN: NO mapear 'mes' a etiquetas aquí. Mantener como int.
    # lluvia_mes["mes"] = lluvia_mes["mes"].map(lambda i: MESES[i - 1])

    # Todos los DataFrames ('df_mes', 'df_hist_avg', 'lluvia_mes') ahora tienen 'mes' como int.
    df_combined = df_mes.merge(df_hist_avg, on="mes", how="left")
    df_combined = df_combined.merge(lluvia_mes[["mes", "dias_lluvia", "dias_secos"]], on="mes", how="left")

    # CORRECCIÓN: Añadir las etiquetas de mes DESPUÉS de todas las fusiones
    df_combined = add_month_labels(df_combined)

    # dif % vs histórico (seguro)
    df_combined["Dif. vs Histórico (%)"] = df_combined.apply(
        lambda row: (row["promedio"] - row["promedio_historico"]) / row["promedio_historico"] * 100
        if pd.notna(row["promedio_historico"]) and row["promedio_historico"] != 0 else np.nan,
        axis=1
    ).round(1)

    # botón CV anual
    if st.button("🧮 Calcular Desvío y CV (anual sobre promedios mensuales)"):
        st.session_state["stats_table"] = _add_desvio_cv(df_combined)

    tbl = st.session_state.get("stats_table", df_combined.round(2))
    # CORRECCIÓN: Mostrar 'mes_lbl' en lugar de 'mes' en la tabla
    st.dataframe(relabel_df(tbl.drop(columns=['mes'])).rename(columns={'mes_lbl': 'Mes'}), use_container_width=True)

    with st.expander("📥 Descargar resumen (CSV)"):
        st.download_button(
            "Descargar",
            # CORRECCIÓN: Asegurarse de que el CSV de descarga también use las etiquetas
            df_combined.drop(columns=['mes']).rename(columns={'mes_lbl': 'Mes'}).to_csv(index=False).encode("utf-8"),
            file_name=f"resumen_mensual_{estacion}_{anio}_{var}.csv",
            mime="text/csv"
        )

    with st.expander("Opcional: Desvío/CV intrames (sobre diarios)"):
        if st.button("Calcular intrames"):
            intrames = (tmp.groupby("mes")[var]
                        .agg(desvio_diario="std", promedio_diario="mean")
                        .reset_index())
            intrames["CV_%_intrames"] = intrames["desvio_diario"] / intrames["promedio_diario"] * 100
            # CORRECCIÓN: Añadir etiquetas después del cálculo
            intrames = add_month_labels(intrames)
            st.dataframe(relabel_df(intrames.drop(columns=['mes'])).rename(columns={'mes_lbl': 'Mes'}).round(2),
                         use_container_width=True)

    st.markdown("---")

    # ========== Correlación (año seleccionado) ==========
    st.subheader("Correlación (año seleccionado)")

    corr_cols = [c for c in _numeric_candidates(sub) if sub[c].std(skipna=True) > 0]
    if len(corr_cols) < 2:
        st.info("No hay suficientes variables numéricas con variabilidad para correlación en esta estación/año.")
        return

    method = st.radio("Método", ["pearson", "spearman"], horizontal=True, index=0)

    # target
    default_target = "etc_penman" if "etc_penman" in corr_cols else corr_cols[0]
    target_label = st.selectbox(
        "Variable objetivo (target)",
        [var_label(c) for c in corr_cols],
        index=[var_label(c) for c in corr_cols].index(var_label(default_target))
    )
    target = to_internal(target_label)

    feats = [c for c in corr_cols if c != target]

    st.subheader("Matriz de correlación")
    cm = _corr_matrix(sub, corr_cols, method=method)
    cm_disp = cm.copy()
    cm_disp.index = [var_label(c) for c in cm_disp.index]
    cm_disp.columns = [var_label(c) for c in cm_disp.columns]
    figc, axc = plt.subplots(figsize=(9, 7))
    sns.heatmap(cm_disp, annot=True, fmt=".2f", cmap="cividis", ax=axc, cbar_kws={"label": f"r ({method})"},
                annot_kws={"size": 8})
    axc.set_title(f"Matriz de correlación — {estacion} ({anio})")
    st.pyplot(figc, use_container_width=True)

    buf_mat = io.BytesIO()
    figc.savefig(buf_mat, format="png", bbox_inches="tight")
    buf_mat.seek(0)
    st.download_button(
        "📥 Descargar Matriz (PNG)",
        data=buf_mat,
        file_name=f"matriz_correlacion_{estacion}_{anio}_{method}.png",
        mime="image/png"
    )

    st.caption(f"Correlación frente a **{var_label(target)}**")
    tbl_corr = _r_table(sub, feats, target, method=method)
    st.dataframe(relabel_df(tbl_corr.round(3)), use_container_width=True)

    with st.expander("📥 Descargar tabla r/p (CSV)"):
        st.download_button(
            "Descargar",
            tbl_corr.to_csv(index=False).encode("utf-8"),
            file_name=f"corr_{method}_{estacion}_{target}_{anio}.csv",
            mime="text/csv"
        )

    # Dispersión
    if feats:
        st.subheader("Gráfico de dispersión")
        feat_label = st.selectbox("Dispersión contra", [var_label(c) for c in feats], index=0)
        feat = to_internal(feat_label)

        x = sub[feat].astype(float)
        y = sub[target].astype(float)
        mask = x.notna() & y.notna()
        x_f, y_f = x[mask], y[mask]

        fig2, ax2 = plt.subplots(figsize=(8, 4))
        sns.scatterplot(x=x_f, y=y_f, s=18, alpha=0.6, ax=ax2)

        if len(x_f) > 2:
            coef = np.polyfit(x_f, y_f, 1)
            xs = np.linspace(x_f.min(), x_f.max(), 100)
            ys_pred = coef[0] * xs + coef[1]
            ax2.plot(xs, ys_pred, lw=2, color="darkorange", label="Ajuste lineal")
            r2 = r2_score(y_f, coef[0] * x_f + coef[1])
            ax2.set_title(f"{var_label(target)} vs {var_label(feat)} ($R^2$={r2:.2f})")
            ax2.legend(loc="best")
        else:
            ax2.set_title(f"{var_label(target)} vs {var_label(feat)}")

        ax2.set_xlabel(var_label(feat))
        ax2.set_ylabel(var_label(target))
        ax2.grid(alpha=0.2, linestyle="--")
        st.pyplot(fig2, use_container_width=True)

        buf_disp = io.BytesIO()
        fig2.savefig(buf_disp, format="png", bbox_inches="tight")
        buf_disp.seek(0)
        st.download_button(
            "📥 Descargar Dispersión (PNG)",
            data=buf_disp,
            file_name=f"disp_{estacion}_{target}_vs_{feat}_{anio}.png",
            mime="image/png"
        )

    st.markdown("---")

    # ========== Correlación histórica mensual (toda la serie) ==========
    st.subheader("Correlación histórica mensual (toda la serie)")
    st.caption("Correlación por mes usando toda la historia de la estación seleccionada.")

    # Reutilizamos target y permitimos elegir la feature
    if feats:
        feat_hist_label = st.selectbox("Variable explicativa", [var_label(c) for c in feats], index=0, key="feat_hist")
        feat_hist = to_internal(feat_hist_label)
        smooth_hist = st.selectbox("Suavizado (correlación histórica mensual)",
                                   ["ninguno", "media(3)", "media(5)"] + (["savgol"] if _HAS_SAVGOL else []), index=0,
                                   key="smooth_hist")

        r_month = _monthly_corr_history(hist_est, feat_hist, target, method=method)
        figh, axh = plt.subplots(figsize=(10, 3.8))
        y_hist = r_month["r"].to_numpy(dtype=float)
        y_hist = _smooth(y_hist, smooth_hist)

        axh.axhline(0, color="gray", lw=1)
        axh.plot(r_month["mes"], y_hist, marker="o", lw=2,
                 label=f"r({method}) {var_label(feat_hist)}→{var_label(target)}")
        axh.set_ylabel(f"r ({method})")
        axh.grid(alpha=0.2, linestyle="--")
        axh.legend(loc="best")
        st.pyplot(figh, use_container_width=True)

        with st.expander("📥 Descargar correlación mensual (CSV)"):
            st.download_button(
                "Descargar",
                r_month.to_csv(index=False).encode("utf-8"),
                file_name=f"corr_mensual_{method}_{estacion}_{feat_hist}_{target}.csv",
                mime="text/csv"
            )
    else:
        st.info("No hay variables explicativas disponibles para correlación histórica mensual.")

    # ==========================================================
    # VALIDEZ DE ETo (comparativo de métodos)
    # ==========================================================
    st.markdown("---")
    st.subheader("Validez de ETo (comparativo de métodos)")

    # Alcance: año vs toda la historia (misma estación)
    scope = st.radio("Ámbito", ["Año seleccionado", "Toda la historia de la estación"], horizontal=True,
                     key="benchmark_scope")
    base = sub if scope == "Año seleccionado" else hist_est

    # Detectar columna Thornthwaite disponible
    # Aseguramos que la columna sea 'ETP_mm_d' como se genera en water_balance.py
    th_candidates = ["ETP_mm_d", "etp_thornthwaite", "eto_thornthwaite", "thornthwaite", "etp_th"]
    th_col = next((c for c in th_candidates if c in base.columns), None)

    have_penman = "etc_penman" in base.columns
    have_th = th_col is not None
    y_rf = _rf_predict_etc(base)  # puede ser None si no hay modelo

    # Pares comparables según disponibilidad
    options = []
    if have_penman and have_th:
        options.append(("Penman (obs) vs Thornthwaite", "pen_th"))
    if have_penman and (y_rf is not None):
        options.append(("RF (pred) vs Penman (obs)", "rf_pen"))
    if have_th and (y_rf is not None):
        options.append(("RF (pred) vs Thornthwaite", "rf_th"))

    if not options:
        st.info(
            "No hay suficientes series para comparar (necesitas Penman y/o Thornthwaite y/o un modelo RF entrenado).")
        return

    label_choice = st.selectbox("Par de métodos", [lbl for (lbl, _) in options], key="benchmark_pair_select")
    code = dict(options)[label_choice]

    agg_mode = st.radio("Resolución", ["Diaria", "Mensual"], horizontal=True, key="benchmark_resolution")
    agg_fun = "mean"  # Default para mensual
    if agg_mode == "Mensual":
        agg_fun_str = st.selectbox("Agregación mensual", ["mean", "sum"], index=1, key="benchmark_agg_fun_select")
        agg_fun = agg_fun_str  # Actualiza agg_fun para usar en el método

    # Construir pares y métricas
    def pair_series(df_scope: pd.DataFrame):
        s_pen = df_scope["etc_penman"] if have_penman else None
        s_th_series = df_scope[th_col] if have_th else None  # Usar el nombre de columna detectado
        s_rf = y_rf

        if agg_mode == "Mensual":
            # Asegurarse de que 'fecha' exista para agrupar
            if 'fecha' not in df_scope.columns:
                return None, None, None  # Fallback si no hay fecha

            def _agg_monthly(s: pd.Series | None, original_df: pd.DataFrame, series_name: str):
                if s is None or s.empty: return None

                # Para series que ya son parte del df_scope (como etc_penman o ETP_mm_d)
                if series_name in original_df.columns:
                    grouped = \
                        original_df.assign(mes_period=original_df["fecha"].dt.to_period("M")).groupby("mes_period")[
                            series_name]
                else:  # Para series generadas externamente como y_rf
                    tmp_df = pd.DataFrame({"fecha": original_df["fecha"], "value": s.values}, index=original_df.index)
                    grouped = tmp_df.assign(mes_period=tmp_df["fecha"].dt.to_period("M")).groupby("mes_period")["value"]

                return getattr(grouped, agg_fun)().astype(float)  # Usar agg_fun ('mean' o 'sum')

            pen_m = _agg_monthly(s_pen, df_scope, "etc_penman")
            th_m = _agg_monthly(s_th_series, df_scope, th_col if th_col else "")  # Pasa el nombre de columna real
            rf_m = _agg_monthly(s_rf, df_scope, "RF_pred")  # Nombre dummy para la serie RF
            return pen_m, th_m, rf_m
        else:  # Diaria
            return s_pen, s_th_series, s_rf

    pen, th, rf = pair_series(base)

    y_true_series = None
    y_pred_series = None

    if code == "pen_th":
        y_true_series, y_pred_series = pen, th
    elif code == "rf_pen":
        y_true_series, y_pred_series = pen, rf
    else:  # rf_th
        y_true_series, y_pred_series = th, rf

    if y_true_series is None or y_pred_series is None:
        st.info("No hay suficientes datos disponibles para la comparación seleccionada.")
        return

    # Métricas
    m = _metrics(y_true_series, y_pred_series)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("RMSE", f"{m['rmse']:.2f}")
    c2.metric("MAE", f"{m['mae']:.2f}")
    c3.metric("Sesgo (pred-obs)", f"{m['bias']:.2f}")
    c4.metric("R²", f"{m['r2']:.2f}")
    c5.metric("n", f"{m['n']}")

    # Dispersión con 1:1
    df_join = pd.DataFrame({"obs": y_true_series, "pred": y_pred_series}).dropna()
    if not df_join.empty:
        figb, axb = plt.subplots(figsize=(6.5, 5))
        sns.scatterplot(data=df_join, x="obs", y="pred", s=22, alpha=0.6, ax=axb)

        # Ajustar los límites del gráfico para la línea 1:1
        min_val = min(df_join["obs"].min(), df_join["pred"].min())
        max_val = max(df_join["obs"].max(), df_join["pred"].max())

        # Añadir un pequeño margen para que la línea 1:1 no toque los bordes de los puntos
        margin = (max_val - min_val) * 0.05
        lo = min_val - margin
        hi = max_val + margin

        axb.plot([lo, hi], [lo, hi], "--", color="gray", lw=1.5, label="1:1")
        axb.set_xlabel(label_choice.split(" vs ")[
                           0] + f" ({'mm/mes' if agg_mode == 'Mensual' and agg_fun_str == 'sum' else 'mm/d'})")  # Etiqueta más descriptiva
        axb.set_ylabel(label_choice.split(" vs ")[
                           1] + f" ({'mm/mes' if agg_mode == 'Mensual' and agg_fun_str == 'sum' else 'mm/d'})")  # Etiqueta más descriptiva
        axb.set_title(label_choice + (
            f" — {estacion}" if scope == "Año seleccionado" else f" — {estacion} (hist.)") + f" ({agg_mode})")
        axb.grid(alpha=0.2, linestyle="--")
        axb.legend(loc="best")
        st.pyplot(figb, use_container_width=True)

        # descarga CSV
        with st.expander("📥 Descargar pares (CSV)"):
            csv_buffer = io.StringIO()
            df_join.to_csv(csv_buffer, index=True, float_format="%.2f")

            file_suffix = f"{agg_mode.lower()}_{agg_fun_str if agg_mode == 'Mensual' else 'diaria'}"
            file_name_scope = f"{'anio_' + str(anio) if scope == 'Año seleccionado' else 'hist'}"

            st.download_button(
                "Descargar",
                data=csv_buffer.getvalue().encode("utf-8"),
                file_name=f"benchmark_{code}_{estacion}_{file_name_scope}_{file_suffix}.csv",
                mime="text/csv"
            )
    else:
        st.info("No hubo suficientes datos comunes para graficar la dispersión.")
