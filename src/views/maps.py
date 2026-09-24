# src/views/maps.py
import streamlit as st
import pandas as pd
from datetime import datetime

try:
    from streamlit_folium import st_folium
    _HAS_ST_FOLIUM = True
except Exception:
    _HAS_ST_FOLIUM = False

from src.visualizer import map_prediction_for_date, historical_map, projection_map


def _safe_rerun():
    """Compat: usa st.rerun() (>=1.25) y si no existe, intenta experimental_rerun()."""
    try:
        st.rerun()
    except Exception:
        try:
            st.experimental_rerun()  # fallback para versiones antiguas
        except Exception:
            pass


def _show_map(m):
    """
    Muestra el mapa. Si hay streamlit-folium capturamos clicks.
    Devuelve 'out' (dict) solo cuando usamos st_folium; si no, None.
    """
    if _HAS_ST_FOLIUM:
        return st_folium(m, width=1100, height=620)
    else:
        # Render estático (sin clicks)
        st.components.v1.html(m._repr_html_(), height=620, scrolling=False)
        return None


def _show_cached(key_html: str, key_meta: str):
    """
    Renderiza el HTML ya cacheado (rápido, sin recalcular ni capturar clicks).
    """
    if key_html in st.session_state:
        meta = st.session_state.get(key_meta, {})
        cap = []
        if "date_requested" in meta: cap.append(f"Solicitada: {meta['date_requested']}")
        if "date_used" in meta:      cap.append(f"Usada: {meta['date_used']}")
        if "kind" in meta:           cap.append(f"Métrica: {meta['kind']}")
        if "mode" in meta:           cap.append(f"Ámbito: {meta['mode']}")
        if "month" in meta and meta["month"]: cap.append(f"Mes: {meta['month']}")
        if "start" in meta:          cap.append(f"Desde: {meta['start']}")
        if "h" in meta:              cap.append(f"Horizonte: {meta['h']}d")
        if cap:
            st.caption(" • ".join(cap))
        st.components.v1.html(st.session_state[key_html], height=620, scrolling=False)


def _download_button_from_html(html_str: str, filename_prefix: str):
    """
    Ofrece descarga del mapa como HTML (no recalcula el mapa).
    """
    if not html_str:
        return
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"{filename_prefix}_{ts}.html"
    st.download_button("💾 Descargar HTML del mapa", data=html_str, file_name=fname, mime="text/html")


def _clear_keys(keys: list[str]):
    for k in keys:
        if k in st.session_state:
            del st.session_state[k]


def render(df):
    st.header("🗺️ Mapas")

    tabs = st.tabs(
        [
            "📅 Mapa diario",
            "📚 Histórico",
            "📈 Proyección (climatología)"
        ]
    )

    # ========== TAB 1: MAPA DIARIO ==========
    with tabs[0]:
        with st.form("map_daily"):
            col1, col2 = st.columns([1, 1])
            fecha = col1.date_input(
                "Fecha",
                value=pd.to_datetime(df["fecha"]).max().date()
            ).isoformat()
            ngrid = col2.slider("Resolución de grilla", 20, 80, 40, 5)
            submitted = st.form_submit_button("Generar mapa")

        if submitted:
            try:
                m, meta = map_prediction_for_date(fecha, ngrid=ngrid, use_nearest=True, return_meta=True)
                st.session_state["map_daily_html"] = m._repr_html_()
                st.session_state["map_daily_meta"] = meta
                out = _show_map(m)  # mostramos el mapa "nuevo" (si hay st_folium, captura click)
                if _HAS_ST_FOLIUM and out and out.get("last_clicked"):
                    lat = out["last_clicked"]["lat"]; lon = out["last_clicked"]["lng"]
                    st.session_state["predict_lat"] = lat
                    st.session_state["predict_lon"] = lon
                    st.caption(f"📍 Coordenadas copiadas a Predicción: {lat:.4f}, {lon:.4f}")
            except Exception as e:
                st.error(f"Error generando mapa diario: {e}")

        # Si no se generó en este run, mostramos el cache
        if not submitted:
            _show_cached("map_daily_html", "map_daily_meta")

        # Acciones
        colA, colB = st.columns(2)
        with colA:
            if st.button("🧹 Limpiar mapa diario"):
                _clear_keys(["map_daily_html", "map_daily_meta"])
                _safe_rerun()
        with colB:
            _download_button_from_html(st.session_state.get("map_daily_html"), "mapa_diario")

    # ========== TAB 2: HISTÓRICO ==========
    with tabs[1]:
        # Etiquetas amigables -> keys internas
        metric_labels = {
            "ETc media (mm/d)": "etc_mean",
            "Prob. de lluvia": "rain_prob",
            "Precip. media (mm/d)": "precip_mean"
        }

        with st.form("map_hist"):
            c1, c2 = st.columns([1, 1])
            kind_label = c1.selectbox("Métrica", list(metric_labels.keys()), index=0)
            modo = c2.radio("Ámbito", ["annual", "monthly"], horizontal=True)
            mes = st.slider("Mes", 1, 12, 1) if modo == "monthly" else None
            submitted = st.form_submit_button("Mostrar histórico")

        if submitted:
            try:
                kind = metric_labels[kind_label]
                m = historical_map(kind=kind, mode=modo, month=mes, ngrid=40)
                st.session_state["map_hist_html"] = m._repr_html_()
                st.session_state["map_hist_meta"] = {"kind": kind_label, "mode": modo, "month": mes}
                _show_map(m)  # render directo
            except Exception as e:
                st.error(f"Error generando histórico: {e}")

        if not submitted:
            _show_cached("map_hist_html", "map_hist_meta")

        colA, colB = st.columns(2)
        with colA:
            if st.button("🧹 Limpiar histórico"):
                _clear_keys(["map_hist_html", "map_hist_meta"])
                _safe_rerun()
        with colB:
            _download_button_from_html(st.session_state.get("map_hist_html"), "mapa_historico")

    # ========== TAB 3: PROYECCIÓN ==========
    with tabs[2]:
        with st.form("map_proj"):
            col1, col2 = st.columns([1, 1])
            start = col1.date_input("Desde", pd.to_datetime(df["fecha"]).max().date()).isoformat()
            horizon = col2.slider("Horizonte (días)", 3, 30, 7)
            submitted = st.form_submit_button("Proyectar")

        if submitted:
            try:
                m = projection_map(start, horizon_days=horizon, ngrid=40)
                st.session_state["map_proj_html"] = m._repr_html_()
                st.session_state["map_proj_meta"] = {"start": start, "h": horizon}
                _show_map(m)
            except Exception as e:
                st.error(f"Error generando proyección: {e}")

        if not submitted:
            _show_cached("map_proj_html", "map_proj_meta")

        colA, colB = st.columns(2)
        with colA:
            if st.button("🧹 Limpiar proyección"):
                _clear_keys(["map_proj_html", "map_proj_meta"])
                _safe_rerun()
        with colB:
            _download_button_from_html(st.session_state.get("map_proj_html"), "mapa_proyeccion")
