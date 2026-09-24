# src/views/train.py
from __future__ import annotations
import json
from pathlib import Path
import streamlit as st
from datetime import datetime

from src.model_trainer import train_models
from src.ui.labels import friendly_var, friendly_metric

MODELS_DIR = Path("models")
REPORT_PATH = MODELS_DIR / "report.json"

@st.cache_data(show_spinner=False)
def load_report():
    if REPORT_PATH.exists():
        return json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    return None

def _trained_at(report: dict | None) -> str:
    # 1) del JSON (si lo guardás); 2) del mtime del archivo; 3) “desconocido”
    if report and isinstance(report, dict) and report.get("trained_at"):
        return report["trained_at"]
    if REPORT_PATH.exists():
        ts = datetime.fromtimestamp(REPORT_PATH.stat().st_mtime)
        return ts.strftime("%Y-%m-%d %H:%M")
    return "desconocido"

def _feature_list(feats: list[str]):
    st.write(", ".join(friendly_var(f) for f in feats))

def _cards_reg(report: dict):
    c1, c2, c3 = st.columns(3)
    c1.metric("RMSE (CV)", f"{report.get('rmse_cv_mean', None):.3f}")
    c2.metric("MAE (CV)",  f"{report.get('mae_cv_mean', None):.3f}")
    c3.metric("R² (CV)",   f"{report.get('r2_cv_mean', None):.3f}")

def _cards_cls(report: dict):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ROC-AUC (CV)", f"{report.get('roc_auc_cv_mean', None):.3f}")
    c2.metric("PR-AUC (CV)",  f"{report.get('pr_auc_cv_mean',  None):.3f}")
    c3.metric("Brier (CV)",   f"{report.get('brier_cv_mean',   None):.3f}")
    c4.metric("F1 (CV)",      f"{report.get('f1_cv_mean',      None):.3f}")

def render(df):
    st.header("🧠 Entrenamiento de modelos")
    rep = load_report()

    # Encabezado
    st.caption(f"Último entrenamiento: **{_trained_at(rep)}**")
    colA, colB = st.columns([1,1])
    with colA:
        if st.button("🔁 Re-entrenar"):
            with st.status("Entrenando…", expanded=True) as s:
                new_rep = train_models()  # <-- ENTRENÁ y devuelve dict
                # Si tu train_models ya escribe report.json, igual lo volvemos a guardar para incluir 'trained_at'
                new_rep["trained_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                MODELS_DIR.mkdir(exist_ok=True, parents=True)
                REPORT_PATH.write_text(json.dumps(new_rep, ensure_ascii=False, indent=2), encoding="utf-8")
                s.update(label="Listo ✅", state="complete")
            st.cache_data.clear()
            st.rerun()
    with colB:
        if rep:
            st.download_button("📥 Descargar report.json", data=json.dumps(rep, ensure_ascii=False, indent=2),
                               file_name="report.json", mime="application/json")

    if not rep:
        st.info("Aún no hay resultados de entrenamiento. Pulsa **Re-entrenar**.")
        return

    # ---- Sección ETc ----
    etc = rep.get("ETC_RF", {})
    with st.container(border=True):
        st.subheader("🌿 ETc (Random Forest, regresión)")
        _cards_reg(etc)

        c1, c2 = st.columns([1,1])
        with c1:
            st.write(f"**Estrategia CV:** {etc.get('cv_strategy','–')}")
            st.write(f"**Folds:** {etc.get('folds_total','–')}")
            st.write(f"**Estaciones:** {', '.join(etc.get('unique_stations', [])) or '–'}")
        with c2:
            st.caption("**Variables usadas**")
            _feature_list(etc.get("features", []))

    # ---- Sección Lluvia ----
    rain = rep.get("RAIN_RF", {})
    with st.container(border=True):
        st.subheader("☔ Probabilidad de lluvia (Random Forest, clasificación)")
        _cards_cls(rain)

        c1, c2 = st.columns([1,1])
        with c1:
            st.write(f"**Estrategia CV:** {rain.get('cv_strategy','–')}")
            st.write(f"**Folds (válidos/total):** {rain.get('folds_auc_valid','–')}/{rain.get('folds_total','–')}")
            st.write(f"**Estaciones:** {', '.join(rain.get('unique_stations', [])) or '–'}")
        with c2:
            st.caption("**Variables usadas**")
            _feature_list(rain.get("features", []))

    # Tabla cruda (opcional, útil para depurar)
    with st.expander("Ver JSON crudo"):
        st.json(rep)
