# src/views/bucket.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.models.bucket import simulate_bucket

# --- Kc por mes (ejemplo simple). Ajustá estos valores a tu realidad local ---
KC_CULTIVOS = {
    "Kc = 1.0 (constante)": [1.0]*12,
    "Maíz":   [0.35,0.35,0.55,0.75,1.05,1.15,1.15,1.10,0.95,0.75,0.55,0.40],
    "Soja":   [0.30,0.30,0.45,0.70,1.00,1.10,1.10,1.00,0.80,0.60,0.45,0.35],
    "Trigo":  [0.35,0.35,0.55,0.85,1.05,1.05,1.05,0.95,0.75,0.55,0.40,0.35],
    "Cítricos": [0.60,0.60,0.65,0.70,0.75,0.80,0.85,0.85,0.80,0.70,0.65,0.60],
}

def _kc_diario_por_mes(fechas: pd.Series, kc_mensual: list[float]) -> pd.Series:
    """Devuelve una serie diaria de Kc a partir de 12 valores mensuales."""
    meses = pd.to_datetime(fechas).dt.month
    arr = np.array([kc_mensual[m-1] if 1 <= m <= 12 else 1.0 for m in meses], dtype=float)
    return pd.Series(arr, index=fechas)

@st.cache_data(show_spinner=False)
def _subset_diario(df: pd.DataFrame, estacion: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    dfe = df[df["id_estacion"] == estacion].copy()
    dfe = dfe[(dfe["fecha"] >= start) & (dfe["fecha"] <= end)].copy()
    # Asegurar columnas y nulos
    if "precip" not in dfe.columns: dfe["precip"] = 0.0
    if "etc_penman" not in dfe.columns: dfe["etc_penman"] = np.nan
    dfe["precip"] = dfe["precip"].fillna(0.0)
    dfe["etc_penman"] = dfe["etc_penman"].astype(float)
    dfe = dfe.sort_values("fecha").reset_index(drop=True)
    return dfe

def render(df: pd.DataFrame):
    st.header("💧 Balance hídrico (Bucket FAO-56)")

    if df.empty:
        st.info("No hay datos cargados.")
        return

    # --- selección de estación y período ---
    c1, c2, c3 = st.columns([1,1,1])
    estacion = c1.selectbox("Estación", sorted(df["id_estacion"].unique()))
    min_d = pd.to_datetime(df["fecha"]).min().date()
    max_d = pd.to_datetime(df["fecha"]).max().date()
    start = c2.date_input("Desde", value=max(min_d, max_d.replace(year=max_d.year-1)), min_value=min_d, max_value=max_d)
    end   = c3.date_input("Hasta",  value=max_d, min_value=min_d, max_value=max_d)

    # --- Kc (constante o por cultivo/mes) ---
    st.subheader("Parámetros de cultivo")
    kc_mode = st.radio("Tipo de Kc", ["Constante", "Por cultivo (mensual)"], horizontal=True)
    if kc_mode == "Constante":
        kc_const = st.slider("Kc constante", 0.2, 1.4, 1.0, 0.05)
        kc_label = f"Kc={kc_const:.2f} (const.)"
    else:
        cultivo = st.selectbox("Cultivo (Kc mensual)", list(KC_CULTIVOS.keys()))
        kc_label = f"{cultivo}"

    # --- Parámetros de suelo (FAO-56 simplificado) ---
    st.subheader("Parámetros de suelo")
    colA, colB, colC = st.columns(3)
    fc   = colA.number_input("θ_FC (m³/m³)", 0.10, 0.60, 0.32, 0.01)
    pwp  = colB.number_input("θ_PWP (m³/m³)", 0.05, 0.40, 0.15, 0.01)
    zr   = colC.number_input("Profundidad de raíces Zr (m)", 0.10, 2.00, 0.60, 0.05)

    colD, colE, colF = st.columns(3)
    p        = colD.slider("Fracción RAW (p)", 0.10, 0.90, 0.45, 0.05)
    rain_eff = colE.slider("Lluvia efectiva (%)", 10, 100, 90, 5) / 100.0
    refill   = colF.checkbox("Rellenar a FC al regar (Dr→0)", value=True)

    # --- Ejecutar ---
    run = st.button("▶️ Simular")
    if not run:
        st.caption("Configura los parámetros y pulsa **Simular**.")
        return

    dfd = _subset_diario(df, estacion, pd.to_datetime(start), pd.to_datetime(end))
    if dfd.empty:
        st.warning("No hay datos diarios en ese período para la estación seleccionada.")
        return

    # Fuente ETo (tu columna etc_penman)
    eto_col = "etc_penman"

    # Serie Kc
    fechas = pd.to_datetime(dfd["fecha"])
    if kc_mode == "Constante":
        kc_series = pd.Series(kc_const, index=fechas)
    else:
        kc_series = _kc_diario_por_mes(fechas, KC_CULTIVOS[cultivo])

    # --- Simulación ---
    out = simulate_bucket(
        df_daily=dfd[["fecha", eto_col, "precip"]],
        eto_col=eto_col,
        precip_col="precip",
        kc=kc_series,
        fc=fc, pwp=pwp, zr=zr, p=p,
        rain_eff=rain_eff,
        refill_to_fc=refill
    )

    # --- Gráficos ---
    st.subheader("Resultados")
    met1, met2, met3, met4 = st.columns(4)
    met1.metric("Irrigación total (mm)", f"{out['Irr_mm'].sum():.1f}")
    met2.metric("Días con déficit (>0)", f"{(out['deficit']>0).sum():d}")
    met3.metric("Dr máx (mm)", f"{out['Dr'].max():.1f}")
    met4.metric("ETc total (mm)", f"{out['ETc'].sum():.1f}")

    # 1) Dr, RAW, TAW
    fig1, ax1 = plt.subplots(figsize=(12, 3.6))
    ax1.plot(out["fecha"], out["Dr"], label="Dr (depleción)", lw=2)
    ax1.axhline(out["RAW"].iloc[0], color="orange", ls="--", label="RAW")
    ax1.axhline(out["TAW"].iloc[0], color="red", ls="--", label="TAW")
    ax1.set_ylabel("mm")
    ax1.set_title(f"Depleción del suelo (Dr) • {kc_label}")
    ax1.grid(alpha=0.2, ls="--")
    ax1.legend(loc="upper left")
    st.pyplot(fig1, use_container_width=True)

    # 2) ETc vs Pef + Riego
    fig2, ax2 = plt.subplots(figsize=(12, 3.6))
    ax2.plot(out["fecha"], out["ETc"], label="ETc", lw=2)
    ax2.plot(out["fecha"], out["Pef"], label="P efectiva", lw=2)
    ax2.bar(out["fecha"], out["Irr_mm"], label="Riego (mm)", alpha=0.35)
    ax2.set_ylabel("mm/día")
    ax2.set_title("ETc vs Pef y riego recomendado")
    ax2.grid(alpha=0.2, ls="--")
    ax2.legend(loc="upper left")
    st.pyplot(fig2, use_container_width=True)

    # --- Tabla y descarga ---
    with st.expander("📄 Ver tabla / descargar CSV"):
        st.dataframe(out, use_container_width=True, height=280)
        st.download_button(
            "💾 Descargar resultados (CSV)",
            data=out.to_csv(index=False).encode("utf-8"),
            file_name=f"bucket_{estacion}_{start}_{end}.csv",
            mime="text/csv"
        )
