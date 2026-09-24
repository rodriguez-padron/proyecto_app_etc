# src/views/irrigation.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from src.agronomy.kc_curves import kc_series, CROPS
from src.models.bucket import simulate_bucket

def render(df):
    st.header("🚿 Diseño y gestión de riego (Kc + Bucket)")

    # Selección de estación/año y rango
    c1, c2, c3 = st.columns(3)
    est = c1.selectbox("Estación", sorted(df["id_estacion"].unique()))
    anio = c2.selectbox("Año", sorted(df.loc[df["id_estacion"]==est, "fecha"].dt.year.unique()))
    month = c3.slider("Mes de análisis", 1, 12, 12)

    sub = df[(df["id_estacion"]==est) & (df["fecha"].dt.year==anio) & (df["fecha"].dt.month==month)].copy()
    if sub.empty:
        st.info("Sin datos para ese mes.")
        return
    sub = sub[["fecha","etc_penman","precip"]].dropna(how="all")
    sub["fecha"] = pd.to_datetime(sub["fecha"]).dt.normalize()

    st.subheader("Parámetros de cultivo y suelo")
    c1, c2, c3, c4 = st.columns(4)
    crop = c1.selectbox("Cultivo (Kc)", list(CROPS.keys()))
    dsiembra = c2.date_input("Fecha de siembra", pd.Timestamp(anio, max(1,month-1), 1)).isoformat()
    zr = c3.number_input("Profundidad raíces Zr (m)", 0.2, 2.0, 0.6, 0.05)
    p  = c4.slider("Fracción RAW (p)", 0.2, 0.8, 0.45, 0.01)
    fc = st.number_input("θ_FC (m³/m³)", 0.10, 0.60, 0.32, 0.01)
    pwp= st.number_input("θ_PWP (m³/m³)",0.05, 0.40, 0.15, 0.01)

    # Serie Kc diaria y simulación
    kc = kc_series(crop, dsiembra, sub["fecha"])
    sim = simulate_bucket(sub.rename(columns={"etc_penman":"etc_penman", "precip":"precip"}),
                          eto_col="etc_penman", precip_col="precip",
                          kc=kc, fc=fc, pwp=pwp, zr=zr, p=p, rain_eff=0.9, refill_to_fc=True)

    # Gráficos
    fig, ax = plt.subplots(figsize=(12,4))
    ax.bar(sim["fecha"], sim["Pef"], label="P efectiva", alpha=0.3)
    ax.plot(sim["fecha"], sim["ETc"], label="ETc", lw=2)
    ax2 = ax.twinx()
    ax2.plot(sim["fecha"], sim["Dr"], color="crimson", lw=2, label="Depleción Dr")
    ax.axhline(sim["RAW"].iloc[0], color="orange", ls="--", label="RAW")
    ax.set_ylabel("mm/d"); ax2.set_ylabel("mm"); ax.grid(alpha=.2, ls="--")
    lines, labels = ax.get_legend_handles_labels()
    l2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines+l2, labels+lab2, loc="upper left")
    st.pyplot(fig, use_container_width=True)

    st.caption(f"TAW={sim['TAW'].iloc[0]:.0f} mm • RAW={sim['RAW'].iloc[0]:.0f} mm • Riego total aplicado (simulado): {sim['Irr_mm'].sum():.1f} mm")
    st.dataframe(sim[["fecha","ETo","Kc","ETc","Pef","Dr","Irr_mm","deficit"]], use_container_width=True)
