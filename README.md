Authors

Richard Alberto Rodríguez Padrón
Universidad Tecnológica del Uruguay (UTEC)
https://orcid.org/0000-0002-5308-6827

Alexandre Swarowsky
Universidade Federal de Santa Maria (UFSM)

Este README ya queda **alineado con el manuscrito y con el código actual**: ETo es el target del RF, ETc queda reservado para `Kc × ETo`, y el umbral de lluvia es ≥1 mm.

Un detalle: en tu código la columna sigue llamándose `etc_penman`; **yo no tocaría eso ahora**, porque cambiar el nombre internamente podría romper muchas dependencias. La explicación del README resuelve perfectamente esa nomenclatura sin alterar la aplicación.

Con esto, **README listo ✅**. El siguiente paso ya es subir el repositorio privado a GitHub.

# Hydroinformatics framework for evapotranspiration and irrigation support

This repository contains the computational workflow associated with the study:

**“Machine-learning evapotranspiration and rainfall occurrence models integrated with FAO-56 irrigation water balance in a sparse monitoring network”**

The framework was developed for Uruguay using long-term meteorological records from six INIA stations and integrates:

- reference evapotranspiration (ETo) estimation using Random Forest regression;
- probabilistic classification of daily rainfall occurrence;
- Leave-One-Station-Out (LOSO) spatial validation;
- inverse distance weighting (IDW) for operational spatial mapping;
- FAO-56-based soil water balance simulations;
- an interactive Streamlit interface for exploratory analysis and irrigation-support scenarios.

---

## 1. Repository structure

```text
proyecto_app_etc/
│
├── app.py
├── requirements.txt
├── README.md
│
├── assets/
│
├── data/
│   ├── datos_estaciones.csv
│   └── uruguay.geojson
│
├── models/
│   ├── modelo_etc.pkl
│   ├── modelo_precipitacion.pkl
│   └── report.json
│
├── src/
│   ├── data_processor.py
│   ├── model_trainer.py
│   │
│   ├── agronomy/
│   │   └── kc_curves.py
│   │
│   ├── models/
│   │   └── bucket.py
│   │
│   ├── analysis/
│   │
│   ├── ui/
│   │
│   └── views/
│
└── tests/