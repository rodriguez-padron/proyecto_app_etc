# src/quick_check.py
import json, re
from pathlib import Path
import numpy as np
import pandas as pd
from src.data_processor import load_and_clean, DATA_PATH

ROOT = Path(__file__).resolve().parents[1]
CSV  = DATA_PATH
OUT  = ROOT / "models" / "quick_check.json"
OUT.parent.mkdir(exist_ok=True)

def main():
    df = load_and_clean(CSV)
    if df is None or not isinstance(df, pd.DataFrame):
        raise RuntimeError("load_and_clean() no devolvió un DataFrame.")

    # Tasas de lluvia (ignorar NaN)
    rain_rate_overall = float(df['lluvia_bin'].mean())
    rain_rate_by_station = (
        df.groupby('id_estacion', observed=True)['lluvia_bin']
          .mean()
          .round(3)
          .sort_values(ascending=False)
          .to_dict()
    )

    # Resumen precip por estación
    prec = df[['id_estacion','precip']].copy()
    summary = (
        prec.assign(
            zero = prec['precip'].eq(0),
            pos  = (prec['precip'] > 0),
            nan  = prec['precip'].isna()
        )
        .groupby('id_estacion', observed=True)[['zero','pos','nan']]
        .sum()
        .astype(int)
        .reset_index()
    )

    # Duplicados estación-fecha
    duplicates_station_date = int(df[['id_estacion','fecha']].duplicated().sum())

    out = {
        "rows_clean": int(len(df)),
        "periodo": {"min": str(df['fecha'].min().date()), "max": str(df['fecha'].max().date())},
        "n_estaciones": int(df['id_estacion'].nunique()),
        "duplicates_station_date": duplicates_station_date,
        "rain_rate_overall": rain_rate_overall,
        "rain_rate_by_station": rain_rate_by_station,
        "precip_summary": summary.to_dict(orient="records")
    }
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nResumen precip por estación (cero / >0 / NaN):")
    print(summary)
    print(json.dumps(out, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
