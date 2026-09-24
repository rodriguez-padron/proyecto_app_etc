# src\merge_csv.py
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / 'data' / 'datos_estaciones.csv'      # maestro
INCOMING = ROOT / 'data' / 'nuevos.csv'              # lote nuevo (mismo esquema)

def main():
    if not INCOMING.exists():
        print(f"No existe {INCOMING}")
        return

    # Leer ambos
    df_new = pd.read_csv(INCOMING)
    if MASTER.exists():
        df_old = pd.read_csv(MASTER)
        df_all = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_all = df_new

    # Normalizar encabezados básicos
    df_all.columns = [c.strip().lower() for c in df_all.columns]

    # Deduplicar por (id_estacion, fecha)
    # Importante: si hay filas repetidas, nos quedamos con la última versión
    df_all = df_all.drop_duplicates(subset=['id_estacion', 'fecha'], keep='last')

    # Ordenar por estación/fecha
    df_all = df_all.sort_values(['id_estacion','fecha'])
    df_all.to_csv(MASTER, index=False, encoding='utf-8')
    print(f"OK. Maestro actualizado con {len(df_all)} filas")

if __name__ == '__main__':
    main()
