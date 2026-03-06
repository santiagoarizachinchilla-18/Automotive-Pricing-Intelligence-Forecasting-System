import pandas as pd
import os
from sqlalchemy import create_engine, types
from dotenv import load_dotenv
from pathlib import Path

# --- CONFIGURACIÓN ---

BASE_DIR = Path(__file__).resolve().parent.parent.parent
ARCHIVO_ENV = BASE_DIR / ".env"
RUTA_PROCESADOS = BASE_DIR / "data" / "processed"

# Cargar variables
load_dotenv(ARCHIVO_ENV)

DATASETS_A_CARGAR = {
    "dataset_sin_externas_portafolio": RUTA_PROCESADOS / "dataset_sin_externas_portafolio.csv",
    "dataset_referencias_nuevas": RUTA_PROCESADOS / "dataset_referencias_nuevas.csv"
}

# Política de escritura en base de datos
SQL_IF_EXISTS = "replace"  # opciones: 'replace', 'append'


# Credenciales
DB_USER = os.getenv("DB_USER")
DB_PASS = os.getenv("DB_PASS")
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_NAME = os.getenv("DB_NAME")

def obtener_engine():
    if not all([DB_USER, DB_PASS, DB_HOST, DB_NAME]):
        raise ValueError(" Faltan credenciales en .env")
    return create_engine(f"postgresql+psycopg2://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}")

def cargar_tabla_sql(ruta_csv, nombre_tabla_sql, engine):
    print(f"\n--- CARGANDO: {nombre_tabla_sql} ---")
    if not ruta_csv.exists():
        print(f" Error: No existe {ruta_csv}")
        return

    df = pd.read_csv(ruta_csv)
    if 'FECHA' in df.columns: df['FECHA'] = pd.to_datetime(df['FECHA'])
    print(f"Rango temporal: {df['FECHA'].min().date()} → {df['FECHA'].max().date()}")
    
    mapping_tipos = {
        'product_id': types.Text(),
        'FECHA': types.DateTime(),
        'PRECIO': types.Float(),
        'description': types.Text()
    }

    try:
        print(f"Subiendo {len(df)} filas...")
        df.to_sql(name=nombre_tabla_sql, con=engine, if_exists=SQL_IF_EXISTS, index=False, dtype=mapping_tipos, chunksize=2000, method='multi')
        print(f" Tabla '{nombre_tabla_sql}' actualizada.")
    except Exception as e:
        print(f" ERROR SQL: {e}")

if __name__ == "__main__":
    try:
        motor = obtener_engine()
        for nombre_tabla, ruta_csv in DATASETS_A_CARGAR.items():
            cargar_tabla_sql(ruta_csv, nombre_tabla, motor)
        print("\n=== CARGA A BD FINALIZADA ===")
    except Exception as e:
        print(f" Error general: {e}")