import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from dotenv import load_dotenv
import os
from pathlib import Path
from urllib.parse import quote_plus

# --- IMPORTANTE ---
# Este script es un proceso de control humano semi automatizado para tratar outliers detectados en el EDA.
# ==============================================================================
# CONFIGURACIÓN (INPUT DEL ANALISTA)
# ==============================================================================

# Referencias a tratar con su fecha de corte individual
# El backcasting se aplica hacia atrás desde esa fecha
REFERENCIAS_A_TRATAR = {
    'Referencia_1': '2022-07-01',  # Nombre genérico, dato real privado
    'Referencia_2': '2022-08-01',  # Nombre genérico, dato real privado
}

# Umbral usado en el EDA (solo informativo / trazabilidad)
UMBRAL_ANALISIS_PCT = 4.5  # 450% (Dato real privado, ejemplo)

# Referencias que nunca deben modificarse
REFERENCIAS_EXCLUIDAS = [
    'Referencia_3',  # Nombre genérico, dato real privado
]

# ==============================================================================
# CONFIGURACIÓN BASE DE DATOS
# ==============================================================================
load_dotenv()

DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASS")
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_NAME = os.getenv("DB_NAME")

TABLA_INPUT = "dataset_sin_externas_portafolio"
TABLA_OUTPUT = "dataset_maestro_sin_externas_portafolio"

SQL_IF_EXISTS = "replace"

# ==============================================================================
# FUNCIONES
# ==============================================================================

def obtener_engine():
    password_encoded = quote_plus(DB_PASSWORD)

    return create_engine(
        f"postgresql+psycopg2://{DB_USER}:{password_encoded}"
        f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    )

def aplicar_backcasting(df, reglas_backcasting):
    """
    Aplica imputación hacia atrás usando la primera observación válida
    posterior a la fecha de corte definida por el analista.
    """
    df = df.copy()

    for ref, fecha_corte in reglas_backcasting.items():

        if ref in REFERENCIAS_EXCLUIDAS:
            print(f"Referencia {ref} excluida explícitamente")
            continue

        fecha_corte = pd.to_datetime(fecha_corte)

        mask_ref = df['product_id'] == ref
        df_ref = df.loc[mask_ref].sort_values('FECHA')

        if df_ref.empty:
            print(f"Referencia {ref} no encontrada en dataset")
            continue

        precios_validos = df_ref[
            (df_ref['FECHA'] >= fecha_corte) &
            (df_ref['PRECIO'].notna())
        ]

        if precios_validos.empty:
            print(f"Referencia {ref} sin precios válidos después de {fecha_corte.date()}")
            continue

        precio_base = precios_validos.iloc[0]['PRECIO']

        mask_backcast = mask_ref & (df['FECHA'] < fecha_corte)
        df.loc[mask_backcast, 'PRECIO'] = precio_base

        print(
            f"Backcasting aplicado a ref {ref} "
            f"desde {fecha_corte.date()} | precio base = {precio_base}"
        )

    return df


# ==============================================================================
# MAIN
# ==============================================================================

def main():

    print("=== INICIANDO TRATAMIENTO DE OUTLIERS ===")
    print(f"Umbral usado en EDA: {UMBRAL_ANALISIS_PCT * 100:.0f}%")

    if not REFERENCIAS_A_TRATAR:
        print(" No hay referencias configuradas para tratamiento. Proceso detenido.")
        return

    engine = obtener_engine()

    # -----------------------------
    # 1. Lectura desde PostgreSQL
    # -----------------------------
    df = pd.read_sql(f"SELECT * FROM {TABLA_INPUT}", engine)
    df['FECHA'] = pd.to_datetime(df['FECHA'])

    print(f"Dataset cargado: {df.shape[0]} filas")

    # -----------------------------
    # 2. Aplicación de backcasting
    # -----------------------------
    df = aplicar_backcasting(df, REFERENCIAS_A_TRATAR)

    # -----------------------------
    # 3. Escritura a PostgreSQL
    # -----------------------------
    df = df.sort_values(['product_id', 'FECHA'])

    df.to_sql(
        name=TABLA_OUTPUT,
        con=engine,
        if_exists=SQL_IF_EXISTS,
        index=False,
        chunksize=2000,
        method='multi'
    )

    print("=== TRATAMIENTO DE OUTLIERS FINALIZADO ===")
    print(f"Tabla generada: {TABLA_OUTPUT}")
    print(f"Referencias tratadas: {len(REFERENCIAS_A_TRATAR)}")


if __name__ == "__main__":
    main()
