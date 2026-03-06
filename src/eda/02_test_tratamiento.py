import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from dotenv import load_dotenv
import os
from pathlib import Path
import sys

# --- CONFIGURACIÓN ---
BASE_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(BASE_DIR / ".env")

# Conexión DB
DB_USER = os.getenv("DB_USER")
DB_PASS = os.getenv("DB_PASS")
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_NAME = os.getenv("DB_NAME")

ENGINE = create_engine(f"postgresql+psycopg2://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}")

# --- CONSTANTES DEL NEGOCIO ---
TABLA_OBJETIVO = "dataset_maestro_sin_externas_portafolio"

#------------------------------
#        CONFIGURACION
#------------------------------

# Lista flexible de referencias permitidas como outliers
REFERENCIAS_EXCEPCION = [
    "Referencia_3",  # Nombre genérico, dato real privado
    # Agregar nuevas excepciones aquí
]

UMBRAL_PERMITIDO = 4.5  # 450% (Ejemplo, dato real privado)

# Cargar datos 

def cargar_datos():
    print(f"--- Cargando tabla: {TABLA_OBJETIVO} ---")
    try:
        query = f'SELECT * FROM {TABLA_OBJETIVO} ORDER BY "product_id", "FECHA"'
        df = pd.read_sql(query, con=ENGINE)
        df['FECHA'] = pd.to_datetime(df['FECHA'])
        return df
    except Exception as e:
        print(f" ERROR CRÍTICO: No se pudo leer la tabla. {e}")
        sys.exit(1)

# Test volatilidad (saltos extremos) del dataset maestro post-tratamiento

def test_volatilidad(df):
    print("\n TEST 1: Verificación de Saltos Extremos (Volatilidad)")

    # Copia defensiva (evita modificar df original)
    df_copy = df.copy()

    # Calcular variaciones
    df_copy["PCT_CHANGE"] = (
        df_copy.groupby("product_id")["PRECIO"]
        .pct_change()
        .fillna(0)
    )

    # Máxima volatilidad por referencia
    max_vol = (
        df_copy.groupby("product_id")["PCT_CHANGE"]
        .apply(lambda x: x.abs().max())
    )

    # Referencias que superan el umbral
    rompen_techo = max_vol[max_vol > UMBRAL_PERMITIDO]
    lista_rompen = rompen_techo.index.tolist()

    print(f"   -> Referencias que superan el {UMBRAL_PERMITIDO*100}%: {len(lista_rompen)}")
    print(f"   -> IDs detectados: {lista_rompen}")

    fallos = []

    # =========================================
    # VALIDACIÓN 1: Excepciones deben existir
    # =========================================
    excepciones_no_detectadas = [
        ref for ref in REFERENCIAS_EXCEPCION
        if ref not in lista_rompen
    ]

    if not excepciones_no_detectadas:
        print("    OK: Todas las referencias excepción siguen siendo outliers.")
    else:
        fallos.append(
            f"FALLO: Estas referencias excepción fueron suavizadas: "
            f"{excepciones_no_detectadas}"
        )

    # =========================================
    # VALIDACIÓN 2: Nadie fuera de la lista
    # =========================================
    referencias_indebidas = [
        ref for ref in lista_rompen
        if ref not in REFERENCIAS_EXCEPCION
    ]

    if not referencias_indebidas:
        print("    OK: No existen outliers no autorizados.")
    else:
        fallos.append(
            f"FALLO: Referencias no autorizadas superan el umbral: "
            f"{referencias_indebidas}"
        )

    return fallos

# Test estructural del dataset maestro post-tratamiento

def test_integridad_estructural(df):
    print("\n TEST 2: Integridad Estructural")

    fallos = []

    # 1. Verificar columnas críticas
    columnas_minimas = {"product_id", "FECHA", "PRECIO"}
    faltantes = columnas_minimas - set(df.columns)

    if not faltantes:
        print("    OK: Columnas críticas presentes.")
    else:
        fallos.append(f"FALLO: Faltan columnas críticas: {faltantes}")
        return fallos  # no seguimos si faltan columnas

    # 2. Verificar Nulos en Precio
    nulos = df["PRECIO"].isna().sum()
    if nulos == 0:
        print("    OK: Cero precios nulos.")
    else:
        fallos.append(f"FALLO: Se encontraron {nulos} precios nulos.")

    # 3. Verificar orden lógico de fechas
    orden_ok = (
        df.sort_values(["product_id", "FECHA"])
          .groupby("product_id")["FECHA"]
          .apply(lambda x: x.is_monotonic_increasing)
          .all()
    )

    if orden_ok:
        print("    OK: Orden temporal consistente por referencia.")
    else:
        fallos.append("FALLO: Se detectaron referencias con fechas desordenadas.")

    return fallos

def main():
    print("=== INICIANDO AUDITORÍA DEL DATASET MAESTRO ===")
    df = cargar_datos()
    
    errores_volatilidad = test_volatilidad(df)
    errores_estructura = test_integridad_estructural(df)
    
    todos_errores = errores_volatilidad + errores_estructura
    
    print("\n" + "="*40)
    if not todos_errores:
        print(" RESULTADO FINAL: PASSED (Aprobado)")
        print("   El dataset está limpio, estructurado y respeta las reglas de negocio.")
    else:
        print(" RESULTADO FINAL: FAILED (Falló)")
        print("   Se encontraron los siguientes problemas:")
        for e in todos_errores:
            print(f"   - {e}")
    print("="*40)


if __name__ == "__main__":
    main()