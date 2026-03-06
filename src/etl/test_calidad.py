import pandas as pd
import os
from pathlib import Path

# --- CONFIGURACIÓN DE RUTAS ---
BASE_DIR = Path(__file__).resolve().parent.parent.parent
RUTA_PROCESADOS = BASE_DIR / "data" / "processed"

DATASETS_A_AUDITAR = {
    "dataset_sin_externas_portafolio": RUTA_PROCESADOS / "dataset_sin_externas_portafolio.csv",
    "dataset_referencias_nuevas": RUTA_PROCESADOS / "dataset_referencias_nuevas.csv"
}

ERRORES_CRITICOS_ROBUSTAS = 0
ERRORES_CRITICOS_CRITICAS = 0



def auditar_archivo(ruta_csv, nombre_dataset):

    es_robusto = "sin_externas_portafolio" in nombre_dataset

    print(f"\n--- AUDITANDO: {nombre_dataset} ---")
    print(f"Buscando en: {ruta_csv}")
    
    if not ruta_csv.exists():
        print(" EL ARCHIVO NO EXISTE.")
        return

    try:
        df = pd.read_csv(ruta_csv)
    except Exception as e:
        print(f" ERROR LEYENDO CSV: {e}")
        return
    
    # 1. Descripción
    if 'description' in df.columns:
        sin_desc = df[df['description'] == "SIN DESCRIPCION"]
        if len(sin_desc) == 0:
            print(" PRUEBA DESCRIPCIÓN: OK")
        else:
            print(f" ERROR: {len(sin_desc)} filas sin descripción.")
        if es_robusto:
            global ERRORES_CRITICOS_ROBUSTAS
            ERRORES_CRITICOS_ROBUSTAS += 1
        else:
            global ERRORES_CRITICOS_CRITICAS
            ERRORES_CRITICOS_CRITICAS += 1
    else:
        print(" ERROR CRÍTICO: Falta columna description.")
        if es_robusto:
            ERRORES_CRITICOS_ROBUSTAS += 1
        else:
            ERRORES_CRITICOS_CRITICAS += 1

    # 2. Nulos
    if 'PRECIO' in df.columns:
        nulos = df['PRECIO'].isna().sum()

        if nulos == 0:
            print(" PRUEBA NULOS: OK")
        else:
            if "referencias_nuevas" in nombre_dataset:
                print(f" INFO: {nulos} precios nulos en dataset de referencias críticas (esperado).")
            else:
                print(f" WARNING: {nulos} precios nulos en dataset robusto.")
    else:
        print(" ERROR CRÍTICO: Falta columna PRECIO.")
        if es_robusto:
            ERRORES_CRITICOS_ROBUSTAS += 1
        else:
            ERRORES_CRITICOS_CRITICAS += 1


    # 3. Validación temporal
    if 'FECHA' in df.columns:
        df['FECHA'] = pd.to_datetime(df['FECHA'], errors='coerce')
        if df['FECHA'].isna().any():
           print(" ERROR: Existen fechas inválidas.")
           if es_robusto:
            ERRORES_CRITICOS_ROBUSTAS += 1
           else:
            ERRORES_CRITICOS_CRITICAS += 1

        else:
           print(f" RANGO FECHAS: {df['FECHA'].min().date()} → {df['FECHA'].max().date()}")
    else:
        print(" ERROR CRÍTICO: Falta columna FECHA.")
        if es_robusto:
            ERRORES_CRITICOS_ROBUSTAS += 1
        else:
            ERRORES_CRITICOS_CRITICAS += 1

if ERRORES_CRITICOS_ROBUSTAS > 0:
    print(
        f"\n TEST DE CALIDAD FALLÓ: "
        f"{ERRORES_CRITICOS_ROBUSTAS} errores críticos en referencias robustas."
    )
    exit(1)
else:
    print(
        "\n TEST DE CALIDAD SUPERADO "
        "(errores en referencias críticas no bloqueantes)."
    )

