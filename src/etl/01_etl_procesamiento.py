import os
import pandas as pd
import numpy as np
import re
from pathlib import Path
from dotenv import load_dotenv
from datetime import datetime

def obtener_fecha_corte_desde_datos(df_raw):
    """
    Retorna el primer día del mes más reciente
    presente en los datos crudos.
    """
    if df_raw.empty:
        raise ValueError("No hay datos crudos para determinar fecha de corte.")

    fecha_max = pd.to_datetime(df_raw['FECHA']).max()
    return fecha_max.replace(day=1)


# --- CONFIGURACIÓN DE RUTAS ---
# Base: Proyecto_Publico_Pronostico_Precios (3 niveles arriba de src/etl)
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Rutas de Insumos
RUTA_DATOS_RAW = BASE_DIR / "data" / "raw" / "01_datos_raw"
archivos_portafolio = list((BASE_DIR / "data" / "raw").glob("Lista_Refs_Portafolio_*.xlsx"))

if len(archivos_portafolio) != 1:
    raise ValueError("Debe existir exactamente un archivo Lista_Refs_Portafolio_*.xlsx")

RUTA_ARCHIVO_PORTAFOLIO = archivos_portafolio[0]

ARCHIVO_ENV = BASE_DIR / ".env"

# Rutas de Salida (Procesados)
RUTA_PROCESADOS = BASE_DIR / "data" / "processed"
os.makedirs(RUTA_PROCESADOS, exist_ok=True)

FILE_ARIMAX = RUTA_PROCESADOS / "dataset_sin_externas_portafolio.csv"
FILE_NUEVAS = RUTA_PROCESADOS / "dataset_referencias_nuevas.csv"

# Cargar variables de entorno
load_dotenv(ARCHIVO_ENV)

# Columnas y Configuración
COL_REF_EXCEL = "product_id" # Nombres exactos privados
COL_PRECIO_EXCEL = "PRECIO"
COL_REF_PORTAFOLIO = "alternative_product_id" # Nombres exactos privados
COL_DESC_PORTAFOLIO = "product_name" # Nombres exactos privados

# --- CONFIGURACIÓN DE TIEMPO ---

MESES_MAPA = {
    "Enero": 1, "Febrero": 2, "Marzo": 3, "Abril": 4,
    "Mayo": 5, "Junio": 6, "Julio": 7, "Agosto": 8,
    "Septiembre": 9, "Octubre": 10, "Noviembre": 11, "Diciembre": 12
}

def limpiar_codigo_referencia(serie_pandas):
    """
    Estandariza códigos de referencia: Mayúsculas y solo alfanuméricos.
    """
    return serie_pandas.astype(str).str.upper().str.replace(r'[^A-Z0-9]', '', regex=True)

def cargar_datos_portafolio():
    """
    Carga el archivo maestro de product_id (Lista_Refs_Portafolio_Chevrolet.xlsx)
    """
    print(f"--- Cargando portafolio maestro ---")
    if not RUTA_ARCHIVO_PORTAFOLIO.exists():
        print(f"[ERROR] No se encuentra el archivo de portafolio en: {RUTA_ARCHIVO_PORTAFOLIO}")
        return None

    try:
        df_target = pd.read_excel(RUTA_ARCHIVO_PORTAFOLIO, dtype=str)
        cols = df_target.columns
        col_ref = next((c for c in cols if 'product_id' in str(c).upper() or 'MATERIAL' in str(c).upper()), COL_REF_PORTAFOLIO)
        
        df_target['product_id'] = limpiar_codigo_referencia(df_target[col_ref])
        
        if COL_DESC_PORTAFOLIO in cols:
            df_target['description'] = df_target[COL_DESC_PORTAFOLIO].str.strip().str.upper()
        else:
            df_target['description'] = "SIN DESCRIPCION"
        
        df_final = df_target[['product_id', 'description']].drop_duplicates(subset=['product_id'])
        print(f"--> Product IDs maestros cargados: {len(df_final)}")
        return df_final

    except Exception as e:
        print(f"[ERROR] Falló la carga del portafolio: {e}")
        return None

def procesar_archivos(lista_refs_validas):
    """
    Realiza el barrido de carpetas y consolida la información de precios.
    """
    print("\n--- Iniciando Barrido de Archivos (Data Raw) ---")
    data_acumulada = []
    archivos_leidos = 0
    
    for root, dirs, files in os.walk(RUTA_DATOS_RAW):
        for file in files:
            if not file.endswith(('.xls', '.xlsx')):
                continue
            
            print(f"--> Leyendo: {file} ...", end="\r")
            
            filepath = os.path.join(root, file)
            path_obj = Path(filepath)
            
            # Extraer año y mes de la ruta de carpetas
            partes = path_obj.parts
            anio = next((p for p in partes if p.isdigit() and len(p) == 4), None)
            mes = next((p for p in partes if p in MESES_MAPA), None)
            
            if not anio or not mes:
                continue 
            
            try:
                df = pd.read_excel(filepath, dtype=str)
                df.columns = df.columns.str.strip().str.upper()
                
                if COL_REF_EXCEL not in df.columns or COL_PRECIO_EXCEL not in df.columns:
                    continue

                df = df.rename(columns={COL_REF_EXCEL: 'product_id', COL_PRECIO_EXCEL: 'PRECIO'})
                df['product_id'] = limpiar_codigo_referencia(df['product_id'])
                df['PRECIO'] = pd.to_numeric(df['PRECIO'], errors='coerce')
                df = df.dropna(subset=['PRECIO'])
                
                # Filtrar solo lo que está en el portafolio maestro
                df = df[df['product_id'].isin(lista_refs_validas)].copy()
                
                if not df.empty:
                    df['FECHA'] = pd.Timestamp(year=int(anio), month=MESES_MAPA[mes], day=1)
                    df['ts_mod'] = os.path.getmtime(filepath)
                    data_acumulada.append(df)
                    archivos_leidos += 1
            except Exception:
                continue

    print(f"\n--> Archivos procesados exitosamente: {archivos_leidos}")
    
    if not data_acumulada:
        return pd.DataFrame()
    
    df_raw = pd.concat(data_acumulada)
    df_raw = df_raw.sort_values(['FECHA', 'ts_mod'])
    df_dedup = df_raw.drop_duplicates(subset=['product_id', 'FECHA'], keep='last')
    
    print(f"--> Total registros crudos (deduplicados): {len(df_dedup)}")
    return df_dedup

def generar_dataset_completo(df_raw, df_maestro, fecha_corte_raw):
    """
    Crea el esqueleto de tiempo, une los datos y proyecta el último precio
    hasta la fecha actual.
    """
    print("\n--- Rellenando Huecos y Sincronizando Fechas (FFILL) ---")
    
    # LÓGICA DINÁMICA DE FECHA FINAL
    fecha_hoy_real = pd.Timestamp(datetime.now()).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    
    # El dataset llegará hasta la fecha más lejana entre: 
    # 1. Los datos crudos, 2. El mes actual de ejecución
    fecha_fin_efectiva = max(fecha_corte_raw, fecha_hoy_real)

    # 1. Crear Esqueleto temporal completo
    fecha_inicio = df_raw['FECHA'].min()
    fechas = pd.date_range(start=fecha_inicio, end=fecha_fin_efectiva, freq='MS')

    print(f"--> Fecha de inicio detectada en datos: {fecha_inicio.date()}")
    print(f"--> Último dato detectado: {fecha_corte_raw.date()}")
    print(f"--> Fecha hoy (ejecución): {fecha_hoy_real.date()}")
    print(f"--> Dataset se extenderá hasta: {fecha_fin_efectiva.date()}")

    refs = df_maestro['product_id'].unique()
    idx = pd.MultiIndex.from_product([refs, fechas], names=['product_id', 'FECHA'])
    df_esqueleto = pd.DataFrame(index=idx).reset_index()
    
    # 2. Unir datos reales y descripciones del maestro
    df_merged = pd.merge(df_esqueleto, df_raw[['product_id', 'FECHA', 'PRECIO']], on=['product_id', 'FECHA'], how='left')
    df_merged = pd.merge(df_merged, df_maestro, on='product_id', how='left')
    
    # 3. Relleno de Precios (Proyección hacia el futuro)
    df_merged = df_merged.sort_values(['product_id', 'FECHA'])
    
    # Forward Fill: Por ejemplo, si el dato llega a Oct 2025, copia ese precio a los meses posteriores
    df_merged['PRECIO'] = df_merged.groupby('product_id')['PRECIO'].ffill()
    
    return df_merged

def segmentar_y_guardar(df_lleno, df_crudo):
    """
    Separa referencias robustas de las críticas basándose en datos REALES (crudos).
    """
    print("\n--- Segmentación y Exportación de Resultados ---")
    
    # Usamos df_crudo para la auditoría (ignora meses proyectados artificialmente)
    if not df_crudo.empty:
        historia = df_crudo.groupby('product_id')['FECHA'].nunique()
        refs_sin_datos = set(df_lleno['product_id']) - set(df_crudo['product_id'])
    else:
        historia = pd.Series(dtype=int)
        refs_sin_datos = set(df_lleno['product_id'])

    # Referencias con menos de 12 meses de historia REAL
    refs_criticas = historia[historia < 12].index.tolist()
    refs_criticas.extend(list(refs_sin_datos))
    
    print(f"Total Referencias Analizadas: {df_lleno['product_id'].nunique()}")
    print(f" Referencias Robustas (>=12 meses reales): {df_lleno['product_id'].nunique() - len(refs_criticas)}")
    print(f" Referencias Críticas (<12 meses o sin datos): {len(refs_criticas)}")
    
    # Separar Datasets
    df_arimax = df_lleno[~df_lleno['product_id'].isin(refs_criticas)].copy()
    df_nuevas = df_lleno[df_lleno['product_id'].isin(refs_criticas)].copy()
    
    # Guardar CSVs finales
    print(f"\n1. Generando dataset ARIMAX en: {FILE_ARIMAX}")
    df_arimax.to_csv(FILE_ARIMAX, index=False)
    print(f"   -> Filas totales (incluyendo proyección): {len(df_arimax)}")

    print(f"2. Generando dataset Nuevas en: {FILE_NUEVAS}")
    df_nuevas.to_csv(FILE_NUEVAS, index=False)
    print(f"   -> Filas totales (incluyendo proyección): {len(df_nuevas)}")

if __name__ == "__main__":
    # 1. Cargar Maestros
    df_portafolio = cargar_datos_portafolio()
    
    if df_portafolio is not None:
        lista_refs = df_portafolio['product_id'].tolist()
        
        # 2. Procesar Datos de archivos Excel
        df_crudo = procesar_archivos(lista_refs)
        
        if not df_crudo.empty:
            # 3. Determinar fecha de corte real
            fecha_corte_real = obtener_fecha_corte_desde_datos(df_crudo)

            # 4. Generar dataset extendido y proyectado
            df_lleno = generar_dataset_completo(
                df_crudo, 
                df_portafolio, 
                fecha_corte_real
            )

            # 5. Segmentar y Guardar
            segmentar_y_guardar(df_lleno, df_crudo)
            
            print("\n=== PROCESO ETL FINALIZADO CON ÉXITO ===")
        else:
            print("[ERROR] No se encontraron datos para procesar.")