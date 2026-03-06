import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
import os
from pathlib import Path
from statsmodels.tsa.stattools import ccf
from datetime import datetime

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

# Rutas de Archivos
RUTA_EXTERNAS = BASE_DIR / "data" / "external"

def obtener_rango_fechas_necesario():
    """
    Detecta automáticamente el rango de fechas procesado por el ETL anterior.
    """
    print("0. Detectando rango de fechas en base de datos...")
    query = 'SELECT MIN("FECHA"), MAX("FECHA") FROM dataset_maestro_sin_externas_portafolio'
    with ENGINE.connect() as conn:
        result = conn.execute(text(query)).fetchone()
        f_min, f_max = pd.to_datetime(result[0]), pd.to_datetime(result[1])
    return f_min, f_max

def cargar_externas(f_min_objetivo, f_max_objetivo):
    print("1. Cargando y Estandarizando Variables Externas...")
    
    # 1. TRM
    df_trm = pd.read_excel(RUTA_EXTERNAS / "4_Serie_historica_TRM.xlsx")
    df_trm = df_trm.rename(columns={df_trm.columns[0]: 'FECHA', 'Trm': 'TRM'})
    df_trm['FECHA'] = pd.to_datetime(df_trm['FECHA'])
    df_trm = df_trm.set_index('FECHA').resample('MS')['TRM'].mean().reset_index()

    # 2. FBX
    df_fbx = pd.read_excel(RUTA_EXTERNAS / "FBX.xlsx")
    df_fbx.columns = ['FECHA', 'FBX']
    df_fbx['FECHA'] = pd.to_datetime(df_fbx['FECHA']) + pd.offsets.MonthBegin(0)

    # 3. PPI
    df_ppi = pd.read_excel(RUTA_EXTERNAS / "PCU33633363.xlsx", sheet_name=1)
    df_ppi.columns = ['FECHA', 'PPI_USA']
    df_ppi['FECHA'] = pd.to_datetime(df_ppi['FECHA']) + pd.offsets.MonthBegin(0)

    # 4. IPC
    df_ipc = pd.read_excel(RUTA_EXTERNAS / "IPC.xlsx")
    df_ipc.columns = df_ipc.columns.str.upper().str.strip()
    df_ipc['FECHA'] = pd.to_datetime(df_ipc['FECHA']).apply(lambda x: x.replace(day=1))

    # 5. VENTAS (CARGA DINÁMICA POR MARCA Y RELLENO DINÁMICO)
    archivos_ventas = list(RUTA_EXTERNAS.glob("Historico_Ventas_*.xlsx"))

    if len(archivos_ventas) == 0:
        raise FileNotFoundError(
            f"No se encontró ningún archivo que empiece por 'Historico_Ventas_' en {RUTA_EXTERNAS}"
        )

    if len(archivos_ventas) > 1:
        raise ValueError(
            f"Se encontraron múltiples archivos de ventas: {archivos_ventas}. "
            "Debe existir solo uno en la carpeta."
        )

    ruta_ventas = archivos_ventas[0]
    print(f"Archivo de ventas detectado: {ruta_ventas.name}")

    df_ventas_raw = pd.read_excel(ruta_ventas)
    df_ventas_raw["FECHA"] = pd.to_datetime(df_ventas_raw["FECHA"])

    # Creamos calendario completo basado en lo que necesita la DB
    df_ventas = pd.DataFrame({'FECHA': pd.date_range(start='2020-01-01', end=f_max_objetivo, freq='MS')})
    df_ventas = df_ventas.merge(df_ventas_raw, on='FECHA', how='left')
    
    # Si el Excel de ventas no llega hasta 2026, proyectamos el último valor
    df_ventas['VENTAS'] = df_ventas['VENTAS'].ffill().bfill()

    # UNIÓN DINÁMICA FINAL
    df_macro = pd.DataFrame({'FECHA': pd.date_range(start='2020-01-01', end=f_max_objetivo, freq='MS')})

    for df_temp in [df_trm, df_fbx, df_ppi, df_ipc, df_ventas]:
        df_macro = df_macro.merge(df_temp, on='FECHA', how='left')

    # Relleno de seguridad para todas las macro
    df_macro = df_macro.sort_values('FECHA').ffill().bfill()
    
    print(f"    -> Macroeconomía alineada (2020 a {f_max_objetivo.date()}): {len(df_macro)} meses.")
    return df_macro

def calcular_lags_optimos(df_macro):
    print("2. Calculando Lags Óptimos (CCF Automática)...")
    query = 'SELECT "FECHA", "PRECIO" FROM dataset_maestro_sin_externas_portafolio'
    df_precios = pd.read_sql(text(query), con=ENGINE)
    df_precios['FECHA'] = pd.to_datetime(df_precios['FECHA'])
    df_target = df_precios.groupby('FECHA')['PRECIO'].sum().reset_index()
    
    df_analysis = df_target.merge(df_macro, on='FECHA', how='inner')
    target_diff = df_analysis['PRECIO'].diff().fillna(0)
    
    variables = ['TRM', 'FBX', 'PPI_USA', 'IPC', 'VENTAS']
    lags_dict = {}
    
    for var in variables:
        feat_diff = df_analysis[var].diff().fillna(0)
        ccf_vals = ccf(target_diff, feat_diff, adjusted=False)
        best_lag = np.argmax(np.abs(ccf_vals[:13]))
        lags_dict[var] = best_lag
        print(f"    -> {var}: Lag detectado {best_lag} meses.")
        
    return lags_dict

def procesar_negociaciones():
    print("3. Procesando Eventos de Negociación...")
    try:
        df_neg = pd.read_excel(RUTA_EXTERNAS / "Referencias_Negociadas.xlsx")
        df_neg['alternative_product_id'] = df_neg['alternative_product_id'].astype(str).str.strip()
        df_neg['FECHA'] = pd.to_datetime({
            'year': df_neg['Año Negociación'], 
            'month': df_neg['Mes Negociación'], 
            'day': 1
        })
        
        df_eventos = df_neg[['FECHA', 'alternative_product_id']].drop_duplicates()
        df_eventos['EVENTO_NEGOCIACION'] = 1
        df_eventos = df_eventos.rename(columns={'alternative_product_id': 'product_id'})
        return df_eventos
    except Exception as e:
        print(f" No se pudo cargar negociaciones: {e}.")
        return pd.DataFrame(columns=['FECHA', 'product_id', 'EVENTO_NEGOCIACION'])

def main():
    # 0. Sincronización
    f_min_req, f_max_req = obtener_rango_fechas_necesario()

    # 1. Macroeconomía (Ahora lee Ventas desde Excel)
    df_macro = cargar_externas(f_min_req, f_max_req)
    
    # 2. Lags
    df_features = df_macro.copy()
    lags_config = calcular_lags_optimos(df_macro)
    
    print("4. Aplicando Transformaciones (Diff + Lag)...")
    for col, lag in lags_config.items():
        col_diff = df_macro[col].diff()
        col_name = f"{col}_DIFF_LAG{lag}"
        df_features[col_name] = col_diff.shift(lag)
    
    # 3. Negociaciones
    df_neg = procesar_negociaciones()
    
    # 4. Unir con Tabla Maestra
    print("5. Cruzando con Tabla Maestra...")
    query_precios = 'SELECT * FROM dataset_maestro_sin_externas_portafolio'
    df_precios = pd.read_sql(text(query_precios), con=ENGINE)
    df_precios['FECHA'] = pd.to_datetime(df_precios['FECHA'])
    df_precios['product_id'] = df_precios['product_id'].astype(str).str.strip()
    
    df_final = df_precios.merge(df_features, on='FECHA', how='left')
    df_final = df_final.merge(df_neg, on=['FECHA', 'product_id'], how='left')
    df_final['EVENTO_NEGOCIACION'] = df_final['EVENTO_NEGOCIACION'].fillna(0).astype(int)
    
    df_final = df_final.sort_values(['product_id', 'FECHA'])

    # Rellenar SOLO variables exógenas
    cols_exogenas = [
       c for c in df_final.columns
       if c not in ['product_id', 'FECHA', 'PRECIO']
    ]

    df_final[cols_exogenas] = (
    df_final[cols_exogenas]
    .groupby(df_final['product_id'])
    .ffill()
    .bfill()
)

    
    # 5. Guardar
    nombre_tabla = "dataset_completo_con_externas_portafolio"
    print(f" Guardando tabla final: {nombre_tabla}...")
    df_final.to_sql(nombre_tabla, con=ENGINE, if_exists='replace', index=False)
    
    print(" Ingeniería de Características completada con éxito")

if __name__ == "__main__":
    main()