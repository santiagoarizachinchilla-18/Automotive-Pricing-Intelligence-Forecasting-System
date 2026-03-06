import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
import os
from pathlib import Path
import warnings
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment

#---------------------------------------
#          CONFIGURACIÓN
#---------------------------------------
warnings.filterwarnings("ignore")
BASE_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(BASE_DIR / ".env")

# Conexión DB
ENGINE = create_engine(f"postgresql+psycopg2://{os.getenv('DB_USER')}:{os.getenv('DB_PASS')}@{os.getenv('DB_HOST')}:{os.getenv('DB_PORT')}/{os.getenv('DB_NAME')}")

# Rutas
INPUT_META_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "data" / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --- PARÁMETROS DINÁMICOS ---
# Define aquí el año o etiqueta sobre el cual se está trabajando para los nombres de archivos/tablas
ANIO_TARGET = "2026" 
archivos_meta = list(INPUT_META_DIR.glob("Variaciones_Portafolio_Completo_*.xlsx"))

if len(archivos_meta) != 1:
    raise ValueError("Debe existir exactamente un archivo Variaciones_Portafolio_Completo_*.xlsx")

ruta_meta = archivos_meta[0]

def cargar_metadata_drive():
    """Carga metadata, normaliza nombres y ELIMINA DUPLICADOS."""

    # 1. Buscar archivo dinámicamente
    archivos_meta = list(INPUT_META_DIR.glob("Variaciones_Portafolio_Completo_*.xlsx"))

    if len(archivos_meta) == 0:
        raise FileNotFoundError(
            f"No se encontró archivo Variaciones_Portafolio_Completo_*.xlsx en {INPUT_META_DIR}"
        )

    if len(archivos_meta) > 1:
        raise ValueError(
            f"Se encontraron múltiples archivos de metadata: {archivos_meta}. "
            "Debe existir solo uno."
        )

    ruta = archivos_meta[0]
    print(f"1. Cargando metadata: {ruta.name}...")

    # 2. Detectar marca automáticamente
    marca_detectada = ruta.stem.split("_")[-1].lower()

    try:
        df = pd.read_excel(ruta)
        df.columns = df.columns.str.strip()

        mapa = {} # (Nombres ligeramente cambiados para preservar privacidad)
        for col in df.columns:
            c_up = col.upper()
            if 'product_id' in c_up:
                mapa[col] = 'product_id'
            elif 'NOMBRE' in c_up or 'MATERIAL' in c_up:
                mapa[col] = 'product_name'
            elif 'ROTACI' in c_up and 'CONSUMO' not in c_up:
                mapa[col] = 'inventory_turnover'
            elif 'LINEA' in c_up:
                mapa[col] = 'product_category'
            elif 'PARTICIPA' in c_up:
                mapa[col] = 'portfolio_weight'

        df = df.rename(columns=mapa)

        df['product_id'] = df['product_id'].astype(str).str.strip()

        cols_finales = ['product_id'] + [
            c for c in ['product_name', 'inventory_turnover', 'product_category', 'portfolio_weight']
            if c in df.columns
        ]

        df_unique = df[cols_finales].drop_duplicates(subset='product_id', keep='first')

        print(f"   -> Metadata cargada: {len(df_unique)} refs únicas.")
        print(f"   -> Marca detectada: {marca_detectada}")

        return df_unique, marca_detectada

    except Exception as e:
        print(f" Error metadata: {e}. Se usará base vacía.")
        return pd.DataFrame(columns=['product_id']), marca_detectada



def generar_hoja_resumen(df, denominador, lista_meses_prediccion):
    """
    Replica la estructura de 3 bloques (Sube, Baja, Neutro) + Variación General.
    Ahora recibe 'lista_meses_prediccion' dinámicamente.
    """
    total_pred = len(df)
    cols_meses = lista_meses_prediccion + ['Semestre']
    
    stats = {m: {'inc_n':0, 'inc_v':0, 'dec_n':0, 'dec_v':0, 'neu_n':0} for m in cols_meses}
    
    # 1. Cálculos Mensuales
    for mes in lista_meses_prediccion:
        # Buscar columna VAR. El script anterior genera VAR_YYYY-MM
        col_var = f"VAR_{mes}" 
            
        if col_var in df.columns:
            vals = df[col_var]
            mask_inc = vals > 0.001
            mask_dec = vals < -0.001
            mask_neu = (vals >= -0.001) & (vals <= 0.001)
            
            stats[mes]['inc_n'] = mask_inc.sum()
            stats[mes]['dec_n'] = mask_dec.sum()
            stats[mes]['neu_n'] = mask_neu.sum()
            stats[mes]['inc_v'] = vals[mask_inc].mean() if mask_inc.any() else 0
            stats[mes]['dec_v'] = vals[mask_dec].mean() if mask_dec.any() else 0
            
    # 2. Cálculos Semestrales (Acumulados)
    if 'VAR_SEMESTRAL' in df.columns:
        vals_s = df['VAR_SEMESTRAL']
        mask_inc = vals_s > 0.001
        mask_dec = vals_s < -0.001
        mask_neu = (vals_s >= -0.001) & (vals_s <= 0.001)
        
        stats['Semestre']['inc_n'] = mask_inc.sum()
        stats['Semestre']['dec_n'] = mask_dec.sum()
        stats['Semestre']['neu_n'] = mask_neu.sum()
        stats['Semestre']['inc_v'] = vals_s[mask_inc].mean() if mask_inc.any() else 0
        stats['Semestre']['dec_v'] = vals_s[mask_dec].mean() if mask_dec.any() else 0

    # 3. Construir Filas
    rows = []
    # Bloque Incremento
    rows.append(['Total Refs Portafolio Completo'] + [denominador]*7)
    rows.append(['Total Refs Portafolio Predicción'] + [total_pred]*7)
    rows.append(['Total Refs con Incremento de precio'] + [stats[m]['inc_n'] for m in cols_meses])
    rows.append(['Cobertura Portafolio Completo'] + [stats[m]['inc_n']/denominador for m in cols_meses])
    rows.append(['Variación Promedio Portafolio Predicción'] + [stats[m]['inc_v'] for m in cols_meses])
    rows.append(['']*8); rows.append(['']*8)
    
    # Bloque Disminución
    rows.append(['Total Refs Portafolio Completo'] + [denominador]*7)
    rows.append(['Total Refs Portafolio Predicción'] + [total_pred]*7)
    rows.append(['Total Refs con Disminución de precio'] + [stats[m]['dec_n'] for m in cols_meses])
    rows.append(['Cobertura Portafolio Completo'] + [stats[m]['dec_n']/denominador for m in cols_meses])
    rows.append(['Variación Promedio Portafolio Predicción'] + [stats[m]['dec_v'] for m in cols_meses])
    rows.append(['']*8); rows.append(['']*8)
    
    # Bloque Neutro
    rows.append(['Total Refs Portafolio Completo'] + [denominador]*7)
    rows.append(['Total Refs Portafolio Predicción'] + [total_pred]*7)
    rows.append(['Total Refs sin cambios'] + [stats[m]['neu_n'] for m in cols_meses])
    rows.append(['Cobertura Portafolio Completo'] + [stats[m]['neu_n']/denominador for m in cols_meses])
    
    # Ajustar columnas si hay más o menos de 6 meses (dinámico)
    cols_header = ['Concepto'] + cols_meses
    # Si las filas generadas tienen más columnas que el header (o viceversa), pandas se quejará
    # Aquí asumimos estructura estándar, pero si cambia el horizonte, esto se adapta
    
    return pd.DataFrame(rows, columns=cols_header)

def formatear_hoja(ws, df, es_resumen=False, activar_filtros=False):
    """Estilos Azul + Formatos + Filtros"""
    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
    
    # Encabezados
    for cell in ws[1]:
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center")
    
    if activar_filtros: ws.auto_filter.ref = ws.dimensions

    # Anchos
    ws.column_dimensions['A'].width = 40 if es_resumen else 15
    for col_idx in range(2, ws.max_column + 1):
        ws.column_dimensions[ws.cell(1, col_idx).column_letter].width = 15
        
    # Formatos
    for row in range(2, ws.max_row + 1):
        for col in range(1, ws.max_column + 1):
            cell = ws.cell(row, col)
            val = cell.value
            
            if es_resumen:
                concepto = str(ws.cell(row, 1).value)
                if col > 1 and isinstance(val, (int, float)):
                    if 'Cobertura' in concepto or 'Variación' in concepto:
                        cell.number_format = '0.00%'
                    else: cell.number_format = '#,##0'
            else:
                c_name = str(df.columns[col-1]).upper()
                if 'PRECIO' in c_name: cell.number_format = '"$"#,##0'
                elif 'VAR' in c_name or 'portfolio_weight' in c_name: cell.number_format = '0.00%'

def procesar_grupo(nombre_grupo, query_sql, nombre_archivo_salida, df_meta):
    print(f"\n--- PROCESANDO: {nombre_grupo} ---")
    
    # 1. Cargar y Limpiar Duplicados en Predicciones
    # Se usa text() para compatibilidad con SQLAlchemy moderno
    df = pd.read_sql(text(query_sql), con=ENGINE)
    df['product_id'] = df['product_id'].astype(str).str.strip()
    
    if df['product_id'].duplicated().any():
        df = df.drop_duplicates(subset='product_id', keep='first')
        
    if 'MODELO_GANADOR' in df.columns: df = df.rename(columns={'MODELO_GANADOR': 'MODELO'})
    if 'SARIMAX' in df['MODELO'].values: df['MODELO'] = df['MODELO'].replace('SARIMAX', 'ARIMAX')

    # 2. Enriquecer (Cruce Limpio)
    df = df.merge(df_meta, on='product_id', how='left')
    for c in ['product_name', 'inventory_turnover', 'product_category']:
        if c in df.columns: df[c] = df[c].fillna('NO DISPONIBLE')

    # 3. DETECCIÓN DINÁMICA DE COLUMNAS DE PRECIO
    # Buscamos todas las columnas que empiecen por 'PRECIO_'
    # Asumimos que vienen ordenadas cronológicamente desde la DB (Base -> Mes 1 -> Mes 2 ...)
    all_price_cols = [c for c in df.columns if c.startswith('PRECIO_')]
    
    if not all_price_cols:
        print(" [!] ERROR: No se encontraron columnas de PRECIO_ en la tabla.")
        return

    col_base = all_price_cols[0]  # El primer precio es el histórico (ej: DIC_25)
    cols_prediccion = all_price_cols[1:] # El resto son las predicciones
    
    # Extraemos los nombres de los meses (ej: '2026-01' de 'PRECIO_2026-01')
    meses_detectados = [c.replace('PRECIO_', '') for c in cols_prediccion]
    
    print(f"   -> Base detectada: {col_base}")
    print(f"   -> Meses predicción detectados: {meses_detectados}")

    # 4. Calcular Variaciones Dinámicamente
    cols_vars = []
    
    # Iteramos sobre todas las columnas de precio (desde la segunda vs la primera, etc.)
    for i in range(1, len(all_price_cols)):
        col_act = all_price_cols[i]
        col_ant = all_price_cols[i-1]
        
        # Nombre del mes actual para la variable VAR
        mes_suffix = col_act.replace('PRECIO_', '')
        col_var = f"VAR_{mes_suffix}"
        
        df[col_var] = (df[col_act] / df[col_ant]) - 1
        df[col_var] = df[col_var].fillna(0)
        cols_vars.append(col_var)
            
    # Variación Semestral / Total (Último mes vs Base Inicial)
    if len(cols_prediccion) > 0:
        col_final = cols_prediccion[-1]
        df['VAR_SEMESTRAL'] = (df[col_final] / df[col_base]) - 1
        df['VAR_SEMESTRAL'] = df['VAR_SEMESTRAL'].fillna(0)
        cols_vars.append('VAR_SEMESTRAL')

    # 5. Construir Hojas
    cols_meta = ['product_id', 'product_name', 'inventory_turnover', 'product_category', 'MODELO']
    if 'MAPE_TEST' in df.columns: cols_meta.append('MAPE_TEST')
    
    # Validar que columnas existan
    cols_meta = [c for c in cols_meta if c in df.columns]
    
    # Hoja 1: Consolidado
    df_h1 = df[cols_meta + all_price_cols + cols_vars].copy()
    # Hoja 2: Precios
    df_h2 = df[cols_meta + all_price_cols].copy()
    # Hoja 3: Porcentajes
    # Incluimos col_base para referencia visual
    df_h3 = df[cols_meta + [col_base] + cols_vars].copy()
    
    # Hoja 4: Resumen (Pasamos los meses detectados dinámicamente)
    denom = df_meta['product_id'].nunique()
    df_h4 = generar_hoja_resumen(df, denom, meses_detectados)
    
    # Hoja 5: Tabla_Interactiva
    df_h5 = df[cols_meta + all_price_cols + cols_vars].copy()

    # 6. Exportar
    ruta_out = OUTPUT_DIR / nombre_archivo_salida
    print(f"   -> Generando Excel: {ruta_out.name}")
    
    with pd.ExcelWriter(ruta_out, engine='openpyxl') as writer:
        df_h1.to_excel(writer, sheet_name='Consolidado_Pronostico', index=False)
        df_h2.to_excel(writer, sheet_name='Variacion_Precios', index=False)
        df_h3.to_excel(writer, sheet_name='Variacion_Porcentual', index=False)
        df_h4.to_excel(writer, sheet_name='Resumen', index=False) # El índice se maneja interno en la función
        df_h5.to_excel(writer, sheet_name='Tabla_Interactiva', index=False)
        
        # Formatos
        formatear_hoja(writer.sheets['Consolidado_Pronostico'], df_h1)
        formatear_hoja(writer.sheets['Variacion_Precios'], df_h2)
        formatear_hoja(writer.sheets['Variacion_Porcentual'], df_h3)
        formatear_hoja(writer.sheets['Resumen'], df_h4, es_resumen=True)
        formatear_hoja(writer.sheets['Tabla_Interactiva'], df_h5, activar_filtros=True)

    print(f" OK. Filas hoja maestra: {len(df_h1)}")

def main():
    print(" INICIANDO REPORTE FINAL ...")
    df_meta, marca = cargar_metadata_drive()
    
    # Nombres de tablas y archivos basados en ANIO_TARGET
    tabla_portafolio = f"prediccion_precios_portafolio_{marca}_{ANIO_TARGET}"
    tabla_nuevas = f"prediccion_precios_referencias_nuevas_{ANIO_TARGET}"

    
    archivo_portafolio = f"Reporte_Pronostico_Portafolio_{ANIO_TARGET}.xlsx"
    archivo_nuevas = f"Reporte_Pronostico_Nuevas_{ANIO_TARGET}.xlsx"
    
    procesar_grupo("Portafolio Robusto", f"SELECT * FROM {tabla_portafolio}", archivo_portafolio, df_meta)
    procesar_grupo("Referencias Nuevas", f"SELECT * FROM {tabla_nuevas}", archivo_nuevas, df_meta)
    
    print("\n PROCESO FINALIZADO.")

if __name__ == "__main__":
    main()