import os
import zipfile
import shutil
from pathlib import Path

# --- CONFIGURACIÓN DE RUTAS ---
# BASE_DIR = Entrega_proyecto
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Rutas dinámicas
RUTA_ZIPS = BASE_DIR / "data" / "raw"
RUTA_SALIDA = BASE_DIR / "data" / "raw" / "01_datos_raw"

def descomprimir_historicos():
    print(f"--- Iniciando Descompresión desde: {RUTA_ZIPS} ---")
    
    # 1. Validar que existan los ZIPS
    if not RUTA_ZIPS.exists():
        print(f" Error: No existe la carpeta {RUTA_ZIPS}")
        return

    # 2. LIMPIEZA PROFUNDA (Aquí usamos shutil)
    # Si la carpeta de salida ya existe, la borramos completa para evitar mezclar datos viejos
    if os.path.exists(RUTA_SALIDA):
        print(f"   -> Limpiando carpeta de destino existente...")
        shutil.rmtree(RUTA_SALIDA) # Borra todo el contenido recursivamente
    
    # 3. Crear carpeta limpia
    os.makedirs(RUTA_SALIDA)
    print(f"   -> Carpeta creada limpia: {RUTA_SALIDA}")
    
    # 4. Buscar y descomprimir
    archivos_zip = [f for f in os.listdir(RUTA_ZIPS) if f.endswith('.zip')]
    
    if not archivos_zip:
        print(" No encontré archivos .zip en la carpeta data/raw.")
        return

    for archivo in archivos_zip:
        ruta_zip = RUTA_ZIPS / archivo
        print(f"   -> Descomprimiendo: {archivo} ...")
        try:
            with zipfile.ZipFile(ruta_zip, 'r') as zip_ref:
                zip_ref.extractall(RUTA_SALIDA)
        except Exception as e:
            print(f"  Error con {archivo}: {e}")

    print(f"\n Proceso finalizado. Archivos listos en: {RUTA_SALIDA}")

if __name__ == "__main__":
    descomprimir_historicos()