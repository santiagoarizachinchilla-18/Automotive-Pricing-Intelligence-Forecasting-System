import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from dotenv import load_dotenv
import os
from pathlib import Path
import warnings
import time
from math import sqrt

# Modelos y Métricas
import pmdarima as pm
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing, Holt
from sklearn.metrics import mean_squared_error

# Configuración
warnings.filterwarnings("ignore")
BASE_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(BASE_DIR / ".env")

# Conexión DB
DB_USER = os.getenv("DB_USER")
DB_PASS = os.getenv("DB_PASS")
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_NAME = os.getenv("DB_NAME")
ENGINE = create_engine(f"postgresql+psycopg2://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}")
MARCA = os.getenv("MARCA", "generica").lower()

INFLACION_ANUAL_NUEVAS = 0.05 # <-- puedes cambiarlo según escenario

# Rutas de Salida
OUTPUT_DIR = BASE_DIR / "data" / "predictions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Variables Exógenas para ARIMAX
FEATURES_ARIMAX = [
    'TRM_DIFF_LAG0', 'FBX_DIFF_LAG1', 'PPI_USA_DIFF_LAG3', 
    'IPC_DIFF_LAG3', 'VENTAS_DIFF_LAG5', 'EVENTO_NEGOCIACION'
]

# --- REGLAS DE NEGOCIO ---
INFLACION_AGRESIVA = [1.018, 1.012, 1.006, 1.005, 1.005, 1.005] # Enero 1.8% (Anual 23% - Se proyecta para un IPC de 6 a 7%), luego va bajando.

def generar_escenario_macro(df_hist, periods=6):
    """
    Proyecta las variables exógenas (X) hacia el futuro.
    """
    print("   -> Generando escenario macroeconómico dinámico...")

    ultima_fecha_hist = df_hist['FECHA'].max()
    print(f"Última fecha histórica detectada: {ultima_fecha_hist.date()}")

    future_dates = pd.date_range(
        start=ultima_fecha_hist + pd.DateOffset(months=1),
        periods=periods,
        freq='MS'
    )

    print("Fechas futuras generadas automáticamente:")
    print(future_dates)

    # ==========================
    # Preparar histórico macro
    # ==========================

    df_macro = (
        df_hist[['FECHA', 'TRM', 'FBX', 'PPI_USA', 'IPC', 'VENTAS']]
        .drop_duplicates('FECHA')
        .sort_values('FECHA')
        .set_index('FECHA')
    )

    df_future = pd.DataFrame(index=future_dates)

    # ==========================
    # 1. Holt-Winters para TRM, FBX, PPI, VENTAS
    # ==========================

    for col in ['TRM', 'FBX', 'PPI_USA', 'VENTAS']:
        model = ExponentialSmoothing(
            df_macro[col].dropna(),
            trend='add',
            seasonal=None
        ).fit()

        df_future[col] = model.forecast(periods).values

    # ==========================
    # 2. IPC con regla híbrida
    # ==========================

    primer_mes = future_dates[0]
    valor_actual = df_macro['IPC'].iloc[-1]

    if primer_mes.month in [1, 2]:

        print("Aplicando trayectoria inflacionaria agresiva (inicio de año).")

        ipc_simulado = []

        for factor in INFLACION_AGRESIVA[:periods]:
            valor_actual *= factor
            ipc_simulado.append(valor_actual)

        df_future['IPC'] = ipc_simulado

    else:

        print("Aplicando proyección IPC con Holt-Winters.")

        modelo_ipc = ExponentialSmoothing(
            df_macro['IPC'],
            trend='add',
            seasonal=None
        ).fit()

        df_future['IPC'] = modelo_ipc.forecast(periods).values

    # ==========================
    # 3. Evento negociación
    # ==========================

    df_future['EVENTO_NEGOCIACION'] = [1] + [0]*(periods-1)

    # ==========================
    # 4. Recalcular diffs y lags
    # ==========================

    df_combined = pd.concat([df_macro, df_future])

    lags = {'TRM': 0, 'FBX': 1, 'PPI_USA': 3, 'IPC': 3, 'VENTAS': 5}

    df_features = df_combined.copy()

    for col, lag in lags.items():
        df_features[f"{col}_DIFF_LAG{lag}"] = df_features[col].diff().shift(lag)

    return df_features.loc[future_dates]

def pipeline_portafolio_robusto():
    """
    Lógica para las 779 referencias con historia.
    Torneo (Walk-Forward Multi-Step) -> Selección -> Predicción -> Safety Check
    """
    print("\n--- 1. PROCESANDO PORTAFOLIO ROBUSTO (ARIMAX / HOLT / SES) ---")
    
    # 1. Cargar Datos
    df = pd.read_sql("SELECT * FROM dataset_completo_con_externas_portafolio ORDER BY \"product_id\", \"FECHA\"", con=ENGINE)
    df['FECHA'] = pd.to_datetime(df['FECHA'])
    df['product_id'] = df['product_id'].astype(str).str.strip()
    
    # Cortar historia
    fecha_corte = df[df['PRECIO'].notnull()]['FECHA'].max()
    df_hist = df[df['FECHA'] <= fecha_corte].copy()
    
    refs = df_hist['product_id'].unique()
    
    # Preparar X Futuras
    X_future_full = generar_escenario_macro(df_hist)
    
    resultados = []
    
    print(f"   -> Entrenando {len(refs)} referencias...")
    
    for i, ref in enumerate(refs):
        try:
            df_ref = df_hist[df_hist['product_id'] == ref].set_index('FECHA')
            y = df_ref['PRECIO']
            X = df_ref[FEATURES_ARIMAX].fillna(0)
            
            if len(y) < 24: continue 

            # --- A. TORNEO (WALK-FORWARD 3 VENTANAS) ---
            # Estructura para guardar MAPE y RMSE por modelo
            metricas = {
                'ARIMAX': {'mape': [], 'rmse': []}, 
                'HOLT': {'mape': [], 'rmse': []}, 
                'SES': {'mape': [], 'rmse': []}
            }
            horizonte_val = 6
            
            for w in range(3):
                offset = w * 2
                corte = len(y) - horizonte_val - offset
                if corte < 12: break
                
                y_train, y_test = y.iloc[:corte], y.iloc[corte:corte+horizonte_val]
                X_train, X_test = X.iloc[:corte], X.iloc[corte:corte+horizonte_val]
                
                # Evaluar SES
                try:
                    pred = SimpleExpSmoothing(y_train).fit(smoothing_level=0.3, optimized=False).forecast(len(y_test))
                    metricas['SES']['mape'].append(np.mean(np.abs(y_test - pred)/y_test))
                    metricas['SES']['rmse'].append(np.sqrt(mean_squared_error(y_test, pred)))
                except: pass
                
                # Evaluar Holt
                try:
                    pred = Holt(y_train).fit(optimized=True).forecast(len(y_test))
                    metricas['HOLT']['mape'].append(np.mean(np.abs(y_test - pred)/y_test))
                    metricas['HOLT']['rmse'].append(np.sqrt(mean_squared_error(y_test, pred)))
                except: pass
                
                # Evaluar ARIMAX
                try:
                    cols = [c for c in FEATURES_ARIMAX if X_train[c].std() > 0]
                    if not cols:
                        mod = pm.auto_arima(y_train, d=1, max_p=2, max_q=2, seasonal=False, stepwise=True, suppress_warnings=True)
                        pred = mod.predict(n_periods=len(y_test))
                    else:
                        mod = pm.auto_arima(y_train, X=X_train[cols], d=1, max_p=2, max_q=2, seasonal=False, stepwise=True, suppress_warnings=True)
                        pred = mod.predict(n_periods=len(y_test), X=X_test[cols])
                    
                    metricas['ARIMAX']['mape'].append(np.mean(np.abs(y_test - pred)/y_test))
                    metricas['ARIMAX']['rmse'].append(np.sqrt(mean_squared_error(y_test, pred)))
                except: pass

            # Seleccionar Ganador (Basado en promedio de MAPE)
            # Calculamos promedio solo si hay datos, sino penalizamos con 999
            scores_mape = {k: (np.mean(v['mape']) if v['mape'] else 999) for k, v in metricas.items()}
            best_model = min(scores_mape, key=scores_mape.get)
            
            # Regla de Ockham (Si la diferencia es pequeña, prefiere el modelo simple)
            if best_model == 'ARIMAX' and (scores_mape['HOLT'] - scores_mape['ARIMAX'] < 0.02):
                best_model = 'HOLT'
            
            # Recuperar métricas finales del ganador
            final_mape = scores_mape[best_model]
            final_rmse = np.mean(metricas[best_model]['rmse']) if metricas[best_model]['rmse'] else 0

            # --- DEFINIR HORIZONTE RECOMENDADO ---
            # Se recomienda ajustar la lógica para futuras versiones
            if final_mape < 0.10:   # Error < 10%
                horiz_rec = 6
            elif final_mape < 0.20: # Error < 20%
                horiz_rec = 3
            else:                   # Error > 20% (Zona crítica, ir mes a mes)
                horiz_rec = 1       

            # --- B. PREDICCIÓN FINAL ---
            preds_futuras = []
            
            if best_model == 'ARIMAX':
                cols = [c for c in FEATURES_ARIMAX if X[c].std() > 0]
                model_fin = pm.auto_arima(y, X=X[cols] if cols else None, d=1, max_p=2, max_q=2, seasonal=False, stepwise=True)
                preds_futuras = model_fin.predict(n_periods=6, X=X_future_full[cols] if cols else None)
                preds_futuras = pd.Series(preds_futuras, index=X_future_full.index)

                # --- SAFETY CHECK SUAVIZADO ---
                last_price = y.iloc[-1]

                # Permitir hasta -2%, pero evitar caídas abruptas
                limite_inferior = last_price * 0.98

                if preds_futuras.iloc[0] < limite_inferior:
                   preds_futuras.iloc[0] = limite_inferior

                    
            elif best_model == 'HOLT':
                model_fin = Holt(y).fit(optimized=True)
                preds_futuras = model_fin.forecast(6)
            else:
                model_fin = SimpleExpSmoothing(y).fit(smoothing_level=0.3, optimized=False)
                preds_futuras = model_fin.forecast(6)
            
            # --- C. GUARDAR ---
            row = {
                'product_id': ref,
                'MODELO_GANADOR': best_model,
                'MAPE_TEST': round(final_mape, 4),
                'RMSE_TEST': round(final_rmse, 2), 
                'HORIZONTE_RECOMENDADO': horiz_rec,
                'PRECIO_ULTIMO_HIST': y.iloc[-1]
            }
            
            for idx, date in enumerate(X_future_full.index):
                mes = date.strftime('%Y-%m')
                row[f'PRECIO_{mes}'] = round(preds_futuras.iloc[idx], 0)
                
            resultados.append(row)
            
            if (i+1) % 100 == 0: print(f"      ... {i+1} procesadas")
            
        except Exception as e:
            print(f"Error en {ref}: {e}")

    ANIO_TARGET = X_future_full.index[0].year

    # Exportar
    df_res = pd.DataFrame(resultados)
    tabla_sql = f"prediccion_precios_portafolio_{MARCA}_{ANIO_TARGET}"
    df_res.to_sql(tabla_sql, con=ENGINE, if_exists='replace', index=False)

    nombre_excel = f"Prediccion_Portafolio_{MARCA}_{ANIO_TARGET}.xlsx"
    df_res.to_excel(OUTPUT_DIR / nombre_excel, index=False)

    print(f" Portafolio completado: {len(df_res)} referencias.")

def pipeline_referencias_nuevas():
    """
    Lógica para las referencias con poca historia.
    Mini-Torneo (Naive/MA/SES) -> Spread Choque
    """
    print("\n--- 2. PROCESANDO REFERENCIAS NUEVAS (MINI-TORNEO + AJUSTE INFLACION) ---")
    
    df = pd.read_sql("SELECT * FROM dataset_referencias_nuevas ORDER BY \"product_id\", \"FECHA\"", con=ENGINE)
    df['FECHA'] = pd.to_datetime(df['FECHA'])
    df['product_id'] = df['product_id'].astype(str).str.strip()
    
    refs = df['product_id'].unique()
    resultados = []
    
    ultima_fecha_hist = df['FECHA'].max()

    future_dates = pd.date_range(
        start=ultima_fecha_hist + pd.DateOffset(months=1),
        periods=6,
        freq='MS'
    )
    
    for ref in refs:
        try:
            df_ref = df[df['product_id'] == ref].set_index('FECHA')
            y = df_ref['PRECIO']
            if len(y) == 0: continue
            
            last_price = y.iloc[-1]
            
            # --- A. MINI-TORNEO ---
            if len(y) >= 4:
                train, test = y[:-1], y.iloc[-1]
                
                # Naive
                err_naive = abs(train.iloc[-1] - test) / test
                
                # MA (3 meses)
                win = 3 if len(train) >=3 else len(train)
                pred_ma = train.iloc[-win:].mean()
                err_ma = abs(pred_ma - test) / test
                
                # SES
                try:
                    pred_ses = SimpleExpSmoothing(train).fit().forecast(1).iloc[0]
                    err_ses = abs(pred_ses - test) / test
                except: err_ses = 999
                
                # Ganador
                best = min({'NAIVE': err_naive, 'MA': err_ma, 'SES': err_ses}, key=lambda k: {'NAIVE': err_naive, 'MA': err_ma, 'SES': err_ses}[k])
            else:
                best = 'NAIVE'
            
            # --- B. PREDICCIÓN BASE ---
            preds_base = []
            if best == 'SES':
                try:
                    preds_base = SimpleExpSmoothing(y).fit().forecast(6)
                except: preds_base = pd.Series([last_price]*6, index=future_dates)
            elif best == 'MA':
                win = 3 if len(y) >=3 else len(y)
                val = y.iloc[-win:].mean()
                preds_base = pd.Series([val]*6, index=future_dates)
            else:
                preds_base = pd.Series([last_price]*6, index=future_dates)
    
            # --- C. AJUSTE POR INFLACIÓN ANUAL ESPERADA ---

            inflacion_mensual = (1 + INFLACION_ANUAL_NUEVAS) ** (1/12) - 1

            factores = (1 + inflacion_mensual) ** np.arange(1, 7)

            preds_finales = preds_base.values * factores
            preds_finales = pd.Series(preds_finales, index=future_dates)

            # --- D. GUARDAR ---
            row = {
                'product_id': ref,
                'MODELO': best,
                'PRECIO_ULTIMO_HIST': y.iloc[-1]
            }
            
            for idx, date in enumerate(future_dates):
                mes = date.strftime('%Y-%m')
                row[f'PRECIO_{mes}'] = round(preds_finales.iloc[idx], 0)
                
            resultados.append(row)
            
        except Exception as e:
            print(f"Error nueva {ref}: {e}")

    ANIO_TARGET = future_dates[0].year

    # Exportar
    df_res = pd.DataFrame(resultados)
    tabla_sql = f"prediccion_precios_referencias_nuevas_{MARCA}_{ANIO_TARGET}"
    df_res.to_sql(tabla_sql, con=ENGINE, if_exists='replace', index=False)

    nombre_excel = f"Prediccion_Nuevas_{MARCA}_{ANIO_TARGET}.xlsx"
    df_res.to_excel(OUTPUT_DIR / nombre_excel, index=False)

    print(f" Nuevas completadas: {len(df_res)} referencias.")

if __name__ == "__main__":
    start = time.time()
    pipeline_portafolio_robusto()
    pipeline_referencias_nuevas()
    print(f"\n Tiempo total: {round((time.time() - start)/60, 1)} minutos.")