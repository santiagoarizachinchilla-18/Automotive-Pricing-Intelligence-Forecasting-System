# Automotive Pricing Intelligence & Forecasting System

## End-to-End ML Pipeline | Time Series Analysis & Predictive Modeling

---

Este proyecto despliega un ecosistema reproducible y productivo de **Machine Learning Operacional (MLOps)** para la predicción de precios en el sector automotriz. El sistema automatiza desde la ingesta de datos crudos hasta el despliegue de un "Torneo de Modelos" que selecciona la mejor arquitectura predictiva para cada SKU del portafolio.

## 🎯 Objetivos

- ETL y test de calidad automatizado  
- Tratamiento estructural de outliers mediante Backcasting
- Prueba formal de estacionaridad (ADF)  
- Ingeniería de variables macroeconómicas 
- Torneo competitivo de modelos automatizado (ARIMAX, Holt, SES)
- Seleccion de mejor modelo mediante Walk-Forward Validation Multi - Step
- Generación automatizada de eda de predicciones y reportes ejecutivos  

## 🧠 Machine Learning Workflow

### 1. Data Engineering & Feature Store
El fundamento del modelo es un pipeline de datos robusto que procesa históricos desde 2022.
- **Cold Start Strategy**: Gestión de referencias mediante técnicas de *Forward/Backward Fill* para estabilizar la ventana de entrenamiento.
- **Segmentación:**
    * **Robustas (Aptas ARIMAX):** Referencias con >= 12 meses de historia real en los archivos crudos. Se guardan en la tabla `dataset_sin_externas_portafolio`.
    * **Nuevas/Críticas:** Referencias con < 12 meses de historia. Se guardan en la tabla `dataset_referencias_nuevas`.
- **Feature Engineering**: Generación dinámica de variables exógenas (TRM, IPC, FBX, PPI, Ventas) con optimización de rezagos (Lags) basada en correlación cruzada.

### 2. Statistical Pre-processing
Antes del entrenamiento, el sistema garantiza que la señal sea "modelable":
- **Outlier Treatment**: Detección de saltos atípicos (variaciones >250%) y aplicación de **Selective Backcasting** para normalizar la serie histórica sin perder la tendencia actual.
- **Stationarity Testing**: Evaluación automática de cada serie mediante el **Test de Dickey-Fuller Aumentado (ADF)**, aplicando diferenciación cuando es requerido para estabilizar la media y varianza.

### 3. Model Tournament & Selection
El sistema no asume un modelo único; ejecuta una competencia para encontrar el "ganador" por cada producto:
- **Model Pool**: Entrenamiento simultáneo de **ARIMAX** (Multivariado), **Holt** (Suavizado exponencial doble) y **SES** (Suavizado exponencial simple).
- **Optimization**: Ajuste dinámico de parámetros de suavizado ($\alpha, \beta, \gamma$) y términos autorregresivos.
- **Selection Logic**: Elección automática basada en la minimización del **MAPE (Mean Absolute Percentage Error)** en el set de validación.

### 4. Robust Validation (Backtesting)
Para evitar el "data leakage" y " overfitting", se utiliza la metodología de **Walk-Forward Validation**.

---

## 📊 Business Insights & Reporting
El sistema traduce métricas de ML en decisiones financieras:
- **Forecast Reports**: Exportación de proyecciones masivas con indicadores de variación porcentual absoluta y riesgo potencial de referencias estratégicas.

---

#  Arquitectura del Proyecto

```
├── data/
│   ├── raw/          # Insumos originales (Datos privados)
│   ├── external/             # Variables macroeconómicas
│   ├── processed/            # Dos CSV intermedios
│   ├── predictions/          # Predicciones crudas
│   └── reports/              # Reportes finales ejecutivos
│
├── src/
│   ├── etl/
│   │   ├── 00_setup_descomprimir.py
│   │   ├── 01_etl_procesamiento.py
│   │   ├── 02_carga_postgres.py
│   │   └── test_calidad.py
│   │
│   ├── eda/
│   │   ├── 01_tratamiento_outliers.py
│   │   └── 02_test_tratamiento.py
│   │
│   ├── features/
│   │   └── 01_generar_variables_exogenas.py
│   │
│   └── models/
│       ├── 01_entrenamiento_y_prediccion.py
│       └── 02_entrega_resultados.py
│   
├── notebooks/                     
│    ├── 00_exploratorios_base/      # Notebooks base Variables externas y Entrega resultados
│    │
│    ├── 01_eda_oficial/
│    │    ├── 01_eda_outliers_visual.ipynb
│    │    └── 03_eda_predicciones.ipynb
│    │
│    └──  02_validaciones_estadisticas/
│         └── 02_prueba_adf_estacionaridad.ipynb
│    
├── .env
├── requirements.txt
├── requirements-dev.txt
├── Evidencias_notebooks_eda        # Ejemplos de gráficas y reportes
└── README.md

---

#  Instalación

```bash
python -m venv venv
```

### Activar entorno

**Windows**
```bash
venv\Scripts\activate
```

**Mac/Linux**
```bash
source venv/bin/activate
```

### Instalar dependencias principales

```bash
pip install -r requirements.txt
```

### (Opcional) Entorno de notebooks

```bash
pip install -r requirements-dev.txt
```

---

# 🔐 Configuración

Crear archivo `.env`:

```
DB_USER=tu_usuario
DB_PASS=tu_contraseña
DB_HOST=localhost
DB_PORT=5432
DB_NAME=Precios_MARCA_año1_año2 (Ejemplo)
MARCA="nombre_marca"
```

---

# REQUISITOS: ACTUALIZACION DE INSUMOS

Actualizar archivos externos para la marca, eliminar y reemplazar correctamente:

Insumos en data/raw (Datos privados):
- Lista_Refs_Portafolio_*.xlsx
- Variaciones_Portafolio_Completo_*.xlsx

Variables externas:

- Historico_Ventas_*.xlsx  (Se debe crear para cada marca)
- Referencias_Negociadas.xlsx  (Se deben extraer los registro para cada marca, datos privados)
- SOLO ACTUALIZAR las demás variables externas (Los links están en el notebook notebooks/00_exploratorios_base/Cuarto_Modelo_Portafolio_Pruebas_ADF_Variables_externas_y_Transformaciones.ipynb).

# 🔄 Flujo de Ejecución

## PREPARACIÓN DE DATOS

Colocar en data/raw/: 
- ZIP históricos año1–Actualidad
- Lista_Refs_Portafolio_*.xlsx
- Variaciones_Portafolio_Completo_*.xlsx


## 1️⃣ ETL

```bash
python src/etl/00_setup_descomprimir.py
python src/etl/01_etl_procesamiento.py
python src/etl/02_carga_postgres.py
python scr/etl/test_calidad.py
```
##  Lógica de Negocio Aplicada

1.  **Limpieza:** Se eliminan caracteres especiales de las referencias (solo se permiten A-Z, 0-9).
2.  **Imputación Completa:**
    * Se genera un esqueleto temporal continuo desde Ene-2022 hasta Dic-2025.
    * **Forward Fill:** Precios faltantes se rellenan con el último precio conocido hacia adelante.
    * **Backward Fill:** Referencias que inician tarde en el año se rellenan hacia atrás para evitar valores nulos al inicio de la serie (Arranque en frío).
3.  **Segmentación:**
    * **Robustas (Aptas ARIMAX):** Referencias con >= 12 meses de historia real en los archivos crudos. Se guardan en la tabla `dataset_sin_externas_portafolio`.
    * **Nuevas/Críticas:** Referencias con < 12 meses de historia. Se guardan en la tabla `dataset_referencias_nuevas`.

Salida: 
- dataset_sin_externas_portafolio 
- dataset_referencias_nuevas

##  Diccionario de Datos (Tablas SQL)

Las tablas generadas en PostgreSQL comparten la misma estructura:

| Columna       | Tipo SQL | Descripción                                                                 |
| :------------ | :------- | :-------------------------------------------------------------------------- |
| `product_id`  | TEXT     | Código único del repuesto (limpio, sin guiones ni espacios). PK compuesta. |
| `FECHA`       | TIMESTAMP| Primer día del mes del registro (YYYY-MM-01). PK compuesta.                 |
| `PRECIO`      | FLOAT    | Precio de lista consolidado. Si no hubo lista ese mes, es estimado (el relleno).|
| `description` | TEXT     | Nombre del material. 
---

## 2️⃣ Detección de Outliers (EDA)

Notebook:

```
notebooks/01_eda_oficial/01_eda_outliers_visual.ipynb
```

- Detecta variaciones > X % (Porcentaje límite de variación según regla del negocio)
- Genera lista `REFERENCIAS_A_TRATAR` (Lista de refs candidatas a tratar)
- Visualización histórica interactiva (Histórico de precios y variaciones)

---

## 3️⃣ Tratamiento de Outliers

```bash
python src/eda/01_tratamiento_outliers.py
```
*(Fase Crítica de Calidad de Datos)*

Este módulo aplica reglas de negocio para corregir distorsiones históricas de precios y prepara los datos para el modelado, incluye:

- Backcasting selectivo  (Con las referencias a tratar seleccionadas)
- Generación de dataset maestro 

Salida:
- dataset_maestro_sin_externas_portafolio

---

## 4️⃣ Prueba ADF y Estacionaridad

Notebook:

```
notebooks/02_validaciones_estadisticas/01_prueba_adf_externas.ipynb
```

Evalúa:

- Todas las series originales  
- Series diferenciadas  
- Justificación estadística para ARIMAX  

---

## 5️⃣ Ingeniería de Variables Exógenas

```bash
python src/features/01_generar_variables_exogenas.py
```

 **Variables generadas:**
    * `TRM_DIFF_LAG0`: Tasa de cambio (Impacto inmediato).
    * `FBX_DIFF_LAG1`: Costos logísticos (1 mes de anticipación).
    * `PPI_USA_DIFF_LAG3`: Costos de producción en origen (3 meses).
    * `IPC_DIFF_LAG3`: Inflación local (3 meses).
    * `VENTAS_DIFF_LAG5`: Demanda histórica (5 meses).
    * `EVENTO_NEGOCIACION`: Variable dummy de intervención comercial. 

Las transformaciones incluyen diferenciación y selección óptima automática de
rezagos mediante correlación cruzada.

Salida:
- dataset_completo_con_externas_portafolio

---

## 6️⃣ Torneo de Modelos

```bash
python src/models/01_entrenamiento_y_prediccion.py
```

Metodología:

- **Segmentación:** Divide las referencias en "Robustas" (>24 meses de historia) y "Nuevas/Críticas".
- **Torneo (Walk-Forward Validation):**
    * Compite: ARIMAX (con variables exógenas) vs. Holt vs. Suavizamiento Exponencial (SES).
    * Métrica de decisión: MAPE (Error Porcentual Absoluto Medio).
    * Ventanas: 3 validaciones deslizantes en el tiempo para asegurar estabilidad.
- **Horizonte Recomendado:** Sugiere revisión Semestral (<10% error), Trimestral (10-20%) o Mensual (>20%).    
- Reglas de negocio integradas  

Salida:
- Tablas SQL con predicciones 2026 
- Archivos Excel predicciones crudas en data/predictions/

---
## 7️⃣ Auditoria y EDA predicciones

Notebook: src/eda/03_eda_predicciones.ipynb

Análisis: 
- Distribución de MAPE 
- Precio vs Error - Alertas de variaciones abruptas 
- Visualización histórica + forecast

---
## 7️⃣ Reportes Ejecutivos

```bash
python src/models/02_entrega_resultados.py
```

Genera, en la carpeta data/reports:

- Reporte_Portafolio_2026.xlsx  
- Reporte_Nuevas_2026.xlsx  

Incluyen: 
- Consolidado pronóstico 
- Variaciones absolutas 
- Variaciones porcentuales 
- Resumen ejecutivo 
- Tabla interactiva 

---

# 🏁 Resultado

Un sistema productivo capaz de:

- Consolidar históricos complejos  
- Detectar y corregir outliers  
- Integrar señales macroeconómicas  
- Seleccionar el mejor modelo por referencia  
- Generar entregables ejecutivos listos para toma de decisiones  

---

## 🔐 Confidentiality & Ethics

Este repositorio es una versión de portafolio. Toda la data sensible (IDs, nombres de materiales y precios reales) ha sido anonimizada. La lógica de los modelos y la arquitectura del pipeline representan fielmente la solución implementada, protegiendo la propiedad intelectual de las entidades involucradas.

## RESUMEN

Proyecto desarrollado como sistema integral de predicción para entorno empresarial real, integrando fundamentos de econometría, series de tiempo, MLOps y data engineering.

**Focus:** ML Engineering | Data Science | Data Engineering

Nota Técnica: El código fuente completo y control de versiones está disponible en el repositorio privado: https://github.com/santiagoarizachinchilla-18/Entrega_proyecto