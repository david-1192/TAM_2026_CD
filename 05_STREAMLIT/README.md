# TAM Lab — Laboratorio Interactivo de Aprendizaje de Máquina (`05_STREAMLIT`)

Aplicación educativa modular desarrollada con **Streamlit** para la asignatura **Teoría de Aprendizaje de Máquina (TAM 2026)**.

## Objetivo de la aplicación

Proporcionar un laboratorio interactivo claro y accesible para usuarios sin conocimientos de programación que permita explorar los fundamentos, arquitecturas, predicciones y resultados reales de los modelos estudiados en los cuadernos del curso, separando la interfaz gráfica de la lógica computacional y empleando modelos preentrenados en CPU.

## Estructura de carpetas

```text
05_STREAMLIT/
├── app.py                     # Punto de entrada principal y navegación por pestañas
├── modules/                   # Vistas independientes para cada pestaña de la interfaz
│   ├── __init__.py            # Componente reutilizable de presentación académica
│   ├── _clasificacion_ui.py   # Componentes UI compartidos y cachés para DNN y CNN
│   ├── red_densa.py           # Pestaña 1: RED DENSA (funcional con inferencia real)
│   ├── red_convolucional.py   # Pestaña 2: RED CONVOLUCIONAL (funcional + comparativa DNN/CNN)
│   ├── regresion.py           # Pestaña 3: REGRESION (funcional: lineal y coseno)
│   ├── series_temporales.py   # Pestaña 4: SERIES TEMPORALES (funcional: DNN, RNN, LSTM y GRU)
│   └── agentes_chatbot.py     # Pestaña 5: Agente IA – RETIE (funcional: RAG + arnés de control)
├── src/                       # Lógica matemática, rutas y funciones reutilizables
│   ├── __init__.py
│   ├── agente_retie.py        # Pipeline RAG, ChromaDB, Ollama (Qwen 2.5 3B) y arnés de control
│   ├── clasificacion.py       # Carga, preprocesamiento MNIST/externo e inferencia (MLP/CNN)
│   ├── regresion.py           # Carga, lectura NPZ/JSON/CSV e inferencia para regresión
│   ├── series_temporales.py   # Carga, escalado e inferencia directa/recursiva de series
│   └── utils.py               # Rutas compartidas y utilidades base
├── models/
│   ├── red_densa/
│   │   └── modelo_denso.keras
│   ├── red_convolucional/
│   │   └── modelo_convolucional.keras
│   ├── regresion/
│   │   ├── model_lineal.keras
│   │   └── model_coseno.keras
│   └── series_temporales/
│       ├── model_determinista_DNN.keras
│       ├── model_determinista_RNN.keras
│       ├── model_determinista_LSTM.keras
│       ├── model_determinista_GRU.keras
│       ├── model_compleja_DNN.keras
│       ├── model_compleja_RNN.keras
│       ├── model_compleja_LSTM.keras
│       └── model_compleja_GRU.keras
├── results/
│   ├── history_dense.json
│   ├── history_conv.json
│   ├── metricas_clasificacion.csv
│   ├── config_clasificacion.json
│   ├── history_regresion_lineal.json
│   ├── history_regresion_coseno.json
│   ├── predicciones_regresion_lineal.npz
│   ├── predicciones_regresion_coseno.npz
│   ├── metricas_regresion.csv
│   ├── config_regresion.json
│   ├── history_determinista.json
│   ├── history_compleja.json
│   ├── datos_determinista.npz
│   ├── datos_compleja.npz
│   ├── metricas_series_temporales.csv
│   └── config_series_temporales.json
├── assets/
├── .streamlit/
│   └── config.toml            # Tema visual académico y configuración base de Streamlit
├── requirements.txt           # Dependencias verificadas para la etapa actual (CPU)
├── .gitignore                 # Exclusiones del entorno virtual, cachés, ZIP y secretos
└── README.md                  # Documentación técnica de la aplicación
```

## Relación con los notebooks originales y artefactos

La aplicación toma como referencia los cuadernos ubicados en `../03_TRABAJO-CLASES/`:

| Pestaña en TAM Lab | Cuaderno de origen | Estado actual | Artefactos asociados |
| :--- | :--- | :--- | :--- |
| `RED DENSA` | [RED_DENSA_CONVOLUCIONAL.ipynb](../03_TRABAJO-CLASES/RED_DENSA_CONVOLUCIONAL.ipynb) | **Implementada (inferencia real en CPU)** | `models/red_densa/modelo_denso.keras`, `results/history_dense.json`, `results/metricas_clasificacion.csv`, `results/config_clasificacion.json` |
| `RED CONVOLUCIONAL` | [RED_DENSA_CONVOLUCIONAL.ipynb](../03_TRABAJO-CLASES/RED_DENSA_CONVOLUCIONAL.ipynb) | **Implementada (inferencia real en CPU + comparativa DNN/CNN)** | `models/red_convolucional/modelo_convolucional.keras`, `results/history_conv.json`, `results/history_dense.json`, `results/metricas_clasificacion.csv` |
| `REGRESION` | [REGRESION.ipynb](../03_TRABAJO-CLASES/REGRESION.ipynb) | **Implementada (inferencia real en CPU: lineal y coseno)** | `models/regresion/model_{lineal,coseno}.keras`, `results/history_regresion_*.json`, `results/predicciones_regresion_*.npz`, `results/metricas_regresion.csv`, `results/config_regresion.json` |
| `SERIES TEMPORALES` | [PREDICCION_SERIES_TEMPORALES.ipynb](../03_TRABAJO-CLASES/PREDICCION_SERIES_TEMPORALES.ipynb) | **Implementada (inferencia real en CPU: directa y recursiva)** | `models/series_temporales/model_{determinista,compleja}_{DNN,RNN,LSTM,GRU}.keras`, `results/history_{determinista,compleja}.json`, `results/datos_{determinista,compleja}.npz`, `results/metricas_series_temporales.csv`, `results/config_series_temporales.json` |
| `Agente IA – RETIE` | [Agente_RETIE_Colab.ipynb](../03_TRABAJO-CLASES/04_AGENTE_RETIE/Agente_RETIE_Colab.ipynb) | **Implementada (RAG con ChromaDB + Ollama `qwen2.5:3b` + arnés de control)** | PDF oficial del Libro 1 del RETIE cargado por el usuario y servidor `Ollama` (`qwen2.5:3b`, `nomic-embed-text`) |

## Implementación de las pestañas RED DENSA y RED CONVOLUCIONAL

Los módulos [modules/red_densa.py](./modules/red_densa.py) y [modules/red_convolucional.py](./modules/red_convolucional.py) comparten la lógica computacional de [src/clasificacion.py](./src/clasificacion.py) y los componentes visuales de [modules/_clasificacion_ui.py](./modules/_clasificacion_ui.py) (con claves de widgets independientes `rd_` y `rc_`):

- **Carga eficiente sin entrenamiento:** `modelo_denso.keras` (`(None, 784)`) y `modelo_convolucional.keras` (`(None, 28, 28, 1)`) se cargan mediante `tf.keras.models.load_model(..., compile=False)` en CPU y se mantienen en memoria con `st.cache_resource`.
- **Selección de muestras MNIST:** permite elegir cualquier índice del conjunto de prueba (`0` a `9 999`) o una muestra aleatoria, aplicando la misma normalización lineal (`float32 / 255.0`), mostrando la etiqueta real y señalando si la predicción fue acierto o error.
- **Clasificación de imágenes externas (`PNG`, `JPG`, `JPEG`):** reproduce por defecto el procedimiento de `predecir_imagen_externa` del cuaderno original (escala de grises, `28 × 28` con `LANCZOS`, inversión condicional cuando el fondo es claro sin doble inversión en fondo negro, limpieza `< 0.2` y realce `× 1.3`), validando archivos dañados o imágenes vacías, con opción adicional de centrado y conservación de proporción estilo MNIST y presentación única sin duplicar las imágenes.
- **Visualización de resultados:** muestra dígito predicho, probabilidad asignada a la imagen individual, imagen original frente a la entrada `28 × 28` y distribución Softmax de las 10 clases.
- **Resultados académicos exportados:** en paneles desplegables secundarios presentan las métricas reales de entrenamiento y prueba (`metricas_clasificacion.csv`), el conteo real de parámetros (`55 050` en DNN y `50 186` en CNN) y las curvas de pérdida y exactitud (`history_dense.json` y `history_conv.json`).
- **Comparación DNN frente a CNN (en `RED CONVOLUCIONAL`):** incluye una opción interactiva para evaluar ambas redes sobre exactamente la misma imagen preprocesada (adaptando únicamente su forma de entrada) y la sección desplegable *Comparación entre arquitecturas DNN y CNN* con tabla de métricas reales, gráficas comparativas de exactitud y síntesis conceptual de vectorización frente a preservación espacial.

## Implementación de la pestaña REGRESION

El módulo [modules/regresion.py](./modules/regresion.py) y su lógica en [src/regresion.py](./src/regresion.py) implementan los dos experimentos de [REGRESION.ipynb](../03_TRABAJO-CLASES/REGRESION.ipynb) mediante modelos preentrenados de capas densas (sin capas convolucionales ni escaladores externos):

- **Regresión lineal (`model_lineal.keras`):** predicción puntual interactiva dentro del dominio original, comparación entre pendiente/intercepto reales y aprendidos, y gráfica de la función real frente a la aproximación neuronal.
- **Regresión cosenoidal (`model_coseno.keras`):** predicción puntual interactiva con frecuencia fija tomada de `config_regresion.json`, zoom dentro del intervalo original de entrenamiento y superposición opcional del conjunto de prueba.
- **Evaluación secundaria desplegable:** tabla de métricas (`MSE`, `RMSE`, `MAE`, `R²`) diferenciando entrenamiento, validación (no disponible en el cuaderno original) y prueba, curvas reales de entrenamiento (`history_regresion_*.json`), dispersión real frente a predicho y residuos ordenados (`allow_pickle=False`).

## Implementación de la pestaña SERIES TEMPORALES

El módulo [modules/series_temporales.py](./modules/series_temporales.py) y su lógica computacional en [src/series_temporales.py](./src/series_temporales.py) implementan los dos experimentos de [PREDICCION_SERIES_TEMPORALES.ipynb](../03_TRABAJO-CLASES/PREDICCION_SERIES_TEMPORALES.ipynb) con los ocho modelos Keras preentrenados (`DNN`, `RNN`, `LSTM` y `GRU`) y el predictor de referencia de persistencia:

- **Dos escenarios experimentales:** *Señal determinista* y *Señal compleja con tendencia, estacionalidad y ruido*, con frecuencia de muestreo de `1000 Hz`, ventana de entrada de `100` muestras, horizonte de `20` muestras, desplazamiento de `5` muestras y división cronológica `70 % / 15 % / 15 %` (`limites_particion = [2800, 3400]`).
- **Visualización de la señal original:** gráfica interactiva con zoom y diferenciación cromática de las regiones de entrenamiento, validación y prueba usando los arreglos reales `t` e `y`.
- **Exploración interactiva e inferencia real en CPU:** selección de ventana de prueba (`0` a `96`) o ventana aleatoria, elección de estrategia (*Directa* o *Recursiva*) y selección múltiple de modelos con ejecución bajo demanda mediante el botón *Ejecutar predicción* (carga perezosa en caché con `compile=False` y `st.cache_resource`). Aplica la normalización `z = (x - mean) / scale` y desnormalización `x = z * scale + mean` con los parámetros reales de entrenamiento, manteniendo las dimensiones `(1, 100)` para `DNN` y `(1, 100, 1)` para `RNN`, `LSTM` y `GRU`, y diferenciando las métricas individuales de la ventana frente a las métricas globales de prueba.
- **Resultados de entrenamiento y evaluación desplegables:** tabla comparativa global (`metricas_series_temporales.csv`) con parámetros, épocas ejecutadas y mejor época (`config_series_temporales.json`), curvas reales de `loss` y `val_loss` (`history_*.json`), comparación gráfica directa frente a recursiva con referencia de persistencia, evolución del `MSE` por horizonte (pasos 1 a 20) e interpretación académica fundamentada en los resultados reales.

## Implementación de la pestaña Agente IA – RETIE

El módulo [modules/agentes_chatbot.py](./modules/agentes_chatbot.py) y su lógica computacional en [src/agente_retie.py](./src/agente_retie.py) integran en TAM Lab el agente documental de [03_TRABAJO-CLASES/04_AGENTE_RETIE/Agente_RETIE_Colab.ipynb](../03_TRABAJO-CLASES/04_AGENTE_RETIE/Agente_RETIE_Colab.ipynb) (documentación detallada en [04_AGENTE_RETIE/README.md](../03_TRABAJO-CLASES/04_AGENTE_RETIE/README.md)):

- **Restricción temática y fuente documental:** acepta exclusivamente el PDF del **Libro 1: Disposiciones Generales del RETIE (Resolución 40117 de 2024)** con validación orientativa de portada, sin usar fuentes externas ni búsquedas en Internet.
- **Arquitectura RAG y aislamiento por sesión:** segmenta el texto con `pypdf` (`1000` caracteres, solapamiento `150`), genera embeddings de `768` dimensiones con `nomic-embed-text` vía `Ollama`, construye un índice efímero aislado por sesión en `ChromaDB` (distancia coseno, `Top-K = 4`) y evita reindexar el mismo documento mediante su huella `SHA-256`.
- **Arnés de control permanente:** utiliza `qwen2.5:3b` mediante `Ollama` (`temperature = 0`, `seed = 42`) con salida JSON estructurada estrictamente extractiva, verificación literal en Python, segunda comprobación de pertinencia, citación de páginas y abstención fija (`"No tengo información al respecto en el RETIE."`) ante preguntas fuera de alcance o sin evidencia suficiente.
- **Interfaz conversacional y transparencia:** incorpora indicadores de estado de `Ollama` y `ChromaDB`, ficha técnica, preguntas de ejemplo ejecutadas en tiempo real, historial visual independiente por pregunta con evidencia desplegable, arquitectura desplegable y resultados experimentales reales del desarrollo.

### Requisitos de ejecución y despliegue de Ollama

Para ejecutar el agente en entorno local, `Ollama` debe estar activo con los dos modelos descargados previamente (la aplicación no descarga modelos ni instala paquetes automáticamente):

```bash
ollama serve
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

La dirección del servidor Ollama es configurable sin publicar credenciales en el repositorio siguiendo este orden de prioridad:

1. **Streamlit Secrets:** `OLLAMA_URL = "https://tu-servidor-ollama"` (o `[ollama] url = "..."`) en `.streamlit/secrets.toml` (excluido de Git).
2. **Variable de entorno:** `export OLLAMA_URL="http://127.0.0.1:11434"`.
3. **Valor local por defecto:** `http://127.0.0.1:11434`.

> **Consideración para Streamlit Community Cloud:** Streamlit Community Cloud no ejecuta `Ollama` de manera nativa y no puede acceder al `localhost` (`127.0.0.1:11434`) del computador personal. Si la aplicación se despliega en la nube, es necesario alojar `Ollama` en un servidor accesible por HTTPS (por ejemplo, un VPS/máquina virtual con `qwen2.5:3b` y `nomic-embed-text` o un túnel seguro como Cloudflare Tunnel) y configurar su URL en los *Secrets* de Streamlit. Si Ollama no está disponible, la quinta pestaña informa el estado de conexión sin afectar a las cuatro pestañas anteriores.

## Instalación del entorno virtual

El entorno virtual independiente reside en `05_STREAMLIT/.venv` utilizando **Python 3.12**, `uv` e inferencia exclusiva en **CPU** (sin CUDA):

```bash
cd /home/davidpc/home/davidpc/TAM_2026/05_STREAMLIT
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Las dependencias principales verificadas son `streamlit==1.68.0`, `tensorflow-cpu==2.21.0`, `keras==3.13.2`, `altair==6.3.0`, `numpy==2.5.5`, `pandas==3.1.2`, `pillow==13.0.0`, `pypdf==7.2.0` y `chromadb==1.5.9`.

## Ejecución de la aplicación

```bash
cd /home/davidpc/home/davidpc/TAM_2026/05_STREAMLIT
source .venv/bin/activate
python -m streamlit run app.py
```
