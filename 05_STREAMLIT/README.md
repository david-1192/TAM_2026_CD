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
| `Agente IA – RETIE` | [Agente_RETIE_Colab.ipynb](../03_TRABAJO-CLASES/04_AGENTE_RETIE/Agente_RETIE_Colab.ipynb) | **Implementada (RAG multidocumento 1–4 libros con ChromaDB + Ollama `qwen2.5:3b` + arnés de control)** | PDFs oficiales de los Libros 1 a 4 del RETIE (Resolución 40117 de 2024) cargados por el usuario y servidor local `Ollama` (`qwen2.5:3b`, `nomic-embed-text`) |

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

El módulo [modules/agentes_chatbot.py](./modules/agentes_chatbot.py) y su lógica computacional en [src/agente_retie.py](./src/agente_retie.py) evolucionan el prototipo original de [03_TRABAJO-CLASES/04_AGENTE_RETIE/Agente_RETIE_Colab.ipynb](../03_TRABAJO-CLASES/04_AGENTE_RETIE/Agente_RETIE_Colab.ipynb) hacia una **versión estable con arquitectura RAG multidocumento y arnés de control** ejecutada completamente en local.

### Diferencia frente al cuaderno original de Colab

- **Cuaderno original (`Agente_RETIE_Colab.ipynb`):** prototipo monodocumento restringido al Libro 1 del RETIE, sin carga múltiple ni caché de embeddings, con segunda verificación mediante llamada adicional a `qwen2.5:3b` que provocó sobre-abstención en las dos preguntas válidas evaluadas en Colab (documentado en [04_AGENTE_RETIE/README.md](../03_TRABAJO-CLASES/04_AGENTE_RETIE/README.md)).
- **Implementación estable en Streamlit (`05_STREAMLIT/`):** conserva `qwen2.5:3b`, `nomic-embed-text` (768 dimensiones), `ChromaDB`, distancia coseno, `Top-K = 4` y el enfoque extractivo con abstención controlada, incorporando soporte multidocumento (1 a 4 libros simultáneos), colecciones independientes por libro, recuperación balanceada y adaptativa, caché de embeddings por huella `SHA-256`, selector de alcance documental, referencias inequívocas libro–página y verificación híbrida de literalidad y pertinencia.

### Capacidades actuales verificadas en el código

- **Arquitectura RAG multidocumento y procesamiento local:** todo el flujo (extracción con `pypdf`, generación de embeddings, búsqueda vectorial e inferencia) opera localmente mediante `Ollama` sin fuentes externas ni búsquedas en Internet.
- **Modelos y parámetros:** modelo generativo local **`qwen2.5:3b`** (`temperature = 0`, `seed = 42`, `repeat_penalty = 1.08`, `num_ctx = 8192`, `num_predict = 550`, salida JSON estructurada `ANSWER_FORMAT`) y modelo de embeddings **`nomic-embed-text`** de **768 dimensiones** con prefijos asimétricos `"search_document: "` y `"search_query: "`.
- **Carga simultánea e incremental (1 a 4 libros del RETIE):** acepta entre 1 y 4 PDFs oficiales de la Resolución 40117 de 2024 (`<= 20 MB` cada uno), permite agregar libros de forma incremental o retirar libros individuales sin afectar ni reprocesar los ya cargados.
- **Validación individual, duplicados SHA-256 y caché de embeddings:** valida cada PDF por separado (extensión, tamaño máximo, ausencia de cifrado, identificación automática de número y título del libro y mención del RETIE / Resolución 40117); un archivo inválido es rechazado sin afectar a los libros válidos. Detecta duplicados exactos mediante huella **`SHA-256`** y mantiene una caché acotada en memoria (LRU de hasta 8 documentos) para reutilizar embeddings ya calculados.
- **Colecciones vectoriales independientes por libro en `ChromaDB`:** `MultiBookRetieChat` usa un `EphemeralClient` aislado por sesión con colecciones independientes (`retie_b{num}_{uuid}`) en espacio coseno (`hnsw: space=cosine`), registrando 6 metadatos por fragmento (`book_number`, `book_title`, `filename`, `page`, `chunk_id`, `fingerprint`) con ventanas de `1000` caracteres y solapamiento de `150`.
- **Recuperación semántica `Top-K = 4` y expansión adaptativa:**
  - Con 1 libro seleccionado: recupera un pool de `12` candidatos coseno, aplica puntuación híbrida (`0.78 * (1 - dist) + 0.22 * lex_struct`) y evalúa `Top-K = 4`.
  - Con 2 a 4 libros seleccionados: consulta cada colección independientemente y reserva en `Top-K = 4` hasta 1 cupo para el mejor candidato competitivo de cada libro (`dist <= 0.34`), evitando que libros extensos (p. ej., Libro 3 con 718 fragmentos) desplacen a libros más cortos (p. ej., Libro 1 con 158 fragmentos).
  - **Recuperación adaptativa (Pasada 2):** si la Pasada 1 abstiene pero la distancia mínima del pool indica alta relevancia (`<= 0.30`), evalúa automáticamente una segunda pasada sobre los rangos `5–8`.
- **Selección de alcance y consultas cruzadas:** cuando hay dos o más libros activos, el usuario puede consultar *Todos los libros cargados* o *Seleccionar libro(s) específico(s)*, habilitando consultas focalizadas o cruzadas que combinan evidencia de varios libros.
- **Arnés de control permanente, verificación literal y citas libro–página:**
  - Reconstruye oraciones cortadas únicamente dentro del mismo libro y página de origen.
  - Verifica en Python la coincidencia literal (normalización Unicode con mapa de índices y alineación estricta a oración literal del PDF, mínimo 5 palabras) y valida la pertinencia pregunta–cita mediante distancia coseno del pasaje, cobertura de términos específicos (distinguiendo términos ubicuos del dominio) y rechazo de portadas o índices.
  - Emite referencias explícitas e inequívocas en formato **`Libro X – Título, página Y`** (y prefijos `**[Libro X – Título, página Y]**` al combinar evidencia de distintos libros).
  - Aplica abstención fija (`"No tengo información al respecto en el RETIE."`) ante preguntas externas, fuera del alcance documental seleccionado o sin respaldo suficiente, y mantiene protección contra intentos de manipulación de instrucciones (*prompt injection*).

### Resultados experimentales reales

Las siguientes métricas provienen de ejecuciones reales en CPU local (`Ollama` + `ChromaDB`) con los PDFs oficiales locales de **Libro 1 – Disposiciones Generales** (`43` páginas, `158` fragmentos) y **Libro 3 – Instalaciones Objeto del RETIE** (`168` páginas, `718` fragmentos).

#### Indexación, memoria y reutilización por caché SHA-256

| Operación medida (entorno Linux, CPU local) | Tiempo real | Observaciones verificadas |
| :--- | :---: | :--- |
| Indexación Libro 1 sin caché | `33.02 s` | `158` fragmentos enviados a Ollama · `VmRSS = 131.0 MB` |
| Indexación incremental Libro 3 sobre Libro 1 sin caché | `163.16 s` | `718` fragmentos enviados solo para L3 (`0` llamadas para L1) · `VmRSS = 191.65 MB` (`211` págs., `876` fragmentos) |
| Recarga Libro 1 / Libro 3 con caché SHA-256 (tras retiro) | `4.39 s` / `17.69 s` | `0` llamadas a Ollama · `VmRSS = 212.77 MB` |

#### Resumen por evaluación (monodocumento, auditoría y multidocumento)

| Evaluación | Válidas completas | Válidas parciales | Falsos rechazos | Abstenciones negativas | Falsas aceptaciones | `Hit@K` | `MRR` | Precisión refs. libro–página |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Monodocumento / regresión (`opt_v3`, 14 casos, alcance individual con L1+L3 en sesión)** | `9 / 9` | `0 / 9` | `0` | `5 / 5` | `0` | `100 %` | `0.9444` | `100 %` |
| **Auditoría no vista (9 casos, alcance individual)** | `3 / 4` | `1 / 4` | `0` | `4 / 5` | `1` (`AUD-07`) | `100 %` | `1.0000` | `100 %` en citas válidas |
| **Multidocumento simultánea L1 + L3 (10 casos: 7 válidas, 3 negativas)** | **`5 / 7`** | **`2 / 7`** | **`0`** | **`3 / 3`** | **`0`** | **`100 %`** | **`0.7262`** | **`100 %`** |

#### Pruebas manuales registradas desde la interfaz de Streamlit (Libros 1 y 3 cargados simultáneamente)

| Consulta | Referencia | Tiempo | Evaluación |
| :--- | :--- | ---: | :--- |
| Objeto del RETIE | Libro 1, página 3 | 64.61 s | Correcta |
| Tensión máxima del secundario del transformador de aislamiento para piscinas | Libro 3, página 156 | 35.94 s | Correcta |
| Densidad de flujo magnético y condiciones de cálculo | Libro 1, página 6 y Libro 3, página 16 | 70.20 s | Correcta |
| Contacto directo e instalaciones provisionales | Libro 3, página 140 | 46.86 s | Parcial |
| Especies de delfines | Ninguna | 12.47 s | Abstención correcta |

> **Nota metodológica:** los resultados anteriores corresponden estrictamente a los bancos de evaluación ejecutados sobre los Libros 1 y 3 del RETIE y **no constituyen una garantía de funcionamiento general** frente a cualquier consulta o sobre los libros aún no probados.

### Limitaciones conocidas y trabajo futuro

**Limitaciones actuales:**

- **Respuestas parciales en preguntas compuestas:** ciertas consultas que combinan dos subpreguntas de distintos libros pueden recuperar o seleccionar evidencia solo para una de las partes (como ocurrió en *contacto directo e instalaciones provisionales*).
- **Posibles falsas aceptaciones por mención indirecta:** cuando un libro menciona un concepto técnico sin definirlo ni responder directamente la pregunta (p. ej., `AUD-07` sobre definición de arco eléctrico consultando únicamente Libro 3), el modelo compacto puede seleccionar esa mención.
- **Extracción limitada de tablas en PDF:** `pypdf` extrae texto de tablas sin estructura tabular explícita, lo que puede cortar valores de celdas o unidades (observado en `AUD-02`).
- **Latencia de inferencia en CPU local:** la ejecución de `qwen2.5:3b` y `nomic-embed-text` en CPU produce tiempos de consulta entre `~12 s` y `~70 s` (y superiores cuando se activa la Pasada 2 adaptativa), además de `~2.7 min` para indexar por primera vez un libro extenso como el Libro 3.
- **Falta de validación experimental con PDFs reales de los Libros 2 y 4:** el sistema identifica y soporta los 4 libros oficiales, pero los PDFs reales de los Libros 2 y 4 no estuvieron disponibles localmente para evaluación empírica.
- **Verificación literal frente a pertinencia semántica:** comprobar que una cita aparece literalmente en el PDF garantiza fidelidad textual y ausencia de invención, pero **no garantiza por sí sola** que la cita responda de manera pertinente y completa a la pregunta.

**Trabajo futuro (no implementado en esta versión estable):**

- Descomposición de consultas (*Query Decomposition*) para preguntas compuestas multi-libro.
- Mejora de la recuperación y de la verificación de pertinencia semántica.
- Optimización de tiempos de respuesta e inferencia local.
- Extracción estructurada de tablas desde los PDFs normativos.
- Evaluación experimental con los cuatro libros oficiales del RETIE cargados simultáneamente.
- Ampliación del banco de preguntas de evaluación y casos límite.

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

El entorno virtual independiente reside en `05_STREAMLIT/.venv` utilizando **Python 3.12 (64 bits)** e inferencia exclusiva en **CPU** (sin CUDA):

```bash
cd 05_STREAMLIT
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Las dependencias principales verificadas son `streamlit==1.68.0`, `tensorflow-cpu==2.21.0`, `keras==3.13.2`, `altair==6.3.0`, `numpy==2.5.5`, `pandas==3.1.2`, `pillow==13.0.0`, `pypdf==7.2.0` y `chromadb==1.5.9`.

## Ejecución de la aplicación

```bash
cd 05_STREAMLIT
source .venv/bin/activate
python -m streamlit run app.py
```

Para distribución autónoma en Windows y Linux sin clonar todo el repositorio, se genera el paquete portable `TAM_Lab_Streamlit.zip` en la raíz del proyecto (excluido de Git mediante `.gitignore`), que incluye los scripts `iniciar_windows.bat` e `iniciar_linux.sh` junto con los modelos y resultados requeridos por las cinco pestañas.
