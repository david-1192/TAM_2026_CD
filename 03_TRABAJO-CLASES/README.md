# Trabajo en Clases (`03_TRABAJO-CLASES`)

Documentación detallada de los laboratorios prácticos, talleres en clase y experimentos comparativos desarrollados durante la asignatura **Teoría de Aprendizaje de Máquina (2026)**.

[Volver al README principal](../README.md)

## Contenido del directorio

| Archivo | Descripción |
| :--- | :--- |
| [RED_DENSA_CONVOLUCIONAL.ipynb](./RED_DENSA_CONVOLUCIONAL.ipynb) | Taller comparativo entre una Red Neuronal Densa (MLP) y una Red Neuronal Convolucional (CNN) sobre MNIST, incluyendo inferencia con imágenes externas. |
| [REGRESION.ipynb](./REGRESION.ipynb) | Introducción práctica a la regresión con redes neuronales en TensorFlow / Keras sobre una función lineal y una señal cosenoidal. |
| [PREDICCION_SERIES_TEMPORALES.ipynb](./PREDICCION_SERIES_TEMPORALES.ipynb) | Comparación de arquitecturas DNN, RNN, LSTM y GRU para predicción directa y recursiva de series temporales sintéticas (determinista y estocástica) frente a persistencia. |
| [04_AGENTE_RETIE/](./04_AGENTE_RETIE/) | Cuaderno base en Colab del agente de IA especializado en el RETIE (Libro 1, Resolución 40117 de 2024) con arquitectura RAG (`Ollama`, `qwen2.5:3b`, `nomic-embed-text`, `ChromaDB`) y arnés de control extractivo. |

---

## 1. Taller Comparativo: Redes Neuronales Densas (MLP) vs. Redes Convolucionales (CNN)

Archivo asociado: [RED_DENSA_CONVOLUCIONAL.ipynb](./RED_DENSA_CONVOLUCIONAL.ipynb).

Este laboratorio implementa, entrena y contrasta dos arquitecturas de aprendizaje profundo en **TensorFlow / Keras** para la clasificación multiclase de dígitos manuscritos del conjunto **MNIST** ($60\,000$ imágenes de entrenamiento y $10\,000$ de prueba).

### Preprocesamiento y representación de datos

- **Normalización:** escalado de intensidades de píxeles desde el rango original $[0, 255]$ al intervalo $[0, 1]$ en precisión `float32`.
- **Adecuación dimensional según arquitectura:**
  - **Red Densa (`x_train_dense`, `x_test_dense`):** aplanamiento (*flattening*) de cada imagen a un vector unidimensional de $28 \times 28 = 784$ características en $`\mathbb{R}^{784}`$.
  - **Red Convolucional (`x_train_conv`, `x_test_conv`):** conservación de la estructura espacial bidimensional agregando el canal explícito de intensidad $(28, 28, 1)$.

### Arquitecturas e hiperparámetros de entrenamiento

Ambos modelos fueron entrenados bajo las mismas condiciones experimentales:

- **Optimizador:** `Adam`
- **Función de pérdida:** `sparse_categorical_crossentropy`
- **Épocas:** `15`
- **Tamaño de lote (`batch_size`):** `32`
- **Partición de validación (`validation_split`):** `0.1` (10 %)

1. **Red Neuronal Densa (`model_dense` / `Modelo_Denso`):**
   - `Input(shape=(784,))`
   - `Dense(64, activation='relu')`
   - `Dense(64, activation='relu')`
   - `Dense(10, activation='softmax')`

2. **Red Neuronal Convolucional (`model_conv` / `Modelo_Convolucional`):**
   - `Input(shape=(28, 28, 1))`
   - `Conv2D(32, kernel_size=3, strides=1, padding='same', activation='relu')` + `MaxPooling2D(pool_size=(2, 2))`
   - `Conv2D(64, kernel_size=3, strides=1, padding='same', activation='relu')` + `MaxPooling2D(pool_size=(2, 2))`
   - `Flatten()`
   - `Dense(10, activation='softmax')`

### Resultados experimentales

| Modelo | Loss (Entrenamiento) | Accuracy (Entrenamiento) | Loss (Prueba) | Accuracy (Prueba) |
| :--- | :---: | :---: | :---: | :---: |
| Red Densa (`model_dense`) | `0.013992` | `99.50 %` | `0.103787` | `97.76 %` |
| Red Convolucional (`model_conv`) | `0.004772` | `99.82 %` | `0.047878` | `98.92 %` |

- **Análisis comparativo:** la red convolucional reduce a menos de la mitad la pérdida en prueba (`0.0479` frente a `0.1038`) y disminuye el error de clasificación en más de un 50 % relativo (1.08 % frente a 2.24 %). Esta mejora evidencia la ventaja de preservar la estructura espacial local y extraer características jerárquicas mediante filtros convolucionales y capas de *MaxPooling*.

### Inferencia con imágenes externas

El notebook implementa la función automatizada `predecir_imagen_externa` para evaluar dígitos manuscritos capturados fuera de MNIST mediante el siguiente flujo:

1. Conversión a escala de grises (`L`) y redimensionamiento a $28 \times 28$ píxeles con interpolación `LANCZOS`.
2. Detección automática de fondo claro (media $> 127$) e inversión fotométrica (`ImageOps.invert`) para igualar la polaridad de MNIST (trazo claro sobre fondo oscuro).
3. Filtrado de ruido de fondo por umbralización suave (`< 0.2 -> 0.0`) y realce de contraste (`x1.3` con recorte en $[0, 1]$).
4. Visualización comparativa de la imagen original frente a la preprocesada junto con la distribución de probabilidades (`Softmax`) predicha por ambas arquitecturas.

---

## 2. Regresión con Redes Neuronales (Lineal y No Lineal)

Archivo asociado: [REGRESION.ipynb](./REGRESION.ipynb).

### Objetivo

Implementar y entrenar modelos de regresión mediante la API funcional de **TensorFlow / Keras** sobre señales sintéticas unidimensionales, contrastando el ajuste de una relación lineal con una neurona única frente a la aproximación de una señal periódica no lineal mediante una red neuronal densa multicapa (MLP).

### Metodología y modelos implementados

Ambos experimentos emplean partición aleatoria 80 % entrenamiento / 20 % prueba (`train_test_split` con `random_state=42`), optimizador `Adam`, función de pérdida error cuadrático medio (`mse`), métrica error absoluto medio (`mae`) y `batch_size = 32`.

1. **Regresión lineal:**
   - **Señal generada:** $`y = 3x + 1`$ evaluada en $`x \in [-10, 10)`$ con paso $0.01$ ($2\,000$ muestras: $1\,600$ de entrenamiento y $400$ de prueba).
   - **Arquitectura (`2` parámetros entrenables):** `Input(shape=(1,))` $\to$ `Dense(1)`.
   - **Entrenamiento:** `100` épocas.

2. **Regresión no lineal (señal coseno):**
   - **Señal generada:**

```math
y(x) = \cos(2\pi f x), \qquad f = 2\text{ Hz}, \quad f_s = 1\,000\text{ Hz}, \quad x \in [-2, 2)
```

   - **Partición:** $4\,000$ muestras totales ($3\,200$ de entrenamiento y $800$ de prueba), con visualización independiente de ambos subconjuntos ordenados temporalmente.
   - **Arquitectura (`8 513` parámetros entrenables):** `Input(shape=(1,))` $\to$ `Dense(64, activation='selu')` $\to$ `Dense(64, activation='selu')` $\to$ `Dense(64, activation='selu')` $\to$ `Dense(1)`.
   - **Entrenamiento:** `300` épocas.

### Principales resultados registrados

| Experimento | Parámetros | Épocas | Loss inicial (`mse`) | Loss final (`mse`) | MAE final |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Regresión lineal ($`y = 3x + 1`$) | `2` | `100` | `607.3676` | `12.3233` | `3.0229` |
| Señal coseno ($`f = 2\text{ Hz}`$) | `8 513` | `300` | `0.5250` | `0.0495` | `0.1566` |

- En ambos experimentos el cuaderno incluye la visualización comparativa entre los valores reales del conjunto de prueba (`y_test` / `y_test_cos`) y las predicciones generadas por el modelo entrenado.

---

## 3. Predicción de Series Temporales mediante Redes Neuronales (DNN, RNN, LSTM y GRU)

Archivo asociado: [PREDICCION_SERIES_TEMPORALES.ipynb](./PREDICCION_SERIES_TEMPORALES.ipynb).

### Objetivo

Comparar las arquitecturas **DNN**, **RNN** (`SimpleRNN`), **LSTM** y **GRU** en la predicción de series temporales deterministas y estocásticas mediante ventanas deslizantes, analizando su capacidad de generalización y la propagación del error bajo estrategias de predicción **directa multihorizonte** y **recursiva**, tomando el predictor de **Persistencia** como referencia.

### Metodología y preparación de datos

- **Ventaneo deslizante:** frecuencia de muestreo $`f_s = 1\,000\text{ Hz}`$, ventana de entrada de $w = 100$ muestras ($100\text{ ms}$), horizonte de salida de $p = 20$ muestras ($20\text{ ms}$) y desplazamiento `step = 5` muestras (`SEED = 42`).
- **Partición cronológica (70 % / 15 % / 15 %):** realizada antes de construir las ventanas para impedir fuga de información entre segmentos, resultando en `537` ventanas de entrenamiento, `97` de validación y `97` de prueba en cada experimento.
- **Normalización y escala de evaluación:** `StandardScaler` ajustado únicamente sobre el segmento de entrenamiento; las métricas (`MSE`, `RMSE` y `MAE`) se calculan en la escala original tras invertir la normalización.
- **Estrategias de predicción:**
  - **Directa multihorizonte:** estima simultáneamente las $20$ muestras futuras en una sola inferencia.
  - **Recursiva:** toma únicamente la primera predicción del modelo y la reincorpora a la ventana deslizante durante $20$ pasos consecutivos.
  - **Persistencia (referencia):** repite el último valor observado de la ventana en todo el horizonte.

### Arquitecturas e hiperparámetros de entrenamiento

Todos los modelos producen $20$ salidas lineales (`Dense(20)`), se entrenan con `Adam`, pérdida `mse`, `batch_size = 32`, máximo `50` épocas y `EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)`:

1. **DNN (`11 924` parámetros):** `Input(shape=(100,))` $\to$ `Dense(64, activation='relu')` $\to$ `Dense(64, activation='relu')` $\to$ `Dense(20)`.
2. **RNN (`5 524` parámetros):** `Input(shape=(100, 1))` $\to$ `SimpleRNN(64)` $\to$ `Dense(20)`.
3. **LSTM (`18 196` parámetros):** `Input(shape=(100, 1))` $\to$ `LSTM(64)` $\to$ `Dense(20)`.
4. **GRU (`14 164` parámetros):** `Input(shape=(100, 1))` $\to$ `GRU(64)` $\to$ `Dense(20)`.

### Experimento 1: Señal determinista

```math
y(t) = \cos(4\pi t), \qquad t \in [-2, 2)
```

| Modelo | Parámetros | MSE Directo | RMSE Directo | MAE Directo | Mejora Directo (%) | MSE Recursivo | RMSE Recursivo | MAE Recursivo | Mejora Recursivo (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Persistencia | `0` | `0.011639` | `0.107882` | `0.086216` | `0.00` | `0.011639` | `0.107882` | `0.086216` | `0.00` |
| DNN | `11 924` | `0.000038` | `0.006130` | `0.004813` | `99.68` | `0.000042` | `0.006480` | `0.005131` | `99.64` |
| RNN | `5 524` | `0.000294` | `0.017160` | `0.012469` | `97.47` | `0.002297` | `0.047931` | `0.036997` | `80.26` |
| LSTM | `18 196` | `0.000022` | `0.004677` | `0.003666` | `99.81` | `0.000053` | `0.007267` | `0.005848` | `99.55` |
| GRU | `14 164` | `0.000054` | `0.007343` | `0.005852` | `99.54` | `0.001910` | `0.043703` | `0.032885` | `83.59` |

### Experimento 2: Señal con tendencia, estacionalidad y ruido gaussiano

```math
y(t) = 0.5t + \sin(4\pi t) + 0.5\cos(10\pi t) + \eta(t), \qquad \eta(t) \sim \mathcal{N}(0, 0.04), \quad t \in [0, 4)
```

| Modelo | Parámetros | MSE Directo | RMSE Directo | MAE Directo | Mejora Directo (%) | MSE Recursivo | RMSE Recursivo | MAE Recursivo | Mejora Recursivo (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Persistencia | `0` | `0.112356` | `0.335196` | `0.272132` | `0.00` | `0.112356` | `0.335196` | `0.272132` | `0.00` |
| DNN | `11 924` | `0.074823` | `0.273538` | `0.221169` | `33.41` | `0.131191` | `0.362203` | `0.291643` | `-16.76` |
| RNN | `5 524` | `0.111306` | `0.333625` | `0.259250` | `0.94` | `0.141377` | `0.376001` | `0.282168` | `-25.83` |
| LSTM | `18 196` | `0.081343` | `0.285206` | `0.228017` | `27.60` | `0.104799` | `0.323727` | `0.255736` | `6.73` |
| GRU | `14 164` | `0.087852` | `0.296399` | `0.233565` | `21.81` | `0.196262` | `0.443014` | `0.332186` | `-74.68` |

### Conclusiones principales

- **Señal determinista:** las cuatro arquitecturas superaron ampliamente a la persistencia en ambas estrategias; **LSTM** obtuvo el menor MSE en predicción directa (`0.000022`, mejora del `99.81 %`) y **DNN** logró el menor MSE en predicción recursiva (`0.000042`, mejora del `99.64 %`).
- **Señal con tendencia, estacionalidad y ruido:** la predicción directa superó consistentemente a la recursiva en todas las arquitecturas. **DNN** alcanzó la mayor reducción de MSE en modo directo (`33.41 %`, `MSE = 0.074823`), mientras que **LSTM** fue la única arquitectura que superó a la persistencia en predicción recursiva (`6.73 %`, `MSE = 0.104799`).
- **Propagación del error y ruido:** reutilizar predicciones como entradas en modo recursivo amplifica el error a lo largo del horizonte, y el ruido independiente ($`\sigma^2 = 0.04`$) acota la capacidad predictiva alcanzable sobre observaciones futuras.

---

## 4. Agente Especializado en RETIE (RAG + Arnés de Control)

Directorio asociado: [04_AGENTE_RETIE/](./04_AGENTE_RETIE/) · Cuaderno: [Agente_RETIE_Colab.ipynb](./04_AGENTE_RETIE/Agente_RETIE_Colab.ipynb).

Implementa en Google Colab el prototipo base del agente de consulta normativa restringido al **Libro 1 del RETIE (Resolución 40117 de 2024)** mediante recuperación semántica en `ChromaDB` (similitud coseno, `Top-K = 4`, embeddings `nomic-embed-text`) y un arnés de control extractivo apoyado en `qwen2.5:3b` vía `Ollama`, con verificación literal, citación de páginas y abstención ante consultas fuera de alcance. Para la arquitectura original y resultados del cuaderno, consultar [04_AGENTE_RETIE/README.md](./04_AGENTE_RETIE/README.md); para su evolución multidocumento (1 a 4 libros del RETIE) integrada en **TAM Lab**, ver [05_STREAMLIT/README.md](../05_STREAMLIT/README.md).
