# Pipeline MLOps con Python 3.12, Pipenv y MLflow

Laboratorio para entrenar, evaluar, registrar, versionar y reutilizar modelos. Funciona en **Windows, Linux y macOS**. Los CSV están incluidos y los dos ejemplos conservan sus historiales y alias independientes.

## 1. Por dónde empezar

| Necesitas… | Guía |
|---|---|
| Instalar, activar el entorno y ejecutar desde cero | [Pasos por sistema operativo](docs/README_DESDE_CERO.md) |
| Copiar los comandos actuales | [Comandos de Iris, Wine, API e interfaz](docs/README_COMANDOS.md) |
| Entender parámetros, métricas, etiquetas y versiones | [Registros de MLflow](docs/README_REGISTROS_MLFLOW.md) |
| Usar la pantalla HTML de Iris | [Interfaz independiente](frontend/README.md) |
| Consultar todas las guías operativas | [Índice de documentación](docs/README.md) |

## 2. Dos tareas diferentes

| Ejemplo | Paquete | Datos | Registro MLflow | Métricas |
|---|---|---|---|---|
| Clasificación supervisada de Iris | `src/supervised/` | [iris.csv](data/iris/iris.csv) | `iris-classifier` | Accuracy y F1 macro |
| Clustering no supervisado de Wine | `src/clustering/` | [wine.csv](data/wine/wine.csv) | `wine-kmeans` | Silueta de evaluación e inercia de entrenamiento |

Diccionarios: [Iris](data/iris/diccionario_datos.md) y [Wine](data/wine/diccionario_datos.md).

Iris permite regresión logística, árbol de decisión, Random Forest, KNN y SVM. Wine utiliza **K-Means**: comparar cantidades de clusters no cambia el algoritmo. Sus clases originales se excluyen de las entradas del modelo.

## 3. Preparar el entorno y los datos

Instala Python 3.12 y Pipenv siguiendo la guía de tu sistema. Desde la raíz del proyecto, con este lock:

```text
pipenv sync --dev
pipenv shell
```

La activación es opcional para los comandos `pipenv run`. No instales Pipenv con `--user` dentro de un entorno virtual. Las dependencias se reconstruyen desde `Pipfile.lock`.

Los CSV ya existen. Si faltan:

```text
pipenv run prepare-data
```

Se exportan las copias incluidas en scikit-learn sin usar Internet ni sobrescribir archivos existentes. `--overwrite` los regenera explícitamente. El archivo de demostración `nuevos_vinos.csv` se incluye por separado.

## 4. Entrenar, comparar y seleccionar Iris

```text
pipenv run train-iris --model-name iris-classifier --all-methods
pipenv run ui
```

Abre <http://127.0.0.1:5000>. En **iris-training** compara accuracy y F1 macro. Cada método tiene su propia ejecución; los aprobados crean versiones de `iris-classifier`.

Usa la versión elegida, sustituyendo el 1 del ejemplo:

```text
pipenv run promote --model-name iris-classifier --version 1
pipenv run predict --model-name iris-classifier
```

Para un solo método:

```text
pipenv run train-iris --model-name iris-classifier --method random-forest
```

Opciones: `logistic-regression` (predeterminado), `decision-tree`, `random-forest`, `knn` y `svm`. `--c` modifica la regularización de logística y SVM. `--all-methods` y `--method` no se combinan.

## 5. API e interfaz HTML de Iris

Con un champion seleccionado, inicia la API:

```text
pipenv run api
```

En otra terminal de la misma carpeta:

```text
pipenv run python frontend/server.py
```

- Interfaz visual: <http://127.0.0.1:8080>.
- Documentación técnica: <http://127.0.0.1:8000/docs>.
- Salud del servicio: <http://127.0.0.1:8000/health>.

El HTML envía cuatro medidas y muestra la predicción, el nombre y la versión recibidos. No entrena. La API registra automáticamente tiempos y contadores en `iris-inference`, sin guardar el contenido de cada consulta. El servidor de frontend reenvía las peticiones al REST sin modificar sus rutas ni añadir CORS. No abras el HTML con doble clic; mantén ambos procesos abiertos.

La API usa `MODEL_NAME` (por defecto `iris-classifier`). Si eliges otro registro de Iris, configura esa variable antes de iniciarla. **Reinicia la API después de cambiar el nombre o el champion**; el frontend no necesita reiniciarse. La API y el HTML siguen sirviendo solo Iris.

## 6. Entrenar y reutilizar Wine por lotes

```text
pipenv run train-cluster --model-name wine-kmeans --all-clusters
```

Se prueban K-Means con **2, 3, 4 y 5 grupos**, manteniendo el CSV y la semilla. Para una cantidad concreta usa `--clusters 3`; sin opción se usan 3 grupos. `--clusters` y `--all-clusters` no se combinan.

Revisa **wine-clustering** en MLflow y elige una versión según sus métricas y la utilidad de los grupos. **k=3 no significa versión 3**: consulta qué versión corresponde al run `kmeans-k3` que elegiste.

```text
pipenv run promote --model-name wine-kmeans --version 2
pipenv run predict-clusters --model-name wine-kmeans --data data/wine/nuevos_vinos.csv
```

El 2 es un ejemplo: utiliza una versión aprobada de tu registro. La predicción carga champion sin entrenar y crea un CSV nuevo en `outputs/wine/`:

```text
nuevos_vinos_predictions_20261216T153012_123456Z.csv
```

El nombre incorpora fecha y hora UTC con microsegundos. Cada salida conserva **todas las columnas y filas originales, en el mismo orden**, y añade `cluster_id`. No sobrescribe la entrada ni salidas anteriores. `cluster_id` no equivale a la clase original del vino.

`nuevos_vinos.csv` contiene cinco muestras del dataset original, sin etiquetas, para demostrar el batch; no es un conjunto independiente de evaluación. Puedes reemplazar `--data` por un CSV propio con las mismas 13 entradas y columnas adicionales que quieras conservar.

La consola devuelve `output_csv`, `rows`, `cluster_ids`, nombre y versión del modelo. Para indicar una ruta exacta nueva:

```text
pipenv run predict-clusters --model-name wine-kmeans --data data/wine/nuevos_vinos.csv --output outputs/wine/mi_prueba.csv
```

Con `--output`, se respeta ese nombre y se rechaza si ya existe. Sin `--data`, se procesa el CSV Wine completo. Cada lote completado registra automáticamente sus tiempos en `wine-inference`. La exportación no se programa por horario.

## 7. Cómo se conserva el historial

- Los datos se dividen 80/20; el preprocesamiento aprende solo con entrenamiento.
- Se registra automáticamente el SHA-256 y una copia del CSV completo. Iris conserva además `split.json`.
- Cada run guarda parámetros, métricas y el pipeline completo con su firma y ejemplo.
- Accuracy mínima actual de Iris: 0.91. Silueta mínima de Wine: 0. Ambos mínimos se pueden configurar.
- `registration.json` y las etiquetas explican registros o rechazos por calidad. Los errores técnicos se muestran con su traceback.
- Las comparaciones continúan tras un rechazo o error y devuelven código 1 al terminar si alguno ocurrió; todos aprobados devuelven 0.
- Repetir un entrenamiento añade ejecuciones y versiones, sin sobrescribir las anteriores ni elegir champion automáticamente.

`--model-name` elige el registro, no el dataset ni el algoritmo. Usa el mismo nombre al entrenar, promover y predecir. Para separar algoritmos puedes elegir nombres como `iris-svm`; cada nombre tendrá sus propias versiones. Mantén separados los registros de Iris y Wine.

## 8. Organización del código

```text
src/
  supervised/
    train_iris.py          Entrenamiento y comparación supervisada
    predict.py             Predicción de especies de Iris
  clustering/
    train_cluster.py       Entrenamiento y comparación de K-Means
    predict.py             Inferencia batch y exportación CSV
  registry.py              Carga compartida de versiones/alias desde MLflow
  promote.py               Selección de champion y rollback
  config.py                Nombres, rutas y conexión compartidos
  data.py                  Lectura, validación y SHA-256
  prepare_data.py          Exportación explícita de datasets a CSV
  api.py                   Transporte HTTP de Iris
frontend/                  HTML y puente local independientes
  index.html
  server.py
data/iris/                 CSV y diccionario de Iris
data/wine/                 CSV, ejemplo batch y diccionario de Wine
docs/                      Guías operativas
outputs/wine/              CSV generados (excluidos de Git)
tests/                     Verificación del ciclo de vida
reset-mlflow.ps1            Reinicio local con previsualización
```

Los atajos Pipenv **siguen siendo los mismos**. Si ejecutabas módulos directamente, ahora usa `python -m src.supervised.train_iris` y `python -m src.supervised.predict`. Wine conserva `python -m src.clustering.train_cluster` y `python -m src.clustering.predict`.

Mover los módulos no borra registros de MLflow ni requiere reentrenar. Reinicia los servicios después de actualizar el código.

## 9. Configuración, pruebas y reinicio

La plantilla `.env.example` admite `MLFLOW_TRACKING_URI`, `MODEL_NAME` (Iris/API), `WINE_MODEL_NAME` y `MODEL_ALIAS`. Puedes copiarla a `.env`; Pipenv carga ese archivo. Las opciones explícitas `--model-name` de entrenamiento y predicción prevalecen sobre sus valores predeterminados.

```text
pipenv run test
```

Las pruebas usan bases y archivos temporales para verificar ambos pipelines, nombres personalizados, registros/rechazos, alias, API y CSV de salida.

Para comenzar con historial vacío, detén API, interfaz, MLflow UI y entrenamientos. En PowerShell:

```powershell
.\reset-mlflow.ps1 -WhatIf
.\reset-mlflow.ps1
```

El reinicio elimina `mlflow.db`, auxiliares SQLite y `artifacts/`, con confirmación. Conserva código, CSV, entorno y resultados batch de `outputs/`. Consulta la guía desde cero para el borrado manual en Linux y macOS o si cambiaste la configuración local.

## 10. Alcance del laboratorio

Se implementan entrenamiento, evaluación, registro, versionado, selección manual, rollback, API local e inferencia batch. `/health` indica disponibilidad; no mide calidad predictiva.

### Monitoreo automático en MLflow UI

Se usa el mismo MLflow local y las dependencias instaladas, sin contratar servicios de pago. Reinicia la API para cargar este cambio y utiliza el HTML normalmente. En <http://127.0.0.1:5000>, abre **Experiments** y actualiza la página:

| Experimento | Cuándo se registra | Qué consultar |
|---|---|---|
| `iris-training` | Al entrenar Iris | Accuracy, F1 y calidad del candidato. |
| `wine-clustering` | Al entrenar Wine | Silueta e inercia. |
| `iris-inference` | Cada POST /predict, incluidos los del HTML | Latencia media, p95, consultas y errores de la instancia de API. |
| `wine-inference` | Tras exportar un lote de Wine | Filas, tiempo del lote, promedio amortizado por fila y tiempo total. |

Iris crea un run por arranque de la API, asociado a su nombre y versión. `inference_latency_avg_ms` mide la función de predicción completa; `api_latency_avg_ms` añade el procesamiento del servidor, pero no el navegador, red o frontend. Los p95 usan las últimas 1000 muestras; los promedios usan las muestras desde el arranque. Las escrituras se realizan después de enviar la respuesta, fuera del tiempo medido. `/health` y `/docs` no aumentan esos contadores.

Wine crea un run por lote completado, con `batch_inference_ms`, `inference_ms_per_row`, `model_load_ms`, `csv_export_ms`, `batch_total_ms` y `rows_total`. La media por fila es el tiempo del lote dividido por su tamaño, no una latencia individual medida por vino. El total termina al escribir el CSV y excluye registrar las métricas. Su `monitoring_run_id` aparece en consola.

Se puede desactivar con `MLFLOW_INFERENCE_MONITORING=false` en `.env`; requiere reiniciar Iris. No se guardan entradas individuales, etiquetas reales ni se calcula accuracy de producción. Los errores de entradas de Iris (HTTP >=400) se cuentan como errores de petición, no como fallos de clasificación. Un problema de escritura en MLflow se informa en terminal y puede dejar puntos faltantes sin invalidar una predicción o un CSV ya generado.

Drift, etiquetas reales, calidad predictiva real, alertas, CI/CD, autenticación, despliegue remoto y reentrenamiento/promoción automáticos quedan como mejoras posteriores. Las métricas de entrenamiento y de velocidad responden a preguntas distintas.
