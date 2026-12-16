# Comandos actuales del laboratorio

Ejecuta todo desde la raíz del proyecto. En Windows puedes entrar con `cd D:\pacd\mlflow`; en Linux/macOS usa la ruta correspondiente. El entorno y las dependencias deben estar preparados según la [guía desde cero](README_DESDE_CERO.md).

## 1. Entorno y datos

```text
pipenv sync --dev
pipenv shell
pipenv run prepare-data
```

Si los CSV ya existen, prepare-data los conserva. La activación mediante shell es opcional para los comandos pipenv run. Para salir de esa shell usa `exit`.

## 2. Iris: entrenar y comparar

```text
pipenv run train-iris --model-name iris-classifier --all-methods
```

Para uno solo:

```text
pipenv run train-iris --model-name iris-classifier --method random-forest
```

Otros métodos: `logistic-regression`, `decision-tree`, `knn`, `svm`. Sin selección se usa logística. Una comparación conserva el mismo dataset y la misma semilla.

## 3. MLflow UI, selección y predicción de Iris

En otra terminal:

```text
pipenv run ui
```

Abre <http://127.0.0.1:5000>. Compara accuracy y F1 macro en iris-training y localiza la versión elegida en iris-classifier. El 1 siguiente es un ejemplo, no la garantía de que sea tu mejor modelo:

```text
pipenv run promote --model-name iris-classifier --version 1
pipenv run predict --model-name iris-classifier
```

## 4. API e interfaz de Iris

En una terminal:

```text
pipenv run api
```

En otra:

```text
pipenv run python frontend/server.py
```

Abre <http://127.0.0.1:8080> para la pantalla o <http://127.0.0.1:8000/docs> para Swagger. Mantén las dos terminales abiertas. Reinicia la API después de cambiar champion. La pantalla no sirve Wine.

Si el registro de Iris tiene otro nombre, configura MODEL_NAME en `.env` o en la terminal que inicia la API. PowerShell: `$env:MODEL_NAME = "iris-clase"`. Linux/macOS: `export MODEL_NAME=iris-clase`.

## 5. Wine: comparar cantidades de clusters

```text
pipenv run train-cluster --model-name wine-kmeans --all-clusters
```

Compara K-Means con 2, 3, 4 y 5 grupos. Para uno solo:

```text
pipenv run train-cluster --model-name wine-kmeans --clusters 3
```

En wine-clustering revisa silueta e inercia. Localiza qué versión corresponde al k elegido: **k=3 no implica versión 3**.

## 6. Wine: seleccionar y exportar un lote

Sustituye 2 por la versión que elegiste:

```text
pipenv run promote --model-name wine-kmeans --version 2
pipenv run predict-clusters --model-name wine-kmeans --data data/wine/nuevos_vinos.csv
```

El ejemplo contiene cinco muestras del dataset original y no necesita etiquetas. La salida se crea en `outputs/wine/nuevos_vinos_predictions_FECHA_HORA.csv`. Conserva todos los datos originales y añade `cluster_id`. El nombre incorpora hora UTC con microsegundos para distinguir cada ejecución. `output_csv` en la consola indica la ruta exacta y `version` identifica qué modelo respondió.

Para elegir una versión concreta sin cambiar champion:

```text
pipenv run predict-clusters --model-name wine-kmeans --version 2 --data data/wine/nuevos_vinos.csv
```

Para elegir una ruta exacta nueva de salida:

```text
pipenv run predict-clusters --model-name wine-kmeans --data data/wine/nuevos_vinos.csv --output outputs/wine/mi_lote.csv
```

Una ruta explícita existente se rechaza. El archivo de entrada nunca se sobrescribe. Tampoco se acepta una entrada que ya tenga `cluster_id`, para conservar sus columnas sin reemplazarlas. Sin `--data` se procesa `data/wine/wine.csv` completo, conservando también sus etiquetas en la salida.

## 7. Módulos Python y organización

| Atajo Pipenv | Módulo o proceso equivalente |
|---|---|
| train-iris | `python -m src.supervised.train_iris` |
| predict | `python -m src.supervised.predict` |
| train-cluster | `python -m src.clustering.train_cluster` |
| predict-clusters | `python -m src.clustering.predict` |
| promote | `python -m src.promote` |
| api | `uvicorn src.api:app --host 127.0.0.1 --port 8000` |

Se pueden añadir las mismas opciones del atajo a su módulo Python. La carga compartida de modelos está en `src/registry.py`; no importa clases ni entrenamiento del otro ejemplo para cargar un pipeline.

## 8. Monitorear Iris y Wine en MLflow

```text
pipenv run ui
```

En <http://127.0.0.1:5000> abre **Experiments → iris-inference** para las métricas automáticas de los POST /predict. Después de actualizar el código, reinicia la API una vez; a partir de ahí, los clics de la página ya aportan muestras sin otro comando. El run identifica el nombre y la versión cargados y muestra latencias medias/p95, consultas y errores. Actualiza MLflow UI para ver cambios.

En **wine-inference** aparecen los tiempos y filas de cada lote cuando ejecutas:

```text
pipenv run predict-clusters --model-name wine-kmeans --data data/wine/nuevos_vinos.csv
```

El monitoreo es local y utiliza MLflow ya instalado. No requiere una versión de pago. No registra etiquetas verdaderas ni calcula calidad predictiva real.

## 9. Verificar o reiniciar

```text
pipenv run test
```

Para reiniciar el historial local en PowerShell, detén los servicios y entrenamientos y ejecuta:

```powershell
.\reset-mlflow.ps1 -WhatIf
.\reset-mlflow.ps1
```

El script conserva los CSV de entrada y los resultados batch. El borrado manual para Linux/macOS está en la guía desde cero. No necesitas borrar nada para cambiar champion ni para volver a entrenar.

[Índice de guías](README.md) · [README principal](../README.md)
