# Pipeline MLOps con Python 3.12, Pipenv y MLflow

Proyecto educativo para comprender el ciclo de vida de un modelo y demostrar cómo **entrenar, evaluar, registrar, versionar y reutilizar** un modelo. Funciona en Windows, Linux y macOS.

También incluye una [interfaz HTML independiente para probar la API de Iris](frontend/README.md). Con la API iniciada, ejecuta `pipenv run python frontend/server.py` en otra terminal y abre <http://127.0.0.1:8080>.

Usamos dos datasets guardados como CSV en carpetas separadas: **Iris** para clasificar flores comparando distintos métodos y **Wine** para agrupar vinos mediante K-Means. El entrenamiento lee los archivos locales, sin invocar los cargadores de datasets de scikit-learn. Ambos ejemplos incluyen comentarios en español.

| Ejemplo | Datos | Modelo registrado | Experimento MLflow |
|---|---|---|---|
| Clasificación supervisada | `data/iris/iris.csv` | `iris-classifier` | `iris-training` |
| Clustering no supervisado | `data/wine/wine.csv` | `wine-kmeans` | `wine-clustering` |

### Elegir explícitamente el nombre del modelo

`--model-name` identifica el registro de modelos en MLflow. Usa el **mismo nombre** al entrenar, promover y predecir. Cada registro tiene sus propias versiones y su propio alias `champion`. Los ejemplos de esta guía lo indican explícitamente; los comandos anteriores sin la opción siguen funcionando con los nombres predeterminados.

```text
pipenv run train-iris --model-name iris-classifier --all-methods
pipenv run promote --model-name iris-classifier --version 1
pipenv run predict --model-name iris-classifier

pipenv run train-cluster --model-name wine-kmeans --clusters 3
pipenv run promote --model-name wine-kmeans --version 1
pipenv run predict-clusters --model-name wine-kmeans
```

Sustituye los números de versión por los que quieras seleccionar de la salida del entrenamiento. No hay que borrar ni volver a entrenar los modelos existentes para usar `--model-name` con sus nombres actuales.

`--method` elige el algoritmo de Iris; `--model-name` elige dónde se guardan sus versiones. Puedes comparar todos los algoritmos dentro de `iris-classifier`, o usar nombres separados como `iris-random-forest` e `iris-svm`. Si eliges otro nombre, repítelo en los comandos posteriores. Un registro nuevo empieza su propia numeración: no renombra ni mueve versiones existentes.

Mantén nombres distintos para Iris y Wine: cambiar el nombre no cambia el dataset ni el tipo de pipeline. Los experimentos siguen siendo `iris-training` y `wine-clustering`, independientemente del nombre elegido.

La API continúa sirviendo **Iris**. Para que cargue otro registro de Iris, configura `MODEL_NAME` antes de iniciarla. No acepta `--model-name` porque su comando inicia Uvicorn. En PowerShell:

```powershell
$env:MODEL_NAME = "iris-classifier"
pipenv run api
```

En Linux o macOS:

```bash
export MODEL_NAME=iris-classifier
pipenv run api
```

Si usas un archivo `.env`, configura allí el mismo `MODEL_NAME`. Reinicia la API después de cambiar el nombre o el alias. `/health` y `/predict` devuelven `model_name` y `model_version` para identificar el modelo realmente cargado.

Para los comandos sin `--model-name`, Iris usa la variable `MODEL_NAME` o `iris-classifier`; Wine usa `WINE_MODEL_NAME` o `wine-kmeans`. Una opción explícita en los comandos de entrenamiento/predicción tiene prioridad sobre esos valores. La variable `MODEL_ALIAS` continúa eligiendo el alias común, por defecto `champion`, dentro de cada registro.

Consulta los diccionarios de datos: [Iris](data/iris/diccionario_datos.md) y [Wine](data/wine/diccionario_datos.md).

Para seguir la práctica completa o borrar los modelos locales y repetirla, consulta la [guía desde cero para Windows, Linux y macOS](docs/README_DESDE_CERO.md).

En PowerShell puedes previsualizar el reinicio con `.\reset-mlflow.ps1 -WhatIf` y ejecutarlo con `.\reset-mlflow.ps1` tras detener la API, MLflow UI y los entrenamientos. La guía también explica cómo comparar el SHA-256 del CSV con la etiqueta de cada entrenamiento.

Para entender qué significa cada ejecución, parámetro, indicador, etiqueta, archivo, versión y alias, consulta la [guía de registros de MLflow, nivel principiante](docs/README_REGISTROS_MLFLOW.md).

## 1. Comprender el ciclo de vida

1. **Datos:** identificar la fuente y preparar las variables.
2. **Entrenamiento:** separar entrenamiento y evaluación; ajustar el preprocesamiento y el modelo únicamente con entrenamiento.
3. **Evaluación:** medir accuracy y F1 macro sobre datos reservados. Una barrera de calidad impide registrar modelos con accuracy inferior al mínimo.
4. **Registro:** guardar parámetros, métricas, firma de entrada, ejemplo de entrada y el pipeline completo en MLflow.
5. **Versionado:** cada entrenamiento aprobado crea una nueva versión del modelo registrado.
6. **Promoción:** elegir explícitamente qué versión utiliza el alias `champion`.
7. **Servicio:** cargar esa versión desde el registro y ofrecer predicciones por API.
8. **Operación:** comprobar disponibilidad, observar resultados reales, detectar degradación y reentrenar cuando corresponda. Si una versión da problemas, volver a una anterior.

Este proyecto implementa un flujo local desde los datos hasta la API y la vuelta a una versión anterior. El monitoreo de deriva, la recolección de etiquetas reales, CI/CD, autenticación y despliegue remoto quedan como mejoras posteriores. `/health` comprueba disponibilidad; no mide calidad predictiva en producción. Iris sirve para aprender, no para demostrar calidad con datos reales de un negocio.

## 2. Requisitos en cada sistema operativo

Instala **Python 3.12** y Pipenv. Ejecuta todos los comandos siguientes desde la carpeta del proyecto.

### Windows (PowerShell)

Instala Python 3.12 desde python.org y habilita su incorporación a PATH. Cierra y abre la terminal después de instalarlo.

```powershell
cd D:\pacd\mlflow
python --version
python -m pip install --user pipenv
$env:PIPENV_VENV_IN_PROJECT = "1"
pipenv --python 3.12
pipenv install --dev
```

Si `pipenv` no está en PATH, usa `python -m pipenv` en lugar de `pipenv` en los comandos de esta guía. Si no encuentra Python 3.12, indica su ruta: `pipenv --python "C:\ruta\a\Python312\python.exe"`.

### Linux (Bash)

Instala Python 3.12, pip, pipx y el soporte de entornos virtuales con el gestor de tu distribución. Los nombres de paquetes y su disponibilidad dependen de la distribución. Instala Pipenv con `pipx` para evitar modificar el Python administrado por el sistema:

```bash
cd /ruta/al/proyecto/mlflow
python3.12 --version
pipx install pipenv
pipx ensurepath
# Si acabas de modificar PATH, abre otra terminal y vuelve a esta carpeta.
export PIPENV_VENV_IN_PROJECT=1
pipenv --python python3.12
pipenv install --dev
```

### macOS (Zsh o Bash)

Instala Python 3.12 desde python.org, o utiliza Homebrew si ya lo tienes:

```bash
brew install python@3.12 pipx
pipx install pipenv
pipx ensurepath
# Abre otra terminal si PATH acaba de cambiar.
cd /ruta/al/proyecto/mlflow
python3.12 --version
export PIPENV_VENV_IN_PROJECT=1
pipenv --python python3.12
pipenv install --dev
```

Los pasos restantes son iguales para los tres sistemas, salvo donde se indique otra cosa. No necesitas activar manualmente el entorno: `pipenv run` ejecuta cada comando dentro de él.

### Activar tu entorno de trabajo

Si Pipenv ya está instalado, no vuelvas a instalarlo. El comando `pip install --user pipenv` de la preparación inicial debe ejecutarse fuera de un entorno virtual.

En cualquiera de los tres sistemas puedes activar el entorno del proyecto con:

```text
pipenv shell
python --version
```

Dentro del entorno puedes ejecutar directamente `python -m src.train_iris --model-name iris-classifier`, por ejemplo. Para salir usa `exit`. Los comandos `pipenv run ...` de esta guía también funcionan sin activar manualmente el entorno.

## 3. Preparar los CSV y comprobar el entorno

Los dos CSV ya se incluyen en el proyecto. Para regenerarlos, usa:

```text
pipenv run prepare-data
```

Este paso exporta las copias que vienen con scikit-learn; no descarga archivos de Internet ni sobrescribe CSV existentes. Para regenerarlos explícitamente usa `pipenv run prepare-data --overwrite`. El entrenamiento nunca crea datos automáticamente: si falta un archivo, muestra un error y solicita este paso.

```text
pipenv run python --version
pipenv run test
```

Las pruebas usan bases SQLite temporales. Comprueban ambos pipelines, lectura y validación de CSV, versiones sucesivas, reutilización, promoción, rollback del clasificador, rechazo por las barreras de calidad y respuestas de la API de Iris.

## 4. Entrenar la primera versión

```text
pipenv run train-iris --model-name iris-classifier
```

El programa lee `data/iris/iris.csv`, separa los datos de forma reproducible y estratificada, entrena un `Pipeline` con `StandardScaler` y `LogisticRegression`, registra métricas y guarda el modelo completo. El mínimo de accuracy predeterminado es `0.90`. Puedes indicar otro CSV con el mismo esquema mediante `pipenv run train-iris --model-name iris-classifier --data ruta/iris.csv`.

Al terminar verás un JSON con `run_id`, `model_name`, `version` y `accuracy`. En un registro nuevo la primera versión será `1`. Usa siempre el número que aparezca en tu salida.

### Comparar distintos métodos de clasificación en Iris

`pipenv run train-iris --model-name iris-classifier` entrena **solo regresión logística** por defecto: los otros cuatro métodos no se ejecutan ni se rechazan. Para intentar los cinco con la misma configuración en un solo comando:

```text
pipenv run train-iris --model-name iris-classifier --all-methods
```

Cada método muestra en consola su Run ID, accuracy, F1 y estado de registro. Si no alcanza el mínimo, se indica **NO REGISTRADO** y el motivo; la ejecución, sus métricas y sus artefactos siguen disponibles en MLflow. Allí se guardan las etiquetas `registration_status=rejected`, `registration_reason` y el informe `registration.json`. Los candidatos registrados tienen `registration_status=registered` y el informe incluye su versión.

La comparación continúa si un método falla y termina con un resumen de todos los intentos. Un fallo técnico se muestra como `error` con su traceback en consola; es distinto de un rechazo por métricas. Si hay errores o rechazos, el comando devuelve código de salida 1 después de completar los intentos. No cambia automáticamente champion.

También puedes elegir un método por comando:

```text
pipenv run train-iris --model-name iris-classifier --method logistic-regression
pipenv run train-iris --model-name iris-classifier --method decision-tree
pipenv run train-iris --model-name iris-classifier --method random-forest
pipenv run train-iris --model-name iris-classifier --method knn
pipenv run train-iris --model-name iris-classifier --method svm
```

| Valor de `--method` | Método | Configuración principal |
|---|---|---|
| logistic-regression | Regresión logística (predeterminado) | C=1, máximo 300 iteraciones |
| decision-tree | Árbol de decisión | Profundidad sin límite explícito |
| random-forest | Bosque aleatorio | 100 árboles |
| knn | K vecinos cercanos | 5 vecinos |
| svm | Máquina de vectores de soporte | Kernel RBF, C=1 |

Los tres métodos basados en escalas o distancias usan StandardScaler; los árboles no necesitan escalado. Todos se guardan como un Pipeline completo, compatible con los mismos comandos `promote`, `predict` y con la API.

Conserva el mismo CSV y `--seed` (42 por defecto) para comparar los mismos datos de entrenamiento y evaluación. En MLflow UI abre **iris-training**, selecciona las ejecuciones y compara `accuracy` y `f1_macro` junto al parámetro `method`. El nombre de cada ejecución también identifica el método; `split.json` guarda los índices de las filas de ambas particiones.

`--c` modifica la regularización únicamente en regresión logística y SVM. Los parámetros reales del clasificador se registran en MLflow. Cada ejecución que supera el mínimo de accuracy crea una nueva versión de `iris-classifier`; no se cambia automáticamente el alias champion. Si no supera el mínimo, sus métricas siguen visibles, pero no se registra una versión nueva.

Para usar el método que elijas, promueve su número de versión y reinicia la API si estaba abierta. Iris es pequeño y puede haber empates; esta comparación es didáctica. Si eliges métodos repetidamente por sus resultados en esta partición, necesitarás validación cruzada y un conjunto final independiente para estimar su rendimiento sin sesgo de selección.

Se crean `mlflow.db` (experimentos y registro) y `artifacts/` (archivos de modelos). Conserva ambos para reutilizar los modelos. No se incluyen en Git.

## 5. Explorar MLflow

Abre otra terminal en la misma carpeta:

```text
pipenv run ui
```

Visita <http://127.0.0.1:5000>. En **Experiments** encontrarás `iris-training`, con parámetros, métricas y artefactos. En **Models** encontrarás `iris-classifier` con sus versiones. El entrenamiento utiliza directamente SQLite; no necesitas iniciar la interfaz antes de entrenar.

### Monitorear experimentos con MLflow UI

Mantén esa terminal abierta mientras trabajas. Puedes entrenar desde otra terminal y actualizar la página para ver las nuevas ejecuciones.

1. Abre **Experiments → iris-training**.
2. Revisa `accuracy` y `f1_macro` en la tabla de ejecuciones. Cada fila corresponde a un entrenamiento.
3. Selecciona dos o más ejecuciones y usa la opción de comparación para relacionar sus métricas con parámetros como `C` y `seed`.
4. Abre una ejecución para consultar parámetros, etiquetas, duración, estado y artefactos. La etiqueta `quality_gate` indica si pasó la evaluación.
5. Abre **Models → iris-classifier** para consultar las versiones y el alias `champion`. La salida de `promote` permite confirmar qué versión seleccionaste.

Para iniciar la interfaz sin el atajo del Pipfile, el comando equivalente es:

```text
pipenv run mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

MLflow UI muestra las métricas que registra nuestro código durante el entrenamiento. Este ejemplo no envía métricas por petición, latencia, deriva de datos ni accuracy real de producción. Para medir esta última necesitamos guardar predicciones y compararlas con etiquetas reales cuando estén disponibles. La API devuelve la versión utilizada para facilitar esa trazabilidad.

## 6. Seleccionar el modelo que se utilizará

```text
pipenv run promote --model-name iris-classifier --version 1
pipenv run predict --model-name iris-classifier
```

El primer comando asigna el alias `champion` a la versión elegida. El segundo carga el modelo registrado y clasifica una flor de ejemplo sin reentrenar. El resultado esperado es `setosa`.

También puedes cargar una versión concreta independientemente del alias:

```text
pipenv run predict --model-name iris-classifier --version 1
```

## 7. Servir predicciones con FastAPI

Después de promover una versión:

```text
pipenv run api
```

Abre <http://127.0.0.1:8000/docs>. Busca `POST /predict`, pulsa **Try it out** e introduce:

```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

La respuesta incluye `prediction` y `model_version`. Las medidas deben ser números finitos mayores que cero.

### Probar desde Windows PowerShell

```powershell
$body = @{ sepal_length = 5.1; sepal_width = 3.5; petal_length = 1.4; petal_width = 0.2 } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType 'application/json' -Body $body
Invoke-RestMethod -Uri http://127.0.0.1:8000/health
```

### Probar desde Linux o macOS

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
curl http://127.0.0.1:8000/health
```

## 8. Crear otra versión y volver a una anterior

```text
pipenv run train-iris --model-name iris-classifier --c 0.5
pipenv run promote --model-name iris-classifier --version 2
pipenv run predict --model-name iris-classifier
```

Compara ambas ejecuciones en MLflow. Cambiar `C` modifica la regularización; una versión más reciente no implica automáticamente una mejora. La promoción es una decisión explícita después de revisar métricas.

Para volver a la primera versión:

```text
pipenv run promote --model-name iris-classifier --version 1
pipenv run predict --model-name iris-classifier
```

**Reinicia la API con Ctrl+C y `pipenv run api` después de cambiar el alias.** La API resuelve el alias al iniciar y conserva esa versión en memoria para que sus respuestas sean consistentes.

## 9. Segundo modelo: clustering con Wine

Para comparar las cuatro cantidades de grupos predefinidas (2, 3, 4 y 5) en un solo comando:

```text
pipenv run train-cluster --model-name wine-kmeans --all-clusters
```

Esta opción compara **cantidades de grupos de K-Means**, no algoritmos distintos. Todos los intentos usan el mismo CSV, semilla y partición. Cada candidato aprobado crea una versión en `wine-kmeans`; el alias champion no se cambia automáticamente. La consola muestra silueta, inercia, versión y un resumen de registrados, rechazados o errores. Si un intento se rechaza o falla, se continúa con los siguientes y al final el comando devuelve código de salida 1; si todos se registran, devuelve 0.

En MLflow, los runs se llaman `kmeans-k2`, `kmeans-k3`, etc. El informe `registration.json` y las etiquetas `registration_status`/`registration_reason` explican los registros o rechazos por calidad. Si no se puede calcular silueta, el informe contiene `silhouette_test=null`; un fallo técnico anterior puede impedir generar el informe. `--all-clusters` y `--clusters` son alternativas: no se pueden combinar en el mismo comando. Sin ninguna de ellas se entrena únicamente con 3 grupos.

Wine es un dataset distinto: contiene medidas químicas de vinos, no flores. K-Means es un algoritmo de **clustering**, no de regresión. Agrupa observaciones similares sin aprender de `target` ni de `target_name`. La regresión logística del primer ejemplo, pese a su nombre, realiza clasificación.

```text
pipenv run train-cluster --model-name wine-kmeans
pipenv run promote --model-name wine-kmeans --version 1
pipenv run predict-clusters --model-name wine-kmeans
```

Usa la versión que devuelva el entrenamiento. Si tienes el entorno activado con `pipenv shell`, los comandos equivalentes son:

```text
python -m src.clustering.train_cluster --model-name wine-kmeans
python -m src.promote --model-name wine-kmeans --version 1
python -m src.clustering.predict --model-name wine-kmeans
```

Se reserva el 20 % de las filas para evaluación; StandardScaler y K-Means se ajustan únicamente con el resto. La predicción carga el pipeline completo desde MLflow y devuelve el cluster de cada fila del CSV. Los identificadores de cluster son arbitrarios: no equivalen a las clases originales ni miden calidad del vino.

Para probar otra cantidad de grupos y reutilizar una versión concreta:

```text
pipenv run train-cluster --model-name wine-kmeans --clusters 2
pipenv run predict-clusters --model-name wine-kmeans --version 2
```

Para promover esa versión o volver a una anterior, usa `pipenv run promote --model-name wine-kmeans --version NUMERO`. El alias de Wine es independiente del alias de Iris. Puedes predecir otro CSV con las mismas 13 entradas mediante `pipenv run predict-clusters --model-name wine-kmeans --data ruta/nuevos_vinos.csv`; no necesita etiquetas.

En MLflow UI abre **wine-clustering** y compara `silhouette_test`, `inertia_train` y el parámetro `clusters`. Silhouette se calcula sobre datos reservados y escalados; cuanto mayor, mejor separación. Inertia mide distancias a los centroides en entrenamiento. No compares estas métricas con la accuracy de Iris. El mínimo de silhouette es 0 y se puede ajustar con `--min-silhouette`.

La API HTTP del proyecto sigue sirviendo el clasificador Iris. El segundo modelo se reutiliza mediante su comando de predicción por CSV.

## 10. Estructura del proyecto

```text
Pipfile                 Dependencias, Python y comandos
Pipfile.lock            Versiones exactas resueltas por Pipenv
src/config.py           Configuración y esquema de entrada
src/prepare_data.py     Exportación explícita de datasets a CSV
src/data.py             Lectura, validación y hash de CSV
src/train_iris.py            Entrenamiento, evaluación y registro
src/clustering/train_cluster.py Entrenamiento y registro de K-Means sobre Wine
src/clustering/predict.py Reutilización de K-Means desde el registro
src/promote.py          Promoción y rollback mediante alias
src/predict.py          Carga y reutilización del modelo
src/api.py              Servicio HTTP
tests/test_pipeline.py  Prueba del ciclo de vida completo
.env.example            Configuración opcional de ejemplo
data/iris/iris.csv       Datos locales para clasificación
data/iris/diccionario_datos.md  Diccionario de Iris
data/wine/wine.csv       Datos locales para clustering
data/wine/diccionario_datos.md  Diccionario de Wine
```

MLflow versiona los modelos; Git puede versionar el código, los CSV pequeños, sus diccionarios y `Pipfile.lock`. Cada ejecución conserva el hash del CSV completo y su copia como artefacto, pero este ejemplo no incorpora un sistema completo de versionado de datos.

## 11. Dependencias y configuración

Usamos pandas para tablas, scikit-learn para el pipeline, MLflow para experimentos y registro, FastAPI y Uvicorn para la API, pytest y HTTPX para pruebas.

Cuando exista `Pipfile.lock`, otra persona puede reproducir las dependencias con:

```text
pipenv sync --dev
```

Para cambiar dependencias, edita `Pipfile`, ejecuta `pipenv lock` y después `pipenv sync --dev`. Conserva el lock en el repositorio.

Opcionalmente copia `.env.example` a `.env`; Pipenv carga este archivo. Las variables son `MLFLOW_TRACKING_URI`, `MODEL_NAME` (Iris/API), `WINE_MODEL_NAME` (Wine) y `MODEL_ALIAS`. Los valores predeterminados funcionan sin configuración adicional. Si cambias la URI, la interfaz MLflow debe usar esa misma URI con `pipenv run mlflow ui --backend-store-uri <URI>`.

## 12. Problemas frecuentes

- **Alias `champion` inexistente:** primero entrena y ejecuta `pipenv run promote --model-name iris-classifier --version NUMERO`.
- **Modelo o versión inexistente:** revisa el número devuelto por entrenamiento y utiliza la misma base de datos.
- **Puerto ocupado:** detén el proceso que lo usa o ejecuta Uvicorn/MLflow con otro `--port`.
- **Error de instalación:** confirma Python 3.12, acceso a PyPI y que estás dentro de la carpeta correcta.
- **La API sigue con la versión anterior:** reiníciala después de promover.

## Referencias

- [Registro de modelos de MLflow](https://mlflow.org/docs/latest/model-registry)
- [Flujo de trabajo y alias de modelos](https://www.mlflow.org/docs/latest/ml/model-registry/workflow/)
- [Pipenv](https://pipenv.pypa.io/)
- [Python 3.12](https://www.python.org/downloads/)
