# Ejecutar desde cero y reiniciar los modelos locales

Guía para seguir el proyecto paso a paso en **Windows, Linux o macOS**. Primero prepara el entorno de tu sistema y después sigue los pasos comunes. Al final encontrarás cómo borrar los entrenamientos locales y repetir la práctica.

[Volver al README principal](../README.md) · [Qué significa cada registro de MLflow](README_REGISTROS_MLFLOW.md)

## 1. Preparar el entorno según tu sistema

Necesitas Python **3.12**, Pipenv y esta carpeta del proyecto con su `Pipfile.lock`. La primera instalación necesita acceso a Internet. Los CSV ya están incluidos.

Si Pipenv ya está instalado, omite su instalación. Si estás dentro de otro entorno virtual, sal primero: `deactivate` para un venv activado directamente o `exit` si entraste mediante `pipenv shell`. Evita activar entornos virtuales uno dentro de otro.

### Windows: PowerShell

Instala Python 3.12 desde python.org si todavía no lo tienes. Abre una terminal nueva y ejecuta:

```powershell
cd D:\pacd\mlflow
python --version
```

Debe mostrar Python 3.12.x. Si tienes varias versiones, puedes indicar a Pipenv la ruta completa del ejecutable de Python 3.12.

Instala Pipenv una sola vez, **fuera de un entorno virtual**:

```powershell
python -m pip install --user pipenv
```

Si `pipenv` no se reconoce, abre otra terminal o usa `python -m pipenv` en su lugar. Después crea el entorno dentro de `.venv` e instala las versiones del lock:

```powershell
$env:PIPENV_VENV_IN_PROJECT = "1"
pipenv --python 3.12
pipenv sync --dev
pipenv shell
python --version
```

Si aparece `Can not perform a '--user' install`, ejecutaste la instalación de Pipenv dentro de un entorno virtual. Sal de ese entorno antes de instalar Pipenv. Para instalar las dependencias de este proyecto usa `pipenv sync --dev`.

### Linux: Bash

Instala Python 3.12, el soporte de entornos virtuales y pipx con el gestor de paquetes de tu distribución. Los nombres y la disponibilidad de paquetes dependen de la distribución; no todos los sistemas incluyen Python 3.12 en sus repositorios predeterminados.

```bash
cd /ruta/al/proyecto/mlflow
python3.12 --version
pipx install pipenv
pipx ensurepath
```

Si acabas de modificar PATH, abre otra terminal y vuelve a la carpeta del proyecto. Luego:

```bash
export PIPENV_VENV_IN_PROJECT=1
pipenv --python python3.12
pipenv sync --dev
pipenv shell
python --version
```

### macOS: Zsh o Bash

Si usas Homebrew, puedes instalar los requisitos así:

```bash
brew install python@3.12 pipx
pipx install pipenv
pipx ensurepath
```

También puedes instalar Python 3.12 desde python.org. Si acabas de modificar PATH, abre otra terminal. Después:

```bash
cd /ruta/al/proyecto/mlflow
python3.12 --version
export PIPENV_VENV_IN_PROJECT=1
pipenv --python python3.12
pipenv sync --dev
pipenv shell
python --version
```

### Entender la activación

`pipenv shell` activa el entorno del proyecto. Para salir, escribe `exit`. Cada terminal tiene su propia activación.

Los comandos siguientes usan `pipenv run`, que también funcionan sin activar manualmente el entorno. Si lo tienes activado, puedes usar los módulos directamente:

| Con Pipenv | Dentro del entorno activado |
|---|---|
| `pipenv run prepare-data` | `python -m src.prepare_data` |
| `pipenv run train-iris --model-name iris-classifier` | `python -m src.supervised.train_iris --model-name iris-classifier` |
| `pipenv run train-cluster --model-name wine-kmeans` | `python -m src.clustering.train_cluster --model-name wine-kmeans` |
| `pipenv run predict --model-name iris-classifier` | `python -m src.supervised.predict --model-name iris-classifier` |
| `pipenv run predict-clusters --model-name wine-kmeans` | `python -m src.clustering.predict --model-name wine-kmeans` |

No tienes que ejecutar ambas columnas: son dos formas de hacer lo mismo.

## 2. Cargar y entender los datos

Los archivos son:

- `data/iris/iris.csv`: flores para clasificación.
- `data/wine/wine.csv`: vinos para clustering.

Si faltan, créalos con:

```text
pipenv run prepare-data
```

El comando exporta las copias incluidas en scikit-learn y conserva los CSV que ya existen. No descarga datos desde Internet. Solo si quieres regenerar y sobrescribir los CSV usa `pipenv run prepare-data --overwrite`.

Antes de entrenar, consulta los diccionarios: [Iris](../data/iris/diccionario_datos.md) y [Wine](../data/wine/diccionario_datos.md).

## 3. Comprobar que el proyecto funciona

```text
pipenv run test
```

Las pruebas usan bases temporales y no crean versiones en tu registro de trabajo. La comprobación incluye entrenamiento, registro y reutilización de los cinco métodos de Iris, además del flujo de clustering y la API.

## 4. Entrenar Iris

```text
pipenv run train-iris --model-name iris-classifier --method logistic-regression
```

El programa lee el CSV, reserva el 20 % para evaluar, entrena con el resto, registra métricas y guarda el pipeline. Si iguala o supera la accuracy mínima actual de 0.91, registra una versión de `iris-classifier`. Puedes configurar otro mínimo con `--min-accuracy`; no todos los métodos tienen por qué aprobar.

Anota el número `version` de la salida. En un registro vacío será 1, pero si ya hiciste entrenamientos puede ser otro. Una ejecución fallida no garantiza la creación de una versión.

Para comparar más métodos con el mismo CSV y la misma semilla predeterminada:

```text
pipenv run train-iris --model-name iris-classifier --method decision-tree
pipenv run train-iris --model-name iris-classifier --method random-forest
pipenv run train-iris --model-name iris-classifier --method knn
pipenv run train-iris --model-name iris-classifier --method svm
```

## 5. Abrir MLflow UI y comparar

En **otra terminal**, entra a la misma carpeta del proyecto y ejecuta:

```text
pipenv run ui
```

Abre <http://127.0.0.1:5000>. Mantén esa terminal abierta.

1. En **Experiments → iris-training**, selecciona ejecuciones para comparar `method`, `accuracy` y `f1_macro`.
2. Abre una ejecución para revisar sus parámetros, etiquetas y archivos.
3. En **Models → iris-classifier**, consulta las versiones y su ejecución de origen.

Los indicadores se guardan en `mlflow.db`; los modelos y archivos, en `artifacts/`. La interfaz presenta esos registros de forma visual.

## 6. Elegir una versión y predecir

Los ejemplos indican `--model-name` para identificar el registro. Mantén el mismo nombre desde el entrenamiento hasta la promoción y la predicción. Iris usa `iris-classifier` y Wine usa `wine-kmeans`; sus alias champion son independientes. Si eliges un nombre propio, por ejemplo `iris-clase`, sustitúyelo en los tres pasos. Los registros anteriores no se renombran ni se borran al elegir otro nombre.

Este ejemplo elige la versión 1. Sustitúyela por la que hayas decidido usar:

```text
pipenv run promote --model-name iris-classifier --version 1
pipenv run predict --model-name iris-classifier
```

`promote` asigna el alias `champion`; `predict` carga esa versión y clasifica una flor de ejemplo. No vuelve a entrenar. La selección es manual: entrenar otro método no reemplaza automáticamente al champion.

## 7. Iniciar y probar la API de Iris

La API carga el nombre indicado por la variable `MODEL_NAME`, con `iris-classifier` como valor predeterminado. Si entrenaste con otro nombre de Iris, configura esa variable antes de iniciar el servidor (y en `.env` si lo usas).

PowerShell:

```powershell
$env:MODEL_NAME = "iris-classifier"
```

Linux o macOS:

```bash
export MODEL_NAME=iris-classifier
```

En otra terminal, desde la carpeta del proyecto:

```text
pipenv run api
```

Abre <http://127.0.0.1:8000/docs>. En `POST /predict`, pulsa **Try it out** y utiliza:

```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

La respuesta esperada para este ejemplo es `setosa`, acompañada de `model_name` y `model_version`. Si cambias el nombre o el alias champion, detén la API con Ctrl+C y vuelve a ejecutar `pipenv run api` para cargar la versión elegida.

## 8. Entrenar el segundo modelo: Wine

```text
pipenv run train-cluster --model-name wine-kmeans --clusters 3
```

K-Means agrupa vinos usando sus 13 características. No usa las clases originales del CSV. Se evalúa con silueta y se registra como `wine-kmeans` si pasa su barrera de calidad.

Con el número de versión devuelto, por ejemplo 1:

```text
pipenv run promote --model-name wine-kmeans --version 1
pipenv run predict-clusters --model-name wine-kmeans
```

Para comparar distintas cantidades de grupos:

Puedes ejecutar todos los valores predefinidos (2, 3, 4 y 5) juntos:

```text
pipenv run train-cluster --model-name wine-kmeans --all-clusters
```

Se conserva K-Means como método. Cada intento tiene su propio run y, si pasa el mínimo, su versión. El resumen muestra silueta, inercia y estado; continúa tras rechazos o errores y no cambia champion. No combines `--all-clusters` con `--clusters`. También puedes ejecutar cantidades individuales:

```text
pipenv run train-cluster --model-name wine-kmeans --clusters 2
pipenv run train-cluster --model-name wine-kmeans --clusters 4
pipenv run train-cluster --model-name wine-kmeans --clusters 5
```

En MLflow UI abre **wine-clustering** y compara `clusters`, `silhouette_test` e `inertia_train`. No compares silueta con la accuracy de Iris. Los números de cluster son etiquetas arbitrarias, no las clases originales del vino.

### Procesar un lote y obtener un CSV nuevo

El archivo `data/wine/nuevos_vinos.csv` contiene cinco muestras de demostración tomadas del dataset original, sin etiquetas. Con un champion de Wine seleccionado:

```text
pipenv run predict-clusters --model-name wine-kmeans --data data/wine/nuevos_vinos.csv
```

Cada ejecución crea un archivo como `outputs/wine/nuevos_vinos_predictions_20261216T153012_123456Z.csv`. Conserva todas las columnas y el orden de las filas del archivo de entrada, y añade **cluster_id**. La fecha y hora UTC con microsegundos distinguen las ejecuciones. La consola devuelve su ruta exacta en `output_csv`, junto con el nombre y la versión del modelo y el número de filas `rows`.

Para un archivo propio, cambia `--data` por su ruta; debe incluir las 13 variables de Wine, pero puede tener columnas adicionales que se conservarán. Las clases originales no se usan para predecir. Sin `--data` se procesa Wine completo. Es una operación batch manual sin planificación. Al terminar registra tiempos y número de filas en **wine-inference** de MLflow; el CSV sigue guardándose en outputs/wine y no se sube como artefacto del monitoreo.

Para una ruta exacta distinta, añade `--output outputs/wine/mi_lote.csv`. Esa ruta debe ser nueva: no se sobrescribe si ya existe. Se rechaza también una entrada que ya contenga `cluster_id`. Los resultados de `outputs/` están excluidos de Git y el reinicio del historial los conserva.

### Abrir el formulario HTML de Iris

Con la API de Iris iniciada, abre otra terminal de la raíz y ejecuta:

```text
pipenv run python frontend/server.py
```

Abre <http://127.0.0.1:8080>. La pantalla muestra la respuesta de la API sin entrenar ni cambiar champion. Necesita su servidor local y la API encendidos. No se abre con doble clic ni sirve las predicciones de Wine. Para detalles, consulta la [guía de la interfaz](../frontend/README.md).

### Ver tiempos y consultas en MLflow

Las métricas se registran automáticamente en el MLflow local. No hace falta contratar un servicio ni ejecutar un benchmark separado. Tras actualizar el código, reinicia la API y usa el formulario; en **Experiments → iris-inference** verás promedio y p95 de latencia, cantidad de consultas y errores, asociados al modelo y su versión. Cada arranque de API tiene un run propio. Actualiza la página de MLflow para ver nuevos puntos.

Para Wine basta con ejecutar predict-clusters. En **wine-inference** verás un run por lote completado, con tiempo de inferencia, carga del modelo, exportación, total y número de filas. La velocidad no indica que la clasificación o los grupos sean correctos. El detalle de cada indicador está en la guía de registros.

## 9. Borrar los modelos locales y empezar de nuevo

Este reinicio elimina **todos los experimentos, métricas, versiones y alias de la base local**, junto con sus archivos de modelos. Conserva el código, los CSV, sus diccionarios, el Pipfile, el lock, `.venv` y los resultados batch de `outputs/`. Si quieres conservar algún entrenamiento, guarda antes una copia de `mlflow.db` y `artifacts/` juntos, con los procesos detenidos.

Los comandos siguientes corresponden a la configuración local predeterminada: SQLite en `mlflow.db` y archivos en `artifacts/`. Si cambiaste `MLFLOW_TRACKING_URI`, la ubicación de artefactos o usas un servidor remoto, identifica primero esas ubicaciones: este borrado local puede no reiniciar el registro que estás utilizando.

### Antes de borrar, en cualquier sistema

1. Espera a que terminen los entrenamientos.
2. Detén MLflow UI y la API con **Ctrl+C** en sus terminales.
3. Entra en la carpeta del proyecto y comprueba la ubicación. No elimines el directorio completo del proyecto.

### Windows: PowerShell

El proyecto incluye un script que localiza su propia carpeta, verifica los destinos y solicita confirmación antes de eliminar. Primero puedes ver qué borraría sin cambiar nada:

```powershell
cd D:\pacd\mlflow
.\reset-mlflow.ps1 -WhatIf
```

Después de detener los procesos, ejecuta el reinicio y confirma:

```powershell
.\reset-mlflow.ps1
```

El script elimina `mlflow.db`, sus posibles archivos auxiliares y `artifacts/`. Conserva los CSV y el entorno. Si PowerShell bloquea el script por su política de ejecución, puedes invocarlo para esa ejecución sin cambiar la configuración permanente:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\reset-mlflow.ps1
```

También puedes hacer el borrado manual siguiente. Para este proyecto, la ruta es `D:\pacd\mlflow`. El bloque comprueba que estés en esa carpeta antes de eliminar. Si lo ejecutas desde otra ubicación del proyecto, adapta ambas rutas a tu ubicación real.

```powershell
Set-Location -LiteralPath 'D:\pacd\mlflow'
if ((Get-Location).Path -ne 'D:\pacd\mlflow') {
    throw 'No estás en la carpeta esperada; se cancela el borrado.'
}
Get-Location

# Base de datos y posibles archivos auxiliares de SQLite.
foreach ($databaseFile in @('mlflow.db', 'mlflow.db-wal', 'mlflow.db-shm', 'mlflow.db-journal')) {
    if (Test-Path -LiteralPath $databaseFile) {
        Remove-Item -LiteralPath $databaseFile
    }
}

# Ruta absoluta y concreta de los archivos de modelos de este proyecto.
if (Test-Path -LiteralPath 'D:\pacd\mlflow\artifacts') {
    Remove-Item -LiteralPath 'D:\pacd\mlflow\artifacts' -Recurse
}
```

### Linux: Bash

Sustituye `/ruta/al/proyecto/mlflow` por la ruta real. Comprueba la salida de `pwd` antes de continuar. La comprobación evita borrar si no encuentra archivos característicos del proyecto.

```bash
cd /ruta/al/proyecto/mlflow
pwd
if [ -f Pipfile ] && [ -f src/supervised/train_iris.py ] && [ -f src/clustering/train_cluster.py ]; then
    rm -f -- ./mlflow.db ./mlflow.db-wal ./mlflow.db-shm ./mlflow.db-journal
    rm -rf -- ./artifacts
else
    echo 'No se reconoce la carpeta del proyecto; no se borra nada.'
fi
```

### macOS: Zsh o Bash

Sustituye la ruta por la real y comprueba `pwd` antes de continuar:

```bash
cd /ruta/al/proyecto/mlflow
pwd
if [ -f Pipfile ] && [ -f src/supervised/train_iris.py ] && [ -f src/clustering/train_cluster.py ]; then
    rm -f -- ./mlflow.db ./mlflow.db-wal ./mlflow.db-shm ./mlflow.db-journal
    rm -rf -- ./artifacts
else
    echo 'No se reconoce la carpeta del proyecto; no se borra nada.'
fi
```

Los archivos auxiliares pueden no existir; los comandos contemplan ese caso. El proyecto actual no requiere borrar `mlruns/` para reiniciar su registro SQLite. Si conservas datos de otras pruebas allí, revísalos por separado.

### Volver a ejecutar después del borrado

El entorno ya está instalado y los CSV siguen disponibles. No necesitas reinstalar dependencias ni regenerar datos:

```text
pipenv run train-iris --model-name iris-classifier --method logistic-regression
pipenv run promote --model-name iris-classifier --version 1
pipenv run predict --model-name iris-classifier
```

En una terminal adicional:

```text
pipenv run ui
```

Se crea una nueva base local al usar MLflow y se recrean los archivos necesarios al entrenar. Para Wine repite el paso 8; sus versiones también empiezan en 1 si el registro quedó completamente vacío.

## 10. Validar el SHA-256 de un entrenamiento

La huella identifica los bytes del CSV completo, incluidas sus etiquetas. No depende del método de clasificación ni del número de clusters. Se registra en MLflow como etiqueta `dataset_sha256`.

### Windows: PowerShell

Desde la carpeta del proyecto, calcula la huella y entrena usando ese mismo archivo:

```powershell
(Get-FileHash -LiteralPath .\data\iris\iris.csv -Algorithm SHA256).Hash.ToLowerInvariant()
pipenv run train-iris --model-name iris-classifier --method logistic-regression
```

Para Wine:

```powershell
(Get-FileHash -LiteralPath .\data\wine\wine.csv -Algorithm SHA256).Hash.ToLowerInvariant()
pipenv run train-cluster --model-name wine-kmeans --clusters 3
```

### Linux

```bash
sha256sum data/iris/iris.csv
pipenv run train-iris --model-name iris-classifier --method logistic-regression
```

### macOS

```bash
shasum -a 256 data/iris/iris.csv
pipenv run train-iris --model-name iris-classifier --method logistic-regression
```

### Comparar con MLflow

1. Anota el `run_id` devuelto por el entrenamiento.
2. Abre MLflow UI con `pipenv run ui` y localiza esa ejecución en `iris-training` o `wine-clustering`.
3. En las etiquetas (Tags), consulta `dataset_sha256`.
4. Compara los 64 caracteres con el resultado del comando: deben ser iguales. Mayúsculas o minúsculas no cambian el significado hexadecimal.

El mismo archivo en dos métodos de Iris debe producir el mismo hash aunque cambien las métricas. Si modificas los bytes del CSV y entrenas otra vez, el nuevo run tendrá otra huella. No hace falta editar tus datos originales para demostrarlo: también puedes descargar la copia guardada en los artefactos del run y calcular su SHA-256; debe coincidir con la etiqueta de ese run.

Si no coinciden, comprueba la ejecución seleccionada, la ruta pasada mediante `--data` y si el archivo cambió después de entrenar. El hash no impide cambios ni evita por sí mismo la fuga de información. No edites el CSV mientras el entrenamiento está ejecutándose.

## 11. Cerrar la práctica

Detén la API y MLflow UI con Ctrl+C. Si activaste el entorno con `pipenv shell`, escribe `exit` para salir de esa shell. Tus modelos permanecen guardados para la siguiente sesión, salvo que hayas ejecutado el reinicio del paso 9.

[Volver al README principal](../README.md)
