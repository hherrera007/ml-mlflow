# Cómo leer los registros de MLflow, nivel principiante

Esta guía explica lo que guarda **este proyecto** y cómo interpretarlo. Para ejecutar los comandos y preparar el entorno, vuelve al [README principal](../README.md).

## 1. Qué es un registro

Piensa en MLflow como un cuaderno de laboratorio. Cada vez que entrenas, abres una página nueva y apuntas qué datos usaste, cómo configuraste el algoritmo y qué resultados obtuviste.

| Concepto | Qué significa aquí | Ejemplo |
|---|---|---|
| Experimento | Carpeta lógica que reúne entrenamientos de una tarea | `iris-training` o `wine-clustering` |
| Ejecución o run | Un intento de entrenamiento con una configuración concreta | Entrenar Iris con Random Forest y seed 42 |
| Parámetro | Una configuración elegida antes de entrenar | `method=random-forest`, `clusters=3` |
| Métrica | Un resultado calculado después de entrenar | `accuracy=0.9667` |
| Etiqueta o tag | Una anotación que describe la ejecución | `quality_gate=passed` |
| Artefacto | Un archivo asociado al entrenamiento | CSV utilizado, esquema o modelo |
| Modelo registrado | Una colección de versiones que resuelven la misma tarea | `iris-classifier` o `wine-kmeans` |
| Versión | Una entrega concreta de un modelo registrado | Versión `2` de `iris-classifier` |
| Alias | Un nombre que apunta a una versión elegida | `champion` apunta a la versión `2` |

**Una ejecución no siempre produce una versión.** Si falla el entrenamiento o no pasa la barrera de calidad, puede quedar una ejecución con métricas y archivos, pero no una versión registrada.

## 2. Identificadores y estado de una ejecución

En **Experiments**, abre una ejecución para consultar su detalle. Los nombres exactos de las secciones pueden variar con la versión de MLflow.

| Campo | Significado |
|---|---|
| Nombre de ejecución | En Iris muestra el método, por ejemplo `knn`. En Wine indica la cantidad de grupos, por ejemplo `kmeans-k3`. No es un identificador único. |
| Experiment ID | Identificador interno de la carpeta lógica del experimento. |
| Run ID / `run_id` | Identificador único del entrenamiento; permite relacionar sus métricas con el modelo generado. |
| Start time | Momento en que empezó el entrenamiento. |
| End time / Duration | Momento en que terminó y tiempo que duró. La duración incluye registro y guardado, no solo el ajuste del algoritmo. |
| Status | Estado técnico: en ejecución, finalizado, fallido o interrumpido, según cómo terminó. |
| Artifact URI | Ubicación donde MLflow conserva los archivos de esa ejecución. |

Un estado finalizado indica que el programa terminó correctamente. La selección del modelo para uso se consulta aparte, mediante el alias `champion`. Una barrera de calidad fallida provoca una excepción en nuestro código y la ejecución queda como fallida.

## 3. Parámetros comunes de Iris

| Registro | Qué significa | Cómo se usa |
|---|---|---|
| `method` | Algoritmo de clasificación elegido | `logistic-regression`, `decision-tree`, `random-forest`, `knn` o `svm` |
| `model_name` | Registro de modelos donde se guardará el candidato si aprueba | Se elige con `--model-name`; por defecto `iris-classifier`. No es el nombre del algoritmo. |
| `seed` | Semilla usada al dividir los datos | Predeterminado 42. Conserva el mismo CSV y seed para comparar las mismas filas. |
| `test_size` | Proporción reservada para evaluar | 0.2 equivale al 20 %. El resto se usa para entrenar. |
| `min_accuracy` | Accuracy mínima para registrar una versión | Predeterminado actual 0.91, es decir, 91 %. Se cambia con --min-accuracy. No significa que el modelo haya obtenido ese resultado. |
| `random_state` | Semilla interna del algoritmo, cuando existe | Se configura con el mismo valor de seed. KNN no tiene este parámetro. |

La división de Iris es estratificada: intenta conservar las proporciones de especies en ambas particiones. Cada run incluye `split.json` con los índices de las filas utilizadas.

## 4. Parámetros de cada clasificador

Además de los anteriores, registramos los parámetros reales de scikit-learn mediante `get_params()`. Algunos tienen valores predeterminados y todavía no tienen una opción propia en nuestra línea de comandos. Para modificarlos habría que ampliar el código. Los parámetros disponibles pueden cambiar al actualizar las dependencias; `Pipfile.lock` fija las versiones del entorno.

`None` indica que no se configura un valor explícito y su efecto depende del parámetro. `True` y `False` significan activado y desactivado. Si aparece el texto `deprecated`, la librería está marcando una opción antigua: no es una métrica ni significa por sí solo que el entrenamiento falló.

### Regresión logística

Clasifica flores calculando puntuaciones y probabilidades para las especies.

| Parámetro | Significado |
|---|---|
| `C` | Inverso de la fuerza de regularización. Un valor menor implica mayor regularización. Se cambia con `--c`. |
| `max_iter` | Máximo de iteraciones del entrenamiento; aquí 300. |
| `solver` | Procedimiento numérico usado para ajustar el modelo. |
| `dual` | Si se utiliza una formulación dual de la optimización, cuando el solver la admite. Aquí False. |
| `tol` | Tolerancia utilizada para decidir cuándo dejar de iterar. |
| `fit_intercept` | Si aprende un término independiente. |
| `class_weight` | Pesos de las clases; `None` significa sin ponderación explícita. |
| `l1_ratio` / `penalty`, si aparecen | Configuración del tipo de regularización. Su disponibilidad depende de la versión de scikit-learn. |
| `intercept_scaling`, si aparece | Configuración del intercepto para determinados solvers; puede no tener efecto con el solver elegido. |
| `warm_start` | Si se reutiliza un ajuste anterior al volver a llamar a fit; este proyecto crea un modelo nuevo en cada run. |
| `n_jobs`, si aparece | Configuración de paralelismo donde el algoritmo la admite. |
| `verbose` | Nivel de mensajes del algoritmo. |

### Árbol de decisión y Random Forest

Un árbol aprende reglas; Random Forest combina las decisiones de muchos árboles.

| Parámetro | Significado |
|---|---|
| `criterion` | Criterio para elegir las divisiones del árbol. |
| `max_depth` | Profundidad máxima; `None` indica que no se fija un límite explícito de profundidad. |
| `min_samples_split` | Mínimo de muestras necesario para dividir un nodo. |
| `min_samples_leaf` | Mínimo de muestras que debe conservar una hoja. |
| `min_weight_fraction_leaf` | Peso mínimo proporcional que debe conservar una hoja. |
| `max_features` | Cuántas variables se consideran al buscar cada división. |
| `max_leaf_nodes` | Número máximo de hojas; `None` deja que lo determinen los demás criterios. |
| `min_impurity_decrease` | Mejora mínima exigida para realizar una división. |
| `ccp_alpha` | Intensidad de poda para simplificar los árboles. |
| `class_weight` | Ponderación opcional de las clases. |
| `monotonic_cst`, si aparece | Restricciones de monotonía; `None` indica que no se configuran. |
| `splitter` | Estrategia para buscar divisiones en el árbol de decisión individual. |
| `n_estimators` | Cantidad de árboles del bosque; aquí 100. Solo Random Forest. |
| `bootstrap` | Si cada árbol del bosque recibe una muestra con reemplazo. |
| `max_samples` | Tamaño de las muestras bootstrap, cuando están habilitadas. |
| `oob_score` | Si calcula evaluación con muestras excluidas del bootstrap; no se activa aquí. |
| `n_jobs` | Paralelismo del bosque. |
| `warm_start` | Si un ajuste posterior conserva árboles existentes; no se reutilizan ajustes aquí. |
| `verbose` | Nivel de mensajes del bosque. |

### KNN: vecinos cercanos

Busca las flores conocidas más parecidas y vota entre sus especies.

| Parámetro | Significado |
|---|---|
| `n_neighbors` | Cuántos vecinos consulta; aquí 5. |
| `weights` | Cómo pesa el voto de cada vecino. |
| `algorithm` | Estrategia de búsqueda de vecinos. |
| `leaf_size` | Tamaño de hoja para las estructuras de búsqueda que lo usan. |
| `metric` | Forma de medir distancia. |
| `p` | Exponente de Minkowski: p=2 corresponde a distancia euclídea. |
| `metric_params` | Opciones adicionales de la distancia, si existen. |
| `n_jobs` | Paralelismo de las búsquedas. |

### SVM

Aprende fronteras entre especies; el kernel RBF permite fronteras no lineales.

| Parámetro | Significado |
|---|---|
| `C` | Control de regularización y penalización de errores; se cambia con `--c`. |
| `kernel` | Función usada para construir la separación; aquí `rbf`. |
| `gamma` | Alcance de influencia de las muestras en kernels como RBF. |
| `degree` | Grado para el kernel polinómico; no se utiliza con RBF. |
| `coef0` | Término independiente para ciertos kernels; no se utiliza con RBF. |
| `shrinking` | Si utiliza una optimización para acelerar el ajuste. |
| `probability` | Si aprende estimaciones de probabilidad; aquí no se necesitan para predecir clases. |
| `tol` | Tolerancia de parada. |
| `cache_size` | Memoria de caché del kernel, en MB. |
| `class_weight` | Ponderación opcional de las clases. |
| `max_iter` | Límite de iteraciones; -1 significa sin límite explícito. |
| `decision_function_shape` | Formato de las puntuaciones de decisión multiclase. |
| `break_ties` | Si aplica un criterio adicional para resolver empates. |
| `verbose` | Nivel de mensajes del algoritmo. |

## 5. Métricas de Iris

| Registro | Interpretación | Qué buscar |
|---|---|---|
| `accuracy` | Proporción de flores de evaluación cuya especie se predijo correctamente | Mayor es mejor. 0.9 equivale al 90 %. |
| `f1_macro` | Promedio del F1 de las tres especies, dando el mismo peso a cada una | Mayor es mejor; va de 0 a 1. Considera precisión y capacidad de encontrar los casos de cada especie. |

Ejemplo: acertar 29 de las 30 flores de evaluación da accuracy aproximada de 0.9667. Puede haber empates entre algoritmos porque Iris es pequeño. La comparación usa datos reservados, pero elegir muchas veces según esos resultados puede sesgar la elección; para una evaluación final más sólida se necesitarían validación cruzada y datos finales independientes.

## 6. Parámetros y métricas de Wine

| Registro | Tipo | Significado |
|---|---|---|
| `clusters` | Parámetro | Número de grupos solicitados a K-Means, por defecto 3. Se cambia con `--clusters`. |
| `model_name` | Parámetro | Nombre elegido para el registro de Wine con `--model-name`; por defecto `wine-kmeans`. |
| `seed` | Parámetro | Semilla de la división y del ajuste de K-Means, por defecto 42. |
| `test_size` | Parámetro | Parte reservada para evaluación, aquí 0.2. |
| `min_silhouette` | Parámetro | Mínimo de silueta requerido para registrar el modelo, por defecto 0. Se cambia con `--min-silhouette`. |
| `silhouette_test` | Métrica | Separación y cohesión de los grupos sobre las filas reservadas y escaladas. Va de -1 a 1; mayor suele ser mejor. |
| `inertia_train` | Métrica | Suma de distancias cuadradas de las filas de entrenamiento a sus centroides, después del escalado. |

Silueta cercana a 1 sugiere grupos bien separados; cercana a 0, grupos que se mezclan; negativa puede indicar asignaciones poco adecuadas. La inercia suele bajar al aumentar los grupos: **no elijas la cantidad de clusters solo por tener menor inercia**.

K-Means usa además `n_init=10`: intenta diez inicializaciones para ajustar el modelo. Este valor está en el código y en el modelo guardado, pero actualmente no se registra como parámetro independiente en MLflow.

Wine no utiliza `target` ni `target_name` para entrenar ni para calcular silueta. Los identificadores de grupos son arbitrarios y pueden cambiar entre versiones. No compares su silueta con la accuracy de Iris: miden cosas diferentes.

## 7. Etiquetas o tags

| Registro | Significado |
|---|---|
| `dataset` | Nombre descriptivo del CSV: `iris.csv` o `wine.csv`. Si se pasa otra ruta, este nombre sigue identificando la familia del dataset. |
| `dataset_sha256` | Huella del CSV completo utilizado. Un cambio en sus bytes cambia la huella, incluso si solo cambia el formato del archivo. |
| `purpose=educational` | Anotación del propósito didáctico del entrenamiento de Iris. |
| `task=clustering` | Anotación del tipo de tarea en Wine. |
| `quality_gate=passed` | Superó la barrera configurada: accuracy mínima en Iris o silueta mínima en Wine. |
| `quality_gate=failed` | No superó la barrera o no fue posible calcular silueta con los grupos obtenidos. |
| `registration_status` | `registered` si creó una versión o `rejected` si quedó fuera por la barrera de calidad (incluye silueta no calculable en Wine). Un fallo técnico anterior puede no generar esta etiqueta. |
| `registration_reason` | Motivo del rechazo por la barrera de calidad de Iris o Wine. |

Si el programa falla antes de llegar a la evaluación, puede no existir la etiqueta quality_gate. Una barrera superada no equivale a ser el mejor candidato ni garantiza rendimiento real en producción.

MLflow también puede crear etiquetas propias para el nombre de ejecución, usuario, origen del código o información del modelo. Son metadatos de la herramienta y pueden variar según el entorno.

## 8. Archivos o artefactos

| Archivo o registro | Para qué sirve |
|---|---|
| `data/iris.csv` o `data/wine.csv` dentro del run | Copia del CSV exacto usado para entrenar. La ruta del artefacto es distinta de la carpeta de datos del proyecto. |
| `split.json` | En Iris, índices de las filas usadas en entrenamiento y evaluación; sirve para comprobar comparaciones. No se genera para Wine actualmente. |
| `registration.json` | Informe con método en Iris o cantidad de clusters en Wine, Run ID, métricas, estado y versión. Si se rechaza, contiene el motivo y `version=null`; si no se pudo calcular silueta, esa métrica es null. Un fallo técnico anterior puede impedir crearlo. |
| `schema.json` | Nombres de las entradas y clases de Iris, o nombre de la salida `cluster_id` de Wine. |
| Modelo o Logged Model | Pipeline completo con el preprocesamiento y el algoritmo ajustado. En MLflow 3 puede aparecer en una sección de modelos de la ejecución, con identificador propio. |
| Firma o signature | Esquema de nombres y tipos de entrada y salida del modelo. |
| Input example | Algunas filas de ejemplo que ilustran cómo invocar el modelo. |
| `MLmodel` y archivos de entorno | Metadatos generados por MLflow para describir el modelo y sus dependencias. |

Los dos diccionarios describen cada columna de los CSV: [Iris](../data/iris/diccionario_datos.md) y [Wine](../data/wine/diccionario_datos.md).

## 9. Versiones, alias y resultados de consola

En **Models**, cada modelo registrado tiene su propia secuencia de versiones. Iris puede contener algoritmos diferentes dentro de `iris-classifier`, porque todos reciben las mismas entradas y predicen las mismas especies. Wine se registra por separado como `wine-kmeans`.

| Campo | Qué significa |
|---|---|
| `model_name` | Nombre del modelo registrado. Se indica en entrenamiento, promoción y predicción con `--model-name`; cada nombre tiene su propio champion e historial de versiones. La API usa `MODEL_NAME`. |
| `version` | Número de una entrega registrada; una versión mayor no implica mejor calidad. |
| `run_id` | Ejecución que originó esa entrega. |
| `method` | En la salida de entrenamiento Iris, algoritmo utilizado. |
| `accuracy` / `silhouette_test` | Resultado principal mostrado al terminar el entrenamiento correspondiente. |
| `champion` | Alias asignado manualmente a la versión elegida mediante promote. Puede cambiar sin borrar versiones anteriores. |
| `prediction` | En la API Iris, especie predicha. |
| `model_version` | En la API Iris, versión que produjo la respuesta. |
| `predictions` | En el comando de predicción Iris, lista de especies predichas. |
| `cluster_ids` | En la predicción Wine, grupo asignado a cada fila del CSV, en el mismo orden. |
| `output_csv` | Ruta absoluta del archivo batch nuevo de Wine, con todas las columnas originales y cluster_id. Por defecto vive en outputs/wine y su nombre incluye fecha/hora UTC con microsegundos. No es un artefacto registrado en MLflow. |
| `rows` | Cantidad de filas procesadas y exportadas en el lote de Wine. |
| `status=ok` en `/health` | La API arrancó y cargó el modelo; no es una evaluación de su calidad predictiva. |

Ejemplo inventado: versión 1 con accuracy 0.93 y versión 2 con accuracy 0.97. Entrenar y registrar la segunda **no mueve champion automáticamente**. Primero revisas sus resultados y después eliges:

```text
pipenv run promote --model-name iris-classifier --version 2
```

Para Wine debes indicar el nombre del otro modelo:

```text
pipenv run promote --model-name wine-kmeans --version 2
```

Usa los números reales que veas en tu registro. La API Iris carga el alias al arrancar: reiníciala después de promover una versión. El comando de predicción vuelve a cargar el modelo en cada ejecución.

## 10. Dónde se guarda todo y cómo revisarlo

Con la configuración local predeterminada, `mlflow.db` guarda los registros y métricas, y `artifacts/` guarda archivos y modelos. SQLite es una base de datos contenida en un archivo: no es un CSV que debas abrir o editar a mano. Conserva ambos para mantener el historial y reutilizar modelos. Si configuras otra URI, la ubicación puede cambiar.

Los resultados batch se guardan por separado en `outputs/wine/`: no se suben a Git ni se eliminan al reiniciar el historial. Una predicción Wine exporta `cluster_id` junto con todas las columnas originales y crea un run de tiempos en wine-inference. Estos tiempos no miden por sí solos la calidad real del agrupamiento.

```text
pipenv run ui
```

Abre <http://127.0.0.1:5000>. En **Experiments** compara ejecuciones del mismo experimento; en **Models** consulta versiones y alias. La interfaz muestra lo que el código registra. La latencia de inferencia está implementada; la deriva de datos y la accuracy real en producción todavía no.

## 11. Métricas automáticas de inferencia

Son métricas del MLflow local: no requieren una suscripción. Están separadas del entrenamiento y no crean versiones de modelos ni cambian champion.

### Iris: experimento iris-inference

Cada arranque de API crea un run con model_name y model_version. Solo los POST /predict aumentan sus contadores; esto incluye el formulario HTML. Cada petición aporta un paso de la curva y el registro se realiza en segundo plano después de enviar la respuesta. Reinicia la API para cargar esta funcionalidad y actualiza la página de MLflow para ver nuevas muestras.

| Métrica | Qué significa |
|---|---|
| `requests_total` | Total de peticiones al endpoint de predicción desde el arranque. |
| `successes_total` | Peticiones con estado HTTP menor que 400. |
| `errors_total` | Peticiones con estado HTTP 400 o superior, incluidas entradas inválidas. No son errores de especie predicha. |
| `error_rate` | errors_total / requests_total; fracción entre 0 y 1. |
| `http_status` | Estado HTTP de la petición del paso actual. |
| `inferences_total` | Cantidad de ejecuciones de la función de predicción completadas. Una entrada rechazada por validación no aporta una inferencia. |
| `inference_latency_ms` | Tiempo de la función predict de Iris: construcción de tabla, pipeline y traducción a especie. No es solo el estimador final. |
| `inference_latency_avg_ms` | Promedio de esas inferencias desde el arranque del proceso. |
| `inference_latency_min_ms` / `inference_latency_max_ms` | Menor y mayor tiempo de inferencia desde el arranque. |
| `inference_latency_p95_last1000_ms` | Percentil 95 de las últimas 1000 inferencias completadas, o de todas si hay menos. |
| `api_latency_ms` | Tiempo de procesamiento de una petición dentro del servidor hasta obtener la respuesta, incluidas validación e inferencia cuando corresponden. Excluye red, navegador, frontend y escritura de métricas. |
| `api_latency_avg_ms` | Promedio de procesamiento de todas las peticiones observadas desde el arranque, incluidos errores. |
| `api_latency_min_ms` / `api_latency_max_ms` | Menor y mayor tiempo de procesamiento del servidor. |
| `api_latency_p95_last1000_ms` | Percentil 95 de las últimas 1000 peticiones, o de todas si hay menos. |

Un milisegundo es una milésima de segundo. P95 se calcula por rango más cercano: el 95 % de muestras de la ventana tarda ese tiempo o menos. No es el máximo ni una garantía para futuras peticiones. Los primeros usos pueden ser más lentos y se incluyen. Cada proceso tiene sus propios contadores; no hay agregación entre servidores.

Mientras la API está abierta, el run aparece RUNNING; al cerrar normalmente se marca FINISHED. Un cierre forzado puede dejarlo RUNNING. Si MLflow no puede iniciarse o escribir, se informa en la terminal y el servicio continúa, por lo que puede haber muestras faltantes. `MLFLOW_INFERENCE_MONITORING=false` desactiva el registro al reiniciar.

### Wine: experimento wine-inference

Cada lote completado produce un run separado, asociado al modelo y versión realmente utilizados. El CSV de salida se conserva localmente; no se carga como artefacto del monitoreo. La salida JSON contiene monitoring_run_id para localizar el run.

| Métrica | Qué significa |
|---|---|
| `rows_total` | Filas procesadas en ese lote. No es un contador acumulado entre lotes. |
| `batch_inference_ms` | Tiempo de model.predict sobre todas las filas, incluyendo el escalado del pipeline. |
| `inference_ms_per_row` | batch_inference_ms / rows_total. Es una media amortizada, no mediciones individuales de cada vino. |
| `model_load_ms` | Tiempo de resolver/cargar la versión desde MLflow. |
| `csv_export_ms` | Tiempo de preparar la tabla con cluster_id y escribir el CSV. |
| `batch_total_ms` | Tiempo desde leer/validar el archivo hasta terminar de escribir la salida. Incluye carga e inferencia, pero excluye guardar estas métricas en MLflow. |

Compara lotes de tamaños y condiciones equivalentes. Consulta batch_total_ms para el tiempo del lote: la columna Duration del run refleja el registro de métricas, que ocurre después de crear el CSV. No se calcula p95 por vino porque no se miden inferencias individuales. Un fallo anterior a completar el CSV no genera este informe de lote exitoso. Si el registro falla después, se informa en consola y monitoring_run_id puede ser null, pero el CSV ya generado permanece disponible.

[Volver a los pasos del proyecto](../README.md)
