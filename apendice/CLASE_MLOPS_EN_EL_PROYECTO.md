# Clase práctica: cómo se conecta MLOps con este proyecto

**Nivel:** introductorio. **Duración sugerida:** 75–90 minutos, según el tiempo de ejecución y discusión. La instalación de dependencias se realiza antes de la sesión.

Esta clase aplica los objetivos del curso:

> **2. Comprensión del ciclo de vida de un modelo en producción.**
>
> **3. Implementación de un pipeline MLOps que permita entrenar, registrar, versionar y reutilizar un modelo.**


## 1. Qué vamos a demostrar

Tenemos dos tareas independientes:

| Ejemplo | Pregunta | Datos | Métodos | Evaluación |
|---|---|---|---|---|
| Iris | ¿Qué especie de flor es? | Cuatro medidas y una etiqueta de especie | Regresión logística, árbol, Random Forest, KNN y SVM | Accuracy y F1 macro |
| Wine | ¿Qué vinos tienen características parecidas? | Trece medidas químicas; se excluyen las etiquetas | K-Means con distintas cantidades de grupos | Silueta en evaluación e inercia en entrenamiento |

La API atiende Iris. Wine se reutiliza por un comando que procesa CSV. Ambos se entrenan y registran en MLflow.

## 2. Del ciclo de vida al código

| Etapa teórica | Dónde está en el proyecto | Evidencia que puede mostrar el estudiante |
|---|---|---|
| Entender el problema | Los dos ejemplos y sus diccionarios | Diferencia entre clasificar flores y agrupar vinos. |
| Preparar datos | `prepare_data.py` y carpeta `data/` | CSV de cada tarea en una carpeta distinta. |
| Validar datos | `data.py`: `read_dataset` | Rechazo de columnas ausentes o valores no finitos. |
| Identificar datos | `dataset_hash` y registro de artefactos | SHA-256 y copia del CSV en cada run. |
| Dividir datos | `train_test_split` en ambos entrenamientos | 80 % para entrenamiento y 20 % para evaluación. |
| Construir y entrenar | `train_iris.py` y `train_cluster.py` | Pipeline y llamada a `fit`. |
| Evaluar | Cálculo de métricas en ambos módulos | Accuracy/F1 o silueta/inercia en MLflow. |
| Registrar experimentos | `start_run`, `log_params`, `log_metrics`, `log_artifact` | Ejecución con configuración, resultados y archivos. |
| Guardar el modelo | `mlflow.sklearn.log_model` | Pipeline completo, firma y ejemplo de entrada. |
| Aplicar barrera | Etiqueta `quality_gate` | Aprobación o rechazo según el mínimo. |
| Crear una versión | `mlflow.register_model` | Versión en `iris-classifier` o `wine-kmeans`. |
| Seleccionar o volver atrás | `promote.py` | Alias `champion` apuntando a la versión elegida. |
| Reutilizar | `supervised/predict.py` y `clustering/predict.py`, con carga común en `registry.py` | Predicción cargando una versión registrada. |
| Servir Iris | `api.py` | `/predict` devuelve especie y versión. |
| Verificar el flujo | `test_pipeline.py` | Pruebas de registro, carga, API y barreras de calidad. |

La configuración de conexión está en `config.py`. Las dependencias y atajos están en `Pipfile`; sus versiones exactas se fijan en `Pipfile.lock`.

## 3. Guion de clase paso a paso

### Paso 0. Preparar las terminales

Entra a la carpeta del proyecto. En Windows es `D:\pacd\mlflow`; en Linux y macOS usa su ruta correspondiente.

Si quieres activar el entorno:

```text
pipenv shell
```

Los comandos de esta clase usan `pipenv run`, que también funciona sin activar el entorno manualmente. No necesitas reinstalar dependencias en cada sesión.

### Paso 1. Cargar y entender los datos

Abre `data/iris/iris.csv` para identificar sus columnas. Si faltan los CSV:

```text
pipenv run prepare-data
```

**Explicación para decir en clase:** “Cada fila representa una flor. Las cuatro medidas son las pistas; target es la especie que conocemos durante el entrenamiento”.

**Actividad:** pide a los estudiantes que identifiquen las entradas y las columnas que deben quedar excluidas de X. Respuesta: `target` y `target_name` no son características de entrada.

El cargador de entrenamiento lee el CSV local. Las funciones integradas de scikit-learn solo se usan en la exportación explícita del paso prepare-data.

### Paso 2. Separar estudio y examen

Abre `src/supervised/train_iris.py` y busca `train_test_split`. Muestra `test_size=0.2`, `random_state=seed` y `stratify=data["target"]`.

**Explicación:** “El 80 % sirve para aprender y el 20 % queda reservado para examinar. La estratificación conserva aproximadamente la proporción de especies”.

El `fit` recibe solo `x_train` e `y_train`. El escalador también se aprende dentro del pipeline con esas filas. Mantener el mismo CSV y seed permite comparar métodos con la misma partición. Los índices se guardan en `split.json`.

### Paso 3. Entrenar el primer clasificador

```text
pipenv run train-iris --model-name iris-classifier --method logistic-regression
```

**Explicación:** “Elegimos el método y dejamos que aprenda. Entrenar no es adivinar una flor nueva: es construir lo que después usaremos para predecir”.

Abre `build_pipeline` y muestra cómo se unen StandardScaler y el clasificador. Los árboles usan paso de escalado `passthrough`, porque no lo necesitan.

El comando realiza varias etapas juntas: divide, entrena, evalúa, guarda resultados y registra una versión si la evaluación pasa. En clase las explicamos por separado aunque se ejecuten con un solo comando.

### Paso 4. Evaluar y registrar

En otra terminal, desde la misma carpeta:

```text
pipenv run ui
```

Abre <http://127.0.0.1:5000> y entra a **Experiments → iris-training**.

**Explicación:** “La accuracy indica qué proporción del examen acertó. F1 macro da el mismo peso a cada especie. MLflow guarda tanto las instrucciones como los resultados”.

Pide localizar `method`, `seed`, `min_accuracy`, `accuracy`, `f1_macro`, `dataset_sha256`, `quality_gate`, el CSV y `split.json`. El mínimo predeterminado actual es 0.91.

**Pregunta:** ¿min_accuracy es el resultado obtenido? **Respuesta:** no; es el mínimo configurado. El resultado está en accuracy.

El código guarda el artefacto del modelo antes de comprobar el mínimo. Si no pasa, quedan resultados para revisar, pero no se crea la versión en el registro de modelos.

### Paso 5. Comparar métodos con condiciones equivalentes

```text
pipenv run train-iris --model-name iris-classifier --method decision-tree
pipenv run train-iris --model-name iris-classifier --method random-forest
pipenv run train-iris --model-name iris-classifier --method knn
pipenv run train-iris --model-name iris-classifier --method svm
```

Selecciona las ejecuciones en MLflow y compara sus resultados. No cambies la semilla ni el CSV durante esta actividad.

Completa una tabla con los **resultados reales** de tu ejecución; no presupongas un ganador:

| Método | Accuracy | F1 macro | ¿Pasó la barrera? | Versión, si se registró |
|---|---|---|---|---|
| Regresión logística | Por completar | Por completar | Por completar | Por completar |
| Árbol de decisión | Por completar | Por completar | Por completar | Por completar |
| Random Forest | Por completar | Por completar | Por completar | Por completar |
| KNN | Por completar | Por completar | Por completar | Por completar |
| SVM | Por completar | Por completar | Por completar | Por completar |

**Discusión:** puede haber empates. Una versión posterior no es automáticamente mejor. Esta comparación sobre un dataset pequeño es didáctica; no demuestra rendimiento final para un negocio real.

### Paso 6. Versionar y seleccionar

En **Models → iris-classifier** relaciona una versión con su run. El número de versión y el Run ID son identificadores diferentes.

Este ejemplo selecciona la versión 1; sustituye el número por el de tu candidato aprobado:

```text
pipenv run promote --model-name iris-classifier --version 1
```

**Explicación:** “Champion es una etiqueta que señala la entrega elegida. No borra las versiones anteriores y no se mueve por el simple hecho de entrenar otro modelo”.

`promote` comprueba `quality_gate=passed`, pero no compara automáticamente sus métricas con las del champion anterior. La decisión de selección la toma la persona que realiza la práctica.

### Paso 7. Reutilizar sin reentrenar

```text
pipenv run predict --model-name iris-classifier
pipenv run predict --model-name iris-classifier --version 1
```

El primer comando resuelve el alias; el segundo usa una versión concreta. Sustituye 1 por una versión existente si es necesario.

**Explicación:** “Ahora cargamos lo que ya aprendió el modelo. No volvemos a llamar a fit; le mostramos una flor de ejemplo para obtener su especie”.

Busca `load_registered_model` y `model.predict` en el código. El pipeline cargado aplica también el preprocesamiento con los valores aprendidos durante el entrenamiento.

### Paso 8. Ofrecer predicciones por API

En otra terminal:

```text
pipenv run api
```

Abre <http://127.0.0.1:8000/docs> y prueba `POST /predict` con estas medidas en centímetros:

```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

Identifica `prediction` y `model_version` en la respuesta. La API valida que las medidas sean finitas y mayores que cero.

**Explicación:** “Otra aplicación ya puede usar el modelo sin conocer cómo se entrenó. La versión de la respuesta nos permite saber quién hizo la predicción”.

La API carga el modelo una sola vez al arrancar. Cambiar champion requiere reiniciarla para aplicar la selección. `/health` muestra disponibilidad y versión cargada; no calcula accuracy de producción.

### Paso 9. Simular una vuelta a una versión anterior

Si tienes al menos dos versiones aprobadas, selecciona una y luego vuelve a otra. Por ejemplo, si existen 1 y 2:

```text
pipenv run promote --model-name iris-classifier --version 2
pipenv run predict --model-name iris-classifier
pipenv run promote --model-name iris-classifier --version 1
pipenv run predict --model-name iris-classifier
```

**Explicación:** “Podemos cambiar de entrega y volver a la anterior sin volver a entrenar”.

Si usas la API para comprobarlo, reiníciala después de cada cambio. El rollback del modelo no corrige por sí solo un cambio de esquema, un error en la aplicación o un problema en los datos.

### Paso 10. Repetir el ciclo con clustering y otro dataset

Abre `data/wine/wine.csv` para identificar sus columnas. Muestra que `WINE_FEATURES` contiene solo las trece características, sin target ni target_name.

```text
pipenv run train-cluster --model-name wine-kmeans --clusters 2
pipenv run train-cluster --model-name wine-kmeans --clusters 3
pipenv run train-cluster --model-name wine-kmeans --clusters 4
```

En **wine-clustering**, compara `silhouette_test` e `inertia_train`. El escalador y K-Means se ajustan solo con entrenamiento. La silueta se calcula con los grupos predichos sobre las filas reservadas y escaladas; no consulta las clases originales.

Completa otra tabla con tus resultados:

| Clusters solicitados | Silueta de evaluación | Inercia de entrenamiento | Versión, si pasó |
|---|---|---|---|
| 2 | Por completar | Por completar | Por completar |
| 3 | Por completar | Por completar | Por completar |
| 4 | Por completar | Por completar | Por completar |

Elige una versión aceptada. Este ejemplo utiliza 1:

```text
pipenv run promote --model-name wine-kmeans --version 1
pipenv run predict-clusters --model-name wine-kmeans
```

**Explicación:** “Cada número de salida identifica un grupo. Cluster 0 no equivale a clase original 0. El significado de los números puede cambiar entre entrenamientos”.

El comando predice todas las filas del CSV indicado, incluyendo por defecto el archivo Wine completo, y exporta un archivo nuevo en outputs/wine con fecha/hora UTC. Conserva las columnas originales y añade cluster_id. Esa salida ilustra reutilización; no sustituye la evaluación reservada que se registró al entrenar. También admite un CSV nuevo con las mismas entradas mediante `--data`.

## 4. Qué partes del ciclo de producción demuestra el proyecto

| Capacidad | Situación actual |
|---|---|
| Preparación y validación de datos | Implementada para los esquemas locales. |
| Entrenamiento y comparación | Implementados para Iris y Wine. |
| Registro de métricas y artefactos | Implementado con MLflow. |
| Versionado y reutilización | Implementados mediante el registro de modelos. |
| Selección y rollback | Manuales, mediante champion. |
| Servicio de predicciones | API local de Iris; comando por CSV de Wine. |
| Reproducibilidad del entorno | Lock de Pipenv, semillas y copia/hash del CSV; no garantiza identidad entre todo hardware y entorno. |
| Pruebas del flujo | Implementadas con pytest y registros temporales. |
| Disponibilidad y tiempos | `/health` informa estado; iris-inference registra latencias y contadores de POST /predict; wine-inference registra tiempos y filas por lote completado. |
| Calidad predictiva en producción | No implementada: falta recolectar etiquetas reales y evaluar resultados reales. |
| Deriva y alertas | No implementadas. |
| Promoción y reentrenamiento automáticos | No implementados. |
| CI/CD, autenticación y despliegue remoto | Mejoras posteriores. |

La práctica permite comprender el ciclo completo y ejecutar sus operaciones centrales localmente. No debemos presentar las métricas del entrenamiento en MLflow como si fueran un monitoreo de predicciones reales en producción.

## 5. Actividad de evaluación del curso

### Evidencias para el punto 2: comprender el ciclo de vida

El estudiante entrega una explicación breve del recorrido datos → entrenamiento → evaluación → registro → selección → predicción → monitoreo y mantenimiento. Debe distinguir qué implementa el proyecto y qué falta para operación real.

Preguntas sugeridas: ¿por qué no evaluamos con las mismas filas de entrenamiento?, ¿por qué champion no cambia solo?, ¿qué indica y qué no indica health?, ¿qué haríamos si cambia la distribución de entradas?

### Evidencias para el punto 3: implementar el pipeline

| Evidencia | Qué debe mostrar |
|---|---|
| Datos documentados | Identificación de entradas y etiquetas en ambos CSV. |
| Entrenamiento | Ejecuciones de al menos dos clasificadores y dos cantidades de clusters. |
| Registro | Parámetros, métricas, hash del dataset y archivos en MLflow. |
| Versionado | Versiones asociadas a sus ejecuciones de origen. |
| Selección | Alias champion apuntando a una versión justificada. |
| Reutilización | Predicción sin ejecutar entrenamiento nuevamente. |
| Servicio y trazabilidad | Respuesta de API Iris con la versión utilizada. |
| Recuperación | Cambio a otra versión y retorno a la anterior, sin borrarlas. |

No se exige que un algoritmo gane ni que los resultados tengan cifras prefijadas. Se evalúa que la comparación sea coherente, que el flujo funcione y que la decisión se explique con evidencia.

Esta clase no elimina modelos al ejecutarse. Las versiones anteriores permanecen disponibles para comparar y practicar la recuperación.
