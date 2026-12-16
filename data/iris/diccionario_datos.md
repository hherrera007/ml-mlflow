# Diccionario de datos: Iris

El entrenamiento y la predicción supervisados se organizan en `src/supervised/`. Se ejecutan con los mismos atajos `pipenv run train-iris` y `pipenv run predict`; `--model-name` identifica el registro elegido. La API de Iris sigue disponible mediante `pipenv run api` y la interfaz HTML funciona en un proceso separado.

Archivo: `iris.csv`. Una fila representa una flor. Contiene 150 filas, cuatro variables de entrada y dos columnas de etiqueta. CSV UTF-8, separador coma y punto decimal; sin índice exportado ni valores nulos en la copia original.

| Columna | Tipo en CSV | Descripción / unidad | Uso |
|---|---|---|---|
| sepal_length | Decimal | Longitud del sépalo en cm | Entrada |
| sepal_width | Decimal | Anchura del sépalo en cm | Entrada |
| petal_length | Decimal | Longitud del pétalo en cm | Entrada |
| petal_width | Decimal | Anchura del pétalo en cm | Entrada |
| target | Entero | 0 = setosa, 1 = versicolor, 2 = virginica | Etiqueta supervisada |
| target_name | Texto | Nombre de la especie asociado a target | Referencia; excluida del entrenamiento |

Las entradas deben ser numéricas, finitas y sin nulos. En la API se exige además que sean mayores que cero. El lector valida que target pertenezca a {0, 1, 2}. `target_name` no se usa para predecir y no es necesaria en un CSV personalizado de entrenamiento.

El modelo predice la especie, no una cantidad continua. `train-iris --method` permite elegir regresión logística, árbol de decisión, Random Forest, KNN o SVM; todos usan las mismas cuatro entradas y la etiqueta target. La regresión logística es un algoritmo de **clasificación**, aunque su nombre contenga la palabra regresión.

Procedencia: copia distribuida con scikit-learn, exportada por `python -m src.prepare_data`. [Descripción y fuente de Iris](https://scikit-learn.org/stable/datasets/toy_dataset.html#iris-plants-dataset). El entrenamiento lee únicamente el archivo local; su SHA-256 y una copia completa se guardan en cada ejecución de MLflow.
