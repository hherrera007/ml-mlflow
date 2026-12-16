# Diccionario de datos: Wine

`nuevos_vinos.csv` es un archivo de demostración para inferencia batch: contiene cinco muestras tomadas de `wine.csv` y solo las 13 columnas de entrada descritas abajo. No incluye `target` ni `target_name`. Sirve para probar el comando con otro archivo; no representa una evaluación independiente con datos nuevos.

Archivo: `wine.csv`. Una fila representa una muestra de vino. Contiene 178 filas, 13 variables químicas y dos columnas de etiqueta original. CSV UTF-8, separador coma y punto decimal; sin índice exportado ni nulos en la copia original.

| Columna | Tipo en CSV | Descripción | Uso |
|---|---|---|---|
| alcohol | Decimal | Medida de alcohol | Entrada |
| malic_acid | Decimal | Medida de ácido málico | Entrada |
| ash | Decimal | Medida de cenizas | Entrada |
| alcalinity_of_ash | Decimal | Alcalinidad de las cenizas; se conserva la grafía de la fuente | Entrada |
| magnesium | Decimal | Medida de magnesio | Entrada |
| total_phenols | Decimal | Fenoles totales | Entrada |
| flavanoids | Decimal | Flavonoides; se conserva la grafía de la fuente | Entrada |
| nonflavanoid_phenols | Decimal | Fenoles no flavonoides | Entrada |
| proanthocyanins | Decimal | Proantocianinas | Entrada |
| color_intensity | Decimal | Intensidad del color | Entrada |
| hue | Decimal | Tonalidad | Entrada |
| od280_od315 | Decimal | Relación de absorbancias OD280/OD315 en vinos diluidos | Entrada |
| proline | Decimal | Medida de prolina | Entrada |
| target | Entero | Clase original: 0, 1 o 2; identifica uno de tres cultivares | Solo referencia; excluida de K-Means |
| target_name | Texto | class_0, class_1 o class_2 | Solo referencia; excluida de K-Means |

La descripción de scikit-learn enumera estas características sin especificar todas sus unidades de medida. Aquí se mantienen sus escalas originales sin asignar unidades no documentadas. El escalado StandardScaler se aprende solo con las filas de entrenamiento. Las 13 entradas deben ser numéricas, finitas y sin nulos; las etiquetas son opcionales para clustering.

La columna original `od280/od315_of_diluted_wines` se renombra a `od280_od315` al exportar, para facilitar su uso en código.

## Salida del modelo

`cluster_id` es un entero entre 0 y `clusters - 1` que identifica el grupo asignado por K-Means. No es una columna de entrada del CSV. Sus números son arbitrarios y pueden cambiar entre entrenamientos: **cluster 0 no equivale a target 0**, ni representa una puntuación de calidad.

El comando batch conserva todas las columnas originales y añade `cluster_id` a un CSV nuevo en `outputs/wine/`. Su nombre incorpora fecha y hora UTC con microsegundos, por lo que se distingue de los resultados anteriores. Las etiquetas target y target_name, si existen en la entrada, se copian a la salida solo como referencia; no se utilizan para agrupar. El orden y la cantidad de filas se conservan. Los tipos se interpretan al leer y se vuelven a escribir como CSV: no se promete conservar el formato textual de cada número byte a byte.

Se registra `silhouette_test` sobre la partición reservada y escalada (entre -1 y 1; valores mayores indican grupos más separados) y `inertia_train` (suma de distancias cuadradas a centroides en entrenamiento). Estas métricas no son accuracy y no deben compararse con las del clasificador Iris. El mínimo de silhouette de 0 es una barrera didáctica, no un criterio suficiente de despliegue real.

Procedencia: dataset Wine Recognition de UCI, distribuido con scikit-learn y exportado por `python -m src.prepare_data`. [Descripción oficial](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html), [atributos y procedencia](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/descr/wine_data.rst). El entrenamiento guarda el CSV y su SHA-256 en MLflow.
