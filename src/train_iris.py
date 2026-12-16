"""Pipeline MLOps de clasificación: aprender, evaluar, guardar y versionar Iris.

Una ejecución (run) conserva los resultados de un intento de entrenamiento.
Una versión es una entrega del modelo que aprobó el mínimo de calidad.
Este módulo crea candidatos; seleccionar champion se hace con promote.
"""

import argparse
import json

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import CLASSES, FEATURES, MODEL_NAME, ROOT, configure
from src.data import IRIS_CSV, dataset_hash, read_dataset

# Nombres que acepta --method. Todos predicen las mismas tres especies de Iris.
METHODS = ("logistic-regression", "decision-tree", "random-forest", "knn", "svm")
# Serializar significa guardar un objeto entrenado para reconstruirlo después.
# skops es el formato usado por la versión instalada de MLflow para estos modelos.
# Revisa los tipos guardados y pide declarar algunos como confiables para cargarlos.
# Aquí autorizamos solo los componentes internos que esperamos de nuestros propios
# estimadores. Esto no convierte cualquier archivo externo en seguro.
#
# Tree almacena la estructura aprendida de los árboles (nodos, reglas y hojas).
# Random Forest contiene varios árboles, por eso necesita el mismo tipo Tree.
# KNN utiliza KDTree para buscar vecinos y EuclideanDistance64 para sus distancias.
# Las cadenas son nombres completos: módulo de Python + nombre de la clase.
# No agregamos automáticamente los tipos encontrados en un archivo desconocido.
SKOPS_TYPES = {
    "decision-tree": ["sklearn.tree._tree.Tree"],
    "random-forest": ["sklearn.tree._tree.Tree"],
    "knn": ["sklearn.metrics._dist_metrics.EuclideanDistance64", "sklearn.neighbors._kd_tree.KDTree"],
}


def build_pipeline(method, c=1.0, seed=42):
    """Construir el objeto que luego aprenderá con fit y predecirá con predict.

    method elige el algoritmo. c regula logística y SVM: menor C implica mayor
    regularización. seed controla el azar de los algoritmos que lo utilizan.
    Esta función construye el pipeline; todavía no lo entrena.
    """
    # Logística: aprende una regla de clasificación mediante puntuaciones.
    # Árbol: aprende preguntas sucesivas sobre las medidas de las flores.
    # Random Forest: combina 100 árboles para decidir la especie.
    # KNN: consulta las especies de las cinco flores conocidas más cercanas.
    # SVM con kernel RBF: permite fronteras no lineales entre las especies.
    classifiers = {
        "logistic-regression": LogisticRegression(C=c, max_iter=300, random_state=seed),
        "decision-tree": DecisionTreeClassifier(random_state=seed),
        "random-forest": RandomForestClassifier(n_estimators=100, random_state=seed),
        "knn": KNeighborsClassifier(n_neighbors=5),
        "svm": SVC(C=c, kernel="rbf", random_state=seed),
    }
    if method not in classifiers:
        raise ValueError(f"Método desconocido: {method}. Opciones: {', '.join(METHODS)}")
    # StandardScaler aprende media y desviación de cada variable en entrenamiento
    # y usa esos valores para centrar y escalar las nuevas entradas.
    # Los árboles no necesitan escalado: passthrough deja pasar las entradas intactas.
    scaler = "passthrough" if method in ("decision-tree", "random-forest") else StandardScaler()
    return Pipeline([("scaler", scaler), ("classifier", classifiers[method])])


def train(c=1.0, seed=42, min_accuracy=0.9, data_path=IRIS_CSV, method="logistic-regression"):
    """Ejecutar el ciclo desde el CSV hasta una versión candidata registrada.

    min_accuracy es el mínimo aceptado, no una puntuación prometida. Si no se
    alcanza, se conserva la ejecución para inspección, pero no se registra una
    nueva versión. Devuelve los identificadores y la accuracy del candidato.
    """
    pipeline = build_pipeline(method, c, seed)
    configure()
    artifact_dir = ROOT / "artifacts"
    artifact_dir.mkdir(exist_ok=True)
    # Un experimento agrupa los runs de una misma tarea. Los archivos del modelo
    # van a artifacts; los metadatos se guardan en el backend configurado (SQLite).
    experiment = mlflow.get_experiment_by_name("iris-training")
    if experiment is None:
        mlflow.create_experiment("iris-training", artifact_location=artifact_dir.as_uri())
    mlflow.set_experiment("iris-training")
    data, x = read_dataset(data_path, FEATURES, require_target=True)
    # X contiene las cuatro medidas; y (target) contiene la especie conocida.
    # test_size=0.2 reserva el 20 % para el examen y deja el 80 % para aprender.
    # stratify conserva aproximadamente las proporciones de las tres especies.
    # Misma seed y mismo CSV permiten comparar métodos con las mismas filas.
    x_train, x_test, y_train, y_test = train_test_split(
        x, data["target"], test_size=0.2, random_state=seed, stratify=data["target"]
    )
    # El contexto abre una ejecución y registra su cierre o fallo al salir.
    with mlflow.start_run(run_name=method) as run:
        # Registrar parámetros reales del clasificador evita atribuir C a un árbol.
        mlflow.log_params(pipeline["classifier"].get_params())
        mlflow.log_params({"method": method, "seed": seed, "test_size": 0.2, "min_accuracy": min_accuracy})
        # Con el mismo CSV y seed todos los métodos reciben exactamente estas filas.
        mlflow.log_dict({"train_rows": x_train.index.tolist(), "test_rows": x_test.index.tolist()}, "split.json")
        # Los tags son anotaciones descriptivas, no métricas. La huella SHA-256
        # identifica los bytes del CSV completo y se calcula aquí automáticamente.
        mlflow.set_tags({"dataset": "iris.csv", "purpose": "educational",
                         "dataset_sha256": dataset_hash(data_path)})
        # Guardamos el CSV exacto utilizado junto con las métricas del experimento.
        mlflow.log_artifact(str(data_path), "data")
        # fit aprende el escalado (si existe) y el clasificador solo con train.
        # Ajustar el escalador con t-odo el dataset filtraría información del examen.
        pipeline.fit(x_train, y_train)
        # predict aplica la transformación ya aprendida; no recalcula el escalado.
        predictions = pipeline.predict(x_test)
        # Accuracy = aciertos / muestras evaluadas. F1 macro promedia el F1 de
        # cada especie con igual peso; ambas métricas van de 0 a 1 (mayor es mejor).
        accuracy = accuracy_score(y_test, predictions)
        mlflow.log_metrics({"accuracy": accuracy, "f1_macro": f1_score(y_test, predictions, average="macro")})
        mlflow.log_dict({"features": FEATURES, "classes": CLASSES}, "schema.json")
        # Guardamos el pipeline completo para que inferencia use el mismo escalado.
        # La firma describe nombres/tipos esperados; el ejemplo ilustra la entrada.
        # get(method) devuelve la lista de tipos internos de skops o None si no
        # necesitamos declarar tipos adicionales para ese clasificador.
        info = mlflow.sklearn.log_model(
            sk_model=pipeline, name="model", input_example=x_train.head(3),
            signature=infer_signature(x_train, pipeline.predict(x_train)),
            skops_trusted_types=SKOPS_TYPES.get(method),
        )
        # Quality gate = barrera de calidad. Se rechaza solo si accuracy < mínimo:
        # igualar el mínimo también aprueba. No se compara contra champion aquí.
        # El artefacto queda para auditoría aunque la barrera impida registrarlo.
        if accuracy < min_accuracy:
            mlflow.set_tag("quality_gate", "failed")
            raise ValueError(f"Accuracy {accuracy:.3f} inferior al mínimo {min_accuracy:.3f}; modelo no registrado.")
        mlflow.set_tag("quality_gate", "passed")
        # Cada candidato aprobado obtiene una versión dentro de iris-classifier.
        # Un número mayor indica una entrega posterior, no necesariamente mejor.
        version = mlflow.register_model(info.model_uri, MODEL_NAME)
        result = {"run_id": run.info.run_id, "model_name": MODEL_NAME,
                  "method": method, "version": version.version, "accuracy": accuracy}
        print(json.dumps(result, indent=2))
        return result


if __name__ == "__main__":
    # argparse convierte opciones de terminal en argumentos de train.
    # Este bloque se ejecuta con python -m src.train_iris, no al importar el módulo.
    parser = argparse.ArgumentParser(description="Entrenar, evaluar y registrar una versión candidata.")
    parser.add_argument("--method", choices=METHODS, default="logistic-regression", help="Clasificador que se entrenará.")
    parser.add_argument("--c", type=float, default=1.0, help="Regularización para logistic-regression y svm; no se utiliza en los demás.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-accuracy", type=float, default=0.9)
    parser.add_argument("--data", default=str(IRIS_CSV), help="Ruta al CSV de Iris.")
    args = parser.parse_args()
    train(args.c, args.seed, args.min_accuracy, args.data, args.method)
