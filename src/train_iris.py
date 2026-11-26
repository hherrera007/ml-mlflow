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

METHODS = ("logistic-regression", "decision-tree", "random-forest", "knn", "svm")
# Tipos internos de los estimadores creados aquí, necesarios para guardarlos con
# skops en MLflow. Lista explícita; no se aceptan tipos descubiertos en archivos externos.
SKOPS_TYPES = {
    "decision-tree": ["sklearn.tree._tree.Tree"],
    "random-forest": ["sklearn.tree._tree.Tree"],
    "knn": ["sklearn.metrics._dist_metrics.EuclideanDistance64", "sklearn.neighbors._kd_tree.KDTree"],
}


def build_pipeline(method, c=1.0, seed=42):
    """Elegir el clasificador conservando el preprocesamiento dentro del modelo."""
    classifiers = {
        "logistic-regression": LogisticRegression(C=c, max_iter=300, random_state=seed),
        "decision-tree": DecisionTreeClassifier(random_state=seed),
        "random-forest": RandomForestClassifier(n_estimators=100, random_state=seed),
        "knn": KNeighborsClassifier(n_neighbors=5),
        "svm": SVC(C=c, kernel="rbf", random_state=seed),
    }
    if method not in classifiers:
        raise ValueError(f"Método desconocido: {method}. Opciones: {', '.join(METHODS)}")
    # Los árboles no necesitan escalado. KNN, SVM y regresión logística sí.
    scaler = "passthrough" if method in ("decision-tree", "random-forest") else StandardScaler()
    return Pipeline([("scaler", scaler), ("classifier", classifiers[method])])


def train(c=1.0, seed=42, min_accuracy=0.9, data_path=IRIS_CSV, method="logistic-regression"):
    """Entrenar desde CSV y registrar solo las versiones que pasan la evaluación."""
    pipeline = build_pipeline(method, c, seed)
    configure()
    artifact_dir = ROOT / "artifacts"
    artifact_dir.mkdir(exist_ok=True)
    experiment = mlflow.get_experiment_by_name("iris-training")
    if experiment is None:
        mlflow.create_experiment("iris-training", artifact_location=artifact_dir.as_uri())
    mlflow.set_experiment("iris-training")
    data, x = read_dataset(data_path, FEATURES, require_target=True)
    # Reservamos datos para evaluar; el escalador se ajusta solo con entrenamiento.
    x_train, x_test, y_train, y_test = train_test_split(
        x, data["target"], test_size=0.2, random_state=seed, stratify=data["target"]
    )
    with mlflow.start_run(run_name=method) as run:
        # Registrar parámetros reales del clasificador evita atribuir C a un árbol.
        mlflow.log_params(pipeline["classifier"].get_params())
        mlflow.log_params({"method": method, "seed": seed, "test_size": 0.2, "min_accuracy": min_accuracy})
        # Con el mismo CSV y seed todos los métodos reciben exactamente estas filas.
        mlflow.log_dict({"train_rows": x_train.index.tolist(), "test_rows": x_test.index.tolist()}, "split.json")
        mlflow.set_tags({"dataset": "iris.csv", "purpose": "educational",
                         "dataset_sha256": dataset_hash(data_path)})
        # Guardamos el CSV exacto utilizado junto con las métricas del experimento.
        mlflow.log_artifact(str(data_path), "data")
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        accuracy = accuracy_score(y_test, predictions)
        mlflow.log_metrics({"accuracy": accuracy, "f1_macro": f1_score(y_test, predictions, average="macro")})
        mlflow.log_dict({"features": FEATURES, "classes": CLASSES}, "schema.json")
        info = mlflow.sklearn.log_model(
            sk_model=pipeline, name="model", input_example=x_train.head(3),
            signature=infer_signature(x_train, pipeline.predict(x_train)),
            skops_trusted_types=SKOPS_TYPES.get(method),
        )
        # El artefacto queda para auditoría aunque la barrera impida registrarlo.
        if accuracy < min_accuracy:
            mlflow.set_tag("quality_gate", "failed")
            raise ValueError(f"Accuracy {accuracy:.3f} inferior al mínimo {min_accuracy:.3f}; modelo no registrado.")
        mlflow.set_tag("quality_gate", "passed")
        version = mlflow.register_model(info.model_uri, MODEL_NAME)
        result = {"run_id": run.info.run_id, "model_name": MODEL_NAME,
                  "method": method, "version": version.version, "accuracy": accuracy}
        print(json.dumps(result, indent=2))
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrenar, evaluar y registrar una versión candidata.")
    parser.add_argument("--method", choices=METHODS, default="logistic-regression", help="Clasificador que se entrenará.")
    parser.add_argument("--c", type=float, default=1.0, help="Regularización para logistic-regression y svm; no se utiliza en los demás.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-accuracy", type=float, default=0.9)
    parser.add_argument("--data", default=str(IRIS_CSV), help="Ruta al CSV de Iris.")
    args = parser.parse_args()
    train(args.c, args.seed, args.min_accuracy, args.data, args.method)
