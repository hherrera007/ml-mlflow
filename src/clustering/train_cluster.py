import argparse
import json

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import ROOT, configure
from src.data import WINE_CSV, WINE_FEATURES, dataset_hash, read_dataset

MODEL_NAME = "wine-kmeans"


def train(clusters=3, seed=42, min_silhouette=0.0, data_path=WINE_CSV):
    """Aprender grupos sin usar target y evaluarlos sobre una partición reservada."""
    configure()
    _, x = read_dataset(data_path, WINE_FEATURES)
    x_train, x_test = train_test_split(x, test_size=0.2, random_state=seed)
    if not 2 <= clusters < len(x_train):
        raise ValueError("clusters debe estar entre 2 y el número de filas de entrenamiento menos 1.")
    artifact_dir = ROOT / "artifacts" / "wine"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    if mlflow.get_experiment_by_name("wine-clustering") is None:
        mlflow.create_experiment("wine-clustering", artifact_location=artifact_dir.as_uri())
    mlflow.set_experiment("wine-clustering")
    # Escalar evita que variables como proline dominen las distancias de K-Means.
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clusterer", KMeans(n_clusters=clusters, n_init=10, random_state=seed)),
    ])
    with mlflow.start_run() as run:
        mlflow.log_params({"clusters": clusters, "seed": seed, "test_size": 0.2,
                           "min_silhouette": min_silhouette})
        mlflow.set_tags({"dataset": "wine.csv", "task": "clustering",
                         "dataset_sha256": dataset_hash(data_path)})
        mlflow.log_artifact(str(data_path), "data")
        pipeline.fit(x_train)
        labels = pipeline.predict(x_test)
        # Silhouette requiere al menos dos grupos y menos grupos que muestras.
        if not 2 <= len(set(labels)) < len(x_test):
            mlflow.set_tag("quality_gate", "failed")
            raise ValueError("No se puede evaluar silhouette con los grupos obtenidos.")
        score = float(silhouette_score(pipeline["scaler"].transform(x_test), labels))
        mlflow.log_metrics({"silhouette_test": score,
                            "inertia_train": float(pipeline["clusterer"].inertia_)})
        mlflow.log_dict({"features": WINE_FEATURES, "output": "cluster_id"}, "schema.json")
        info = mlflow.sklearn.log_model(
            sk_model=pipeline, name="model", input_example=x_train.head(3),
            signature=infer_signature(x_train, pipeline.predict(x_train)),
        )
        if score < min_silhouette:
            mlflow.set_tag("quality_gate", "failed")
            raise ValueError("Silhouette inferior al mínimo; modelo no registrado.")
        mlflow.set_tag("quality_gate", "passed")
        version = mlflow.register_model(info.model_uri, MODEL_NAME)
        result = {"run_id": run.info.run_id, "model_name": MODEL_NAME,
                  "version": version.version, "silhouette_test": score}
        print(json.dumps(result, indent=2))
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrenar K-Means desde wine.csv.")
    parser.add_argument("--clusters", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-silhouette", type=float, default=0.0)
    parser.add_argument("--data", default=str(WINE_CSV))
    args = parser.parse_args()
    train(args.clusters, args.seed, args.min_silhouette, args.data)
