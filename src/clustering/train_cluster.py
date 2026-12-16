"""Entrenar y versionar K-Means sobre las características químicas de Wine.

Clustering es aprendizaje no supervisado: busca grupos por similitud sin usar
target. No predice la clase original ni una puntuación de calidad del vino.
"""

import argparse
import json
import logging

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import ROOT, WINE_MODEL_NAME, configure
from src.data import WINE_CSV, WINE_FEATURES, dataset_hash, read_dataset

MODEL_NAME = WINE_MODEL_NAME
# "Todos" en esta comparación significa esta lista finita, no todos los k posibles.
CLUSTER_COUNTS = (2, 3, 4, 5)
LOGGER = logging.getLogger(__name__)


class ClusteringRejected(ValueError):
    """Candidato evaluado y rechazado; su resultado se conserva en el resumen."""

    def __init__(self, result):
        self.result = result
        super().__init__(result["reason"])


def reject(result, reason):
    """Explicar el rechazo en consola, etiquetas e informe del run activo."""
    result.update(registration_status="rejected", reason=reason)
    mlflow.set_tags({"quality_gate": "failed", "registration_status": "rejected",
                     "registration_reason": reason})
    mlflow.log_dict(result, "registration.json")
    LOGGER.warning("NO REGISTRADO | modelo=%s | clusters=%s | run_id=%s | %s",
                   result["model_name"], result["clusters"], result["run_id"], reason)
    raise ClusteringRejected(result)


def train(clusters=3, seed=42, min_silhouette=0.25, data_path=WINE_CSV, model_name=MODEL_NAME):
    """Crear un candidato con clusters grupos y exigir una silueta mínima.

    seed controla la división y la inicialización. min_silhouette es la barrera
    de registro, no una comparación automática con la versión champion.
    Devuelve identificadores del run/modelo/versión y la silueta de evaluación.
    """
    configure()
    LOGGER.info("INICIO | modelo=%s | clusters=%s | silueta mínima=%.4f", model_name, clusters, min_silhouette)
    # Ignoramos la tabla completa y usamos solo las 13 características de X.
    # Ni target ni target_name pertenecen a WINE_FEATURES.
    _, x = read_dataset(data_path, WINE_FEATURES)
    # El 20 % queda reservado; no se estratifica por clases porque no las usamos.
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
        # n_init=10 prueba diez inicializaciones y conserva la de menor inercia.
        # Los centroides son los centros de los grupos aprendidos en train.
        ("clusterer", KMeans(n_clusters=clusters, n_init=10, random_state=seed)),
    ])
    with mlflow.start_run(run_name=f"kmeans-k{clusters}") as run:
        LOGGER.info("EJECUCIÓN | clusters=%s | run_id=%s", clusters, run.info.run_id)
        mlflow.log_params({"model_name": model_name, "clusters": clusters, "seed": seed, "test_size": 0.2,
                           "min_silhouette": min_silhouette})
        # El hash identifica el CSV completo, aunque no todas sus columnas se usen.
        mlflow.set_tags({"dataset": "wine.csv", "task": "clustering",
                         "dataset_sha256": dataset_hash(data_path)})
        mlflow.log_artifact(str(data_path), "data")
        # Sin y: el modelo descubre grupos usando solo las características.
        # El escalador aprende sus medias/desviaciones exclusivamente con train.
        pipeline.fit(x_train)
        labels = pipeline.predict(x_test)
        inertia = float(pipeline["clusterer"].inertia_)
        mlflow.log_metric("inertia_train", inertia)
        result = {"run_id": run.info.run_id, "model_name": model_name,
                  "clusters": clusters, "version": None,
                  "silhouette_test": None, "inertia_train": inertia}
        # Silhouette requiere al menos dos grupos y menos grupos que muestras.
        if not 2 <= len(set(labels)) < len(x_test):
            reject(result, "No se puede evaluar silhouette con los grupos obtenidos; modelo no registrado.")
        # La silueta compara cercanía dentro del grupo y separación de otros grupos.
        # Se evalúa en las mismas coordenadas escaladas que utiliza K-Means.
        # Va de -1 a 1: mayor suele indicar grupos mejor definidos; no es accuracy.
        score = float(silhouette_score(pipeline["scaler"].transform(x_test), labels))
        # Inercia: suma de distancias cuadradas a centroides en entrenamiento.
        # Suele bajar al aumentar clusters; no debe ser el único criterio de elección.
        mlflow.log_metric("silhouette_test", score)
        result["silhouette_test"] = score
        LOGGER.info("EVALUACIÓN | clusters=%s | silueta=%.4f | inercia=%.4f | mínimo=%.4f",
                    clusters, score, inertia, min_silhouette)
        mlflow.log_dict({"features": WINE_FEATURES, "output": "cluster_id"}, "schema.json")
        # Guardar ambos pasos permite predecir sin volver a ajustar el escalador.
        info = mlflow.sklearn.log_model(
            sk_model=pipeline, name="model", input_example=x_train.head(3),
            signature=infer_signature(x_train, pipeline.predict(x_train)),
        )
        # Si la evaluación es válida pero no alcanza el mínimo, queda el run y
        # el artefacto para revisión, pero no se crea una versión registrada.
        if score < min_silhouette:
            reject(result, f"Silhouette {score:.4f} inferior al mínimo {min_silhouette:.4f}; modelo no registrado.")
        mlflow.set_tag("quality_gate", "passed")
        # Wine tiene un registro independiente de Iris. Su champion también se
        # selecciona por separado, indicando el nombre elegido en promote.
        version = mlflow.register_model(info.model_uri, model_name)
        result.update(version=version.version, registration_status="registered")
        mlflow.set_tag("registration_status", "registered")
        mlflow.log_dict(result, "registration.json")
        LOGGER.info("REGISTRADO | modelo=%s | clusters=%s | versión=%s", model_name, clusters, version.version)
        print(json.dumps(result, indent=2))
        return result


def train_all_clusters(seed=42, min_silhouette=0.0, data_path=WINE_CSV, model_name=MODEL_NAME):
    """Comparar k=2,3,4,5 con iguales datos y semilla, sin cambiar champion."""
    results = []
    for clusters in CLUSTER_COUNTS:
        try:
            results.append(train(clusters, seed, min_silhouette, data_path, model_name))
        except ClusteringRejected as exc:
            results.append(exc.result)
        except Exception as exc:
            LOGGER.exception("ERROR | modelo=%s | clusters=%s | %s", model_name, clusters, exc)
            results.append({"model_name": model_name, "clusters": clusters,
                            "registration_status": "error", "reason": str(exc)})
    LOGGER.info("RESUMEN DE COMPARACIÓN K-MEANS")
    for result in results:
        LOGGER.info("k=%s | %s | silueta=%s | versión=%s | %s", result["clusters"],
                    result["registration_status"], result.get("silhouette_test"),
                    result.get("version"), result.get("reason", "aprobado"))
    print(json.dumps({"results": results}, indent=2))
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Entrenar K-Means desde wine.csv.")
    parser.add_argument("--model-name", default=MODEL_NAME, help="Nombre del registro de Wine; independiente del registro de Iris.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--clusters", type=int, default=3)
    selection.add_argument("--all-clusters", action="store_true", help="Comparar K-Means con 2, 3, 4 y 5 grupos.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-silhouette", type=float, default=0.25)
    parser.add_argument("--data", default=str(WINE_CSV))
    args = parser.parse_args()
    if args.all_clusters:
        results = train_all_clusters(args.seed, args.min_silhouette, args.data, args.model_name)
        raise SystemExit(0 if all(r["registration_status"] == "registered" for r in results) else 1)
    try:
        train(args.clusters, args.seed, args.min_silhouette, args.data, args.model_name)
    except ClusteringRejected:
        raise SystemExit(1)
    except Exception:
        LOGGER.exception("ERROR | modelo=%s | clusters=%s | entrenamiento/registro incompleto", args.model_name, args.clusters)
        raise SystemExit(1)
