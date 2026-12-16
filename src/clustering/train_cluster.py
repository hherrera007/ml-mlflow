"""Entrenar y versionar K-Means sobre las características químicas de Wine.

Clustering es aprendizaje no supervisado: busca grupos por similitud sin usar
target. No predice la clase original ni una puntuación de calidad del vino.
"""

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

from src.config import ROOT, WINE_MODEL_NAME, configure
from src.data import WINE_CSV, WINE_FEATURES, dataset_hash, read_dataset

MODEL_NAME = WINE_MODEL_NAME


def train(clusters=3, seed=42, min_silhouette=0.0, data_path=WINE_CSV, model_name=MODEL_NAME):
    """Crear un candidato con clusters grupos y exigir una silueta mínima.

    seed controla la división y la inicialización. min_silhouette es la barrera
    de registro, no una comparación automática con la versión champion.
    Devuelve identificadores del run/modelo/versión y la silueta de evaluación.
    """
    configure()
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
    with mlflow.start_run() as run:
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
        # Silhouette requiere al menos dos grupos y menos grupos que muestras.
        if not 2 <= len(set(labels)) < len(x_test):
            mlflow.set_tag("quality_gate", "failed")
            raise ValueError("No se puede evaluar silhouette con los grupos obtenidos.")
        # La silueta compara cercanía dentro del grupo y separación de otros grupos.
        # Se evalúa en las mismas coordenadas escaladas que utiliza K-Means.
        # Va de -1 a 1: mayor suele indicar grupos mejor definidos; no es accuracy.
        score = float(silhouette_score(pipeline["scaler"].transform(x_test), labels))
        # Inercia: suma de distancias cuadradas a centroides en entrenamiento.
        # Suele bajar al aumentar clusters; no debe ser el único criterio de elección.
        mlflow.log_metrics({"silhouette_test": score,
                            "inertia_train": float(pipeline["clusterer"].inertia_)})
        mlflow.log_dict({"features": WINE_FEATURES, "output": "cluster_id"}, "schema.json")
        # Guardar ambos pasos permite predecir sin volver a ajustar el escalador.
        info = mlflow.sklearn.log_model(
            sk_model=pipeline, name="model", input_example=x_train.head(3),
            signature=infer_signature(x_train, pipeline.predict(x_train)),
        )
        # Si la evaluación es válida pero no alcanza el mínimo, queda el run y
        # el artefacto para revisión, pero no se crea una versión registrada.
        if score < min_silhouette:
            mlflow.set_tag("quality_gate", "failed")
            raise ValueError("Silhouette inferior al mínimo; modelo no registrado.")
        mlflow.set_tag("quality_gate", "passed")
        # Wine tiene un registro independiente de Iris. Su champion también se
        # selecciona por separado, indicando el nombre elegido en promote.
        version = mlflow.register_model(info.model_uri, model_name)
        result = {"run_id": run.info.run_id, "model_name": model_name,
                  "version": version.version, "silhouette_test": score}
        print(json.dumps(result, indent=2))
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrenar K-Means desde wine.csv.")
    parser.add_argument("--model-name", default=MODEL_NAME, help="Nombre del registro de Wine; independiente del registro de Iris.")
    parser.add_argument("--clusters", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-silhouette", type=float, default=0.0)
    parser.add_argument("--data", default=str(WINE_CSV))
    args = parser.parse_args()
    train(args.clusters, args.seed, args.min_silhouette, args.data, args.model_name)
