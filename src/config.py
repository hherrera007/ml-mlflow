import os
from pathlib import Path

import mlflow

ROOT = Path(__file__).resolve().parents[1]
# Las rutas absolutas permiten ejecutar los módulos sin depender de la terminal.
MODEL_NAME = os.getenv("MODEL_NAME", "iris-classifier")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
CLASSES = ["setosa", "versicolor", "virginica"]


def configure():
    """Compartir el mismo registro MLflow entre entrenamiento, promoción y API."""
    uri = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_tracking_uri(uri)
    return uri
