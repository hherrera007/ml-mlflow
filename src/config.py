"""Valores compartidos para conectar todas las etapas con el mismo registro."""

import os
from pathlib import Path

import mlflow

# __file__ es este archivo; parents[1] obtiene la carpeta raíz del proyecto.
# La ruta absoluta evita depender de la carpeta actual para los valores por defecto.
ROOT = Path(__file__).resolve().parents[1]
# Una variable de entorno permite cambiar el valor sin editar el código.
MODEL_NAME = os.getenv("MODEL_NAME", "iris-classifier")
# Wine usa otra variable para que cambiar la API de Iris no redirija su registro.
WINE_MODEL_NAME = os.getenv("WINE_MODEL_NAME", "wine-kmeans")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
# El orden debe corresponder a target=0, target=1 y target=2 en el CSV de Iris.
CLASSES = ["setosa", "versicolor", "virginica"]


def configure():
    """Establecer la URI de Tracking y devolverla para otros consumidores.

    Por defecto SQLite conserva los metadatos en mlflow.db. Los archivos de los
    modelos se guardan aparte como artefactos. Una URI es la dirección del backend;
    si se configura una SQLite relativa, se resuelve desde la carpeta de ejecución.
    """
    uri = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_tracking_uri(uri)
    return uri
