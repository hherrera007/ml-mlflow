"""Carga compartida de versiones registradas, independiente de Iris o Wine."""

import mlflow.sklearn
from mlflow import MlflowClient

from src.config import MODEL_ALIAS, MODEL_NAME, configure


def load_registered_model(version=None, model_name=MODEL_NAME):
    """Devolver (pipeline entrenado, versión resuelta) del registro MLflow.

    Si version es None, consulta qué entrega señala champion; de lo contrario,
    utiliza el número solicitado. Iris y Wine comparten esta operación, pero
    conservan sus nombres, esquemas y predicciones específicos.
    Cargar un alias no entrena ni selecciona automáticamente el mejor modelo.
    """
    configure()
    resolved = str(version) if version is not None else MlflowClient().get_model_version_by_alias(model_name, MODEL_ALIAS).version
    # models:/nombre/version es una referencia al registro, no una ruta al CSV.
    return mlflow.sklearn.load_model(f"models:/{model_name}/{resolved}"), resolved
