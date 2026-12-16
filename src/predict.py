"""Inferencia de Iris: cargar lo aprendido y predecir sin repetir entrenamiento."""

import argparse
import json

import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient

from src.config import CLASSES, FEATURES, MODEL_ALIAS, MODEL_NAME, configure


def load_registered_model(version=None, model_name=MODEL_NAME):
    """Devolver (pipeline entrenado, versión resuelta) desde el registro MLflow.

    Si version es None, consulta qué entrega señala champion; de lo contrario,
    utiliza el número solicitado. También se reutiliza para cargar wine-kmeans.
    Consultar un alias no entrena ni selecciona automáticamente el mejor modelo.
    """
    configure()
    resolved = str(version) if version is not None else MlflowClient().get_model_version_by_alias(model_name, MODEL_ALIAS).version
    # models:/nombre/version es una referencia al registro, no una ruta al CSV.
    return mlflow.sklearn.load_model(f"models:/{model_name}/{resolved}"), resolved


def predict(model, rows):
    """Convertir medidas en nombres de especies usando un pipeline ya ajustado."""
    # El orden y los nombres coinciden con la firma registrada durante el ajuste.
    frame = pd.DataFrame(rows, columns=FEATURES, dtype=float)
    # El clasificador devuelve códigos 0/1/2; CLASSES los traduce a especies.
    return [CLASSES[int(value)] for value in model.predict(frame)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reutilizar una versión registrada sin entrenar.")
    parser.add_argument("--model-name", default=MODEL_NAME, help="Nombre del clasificador Iris que se cargará del registro.")
    parser.add_argument("--version", type=int)
    args = parser.parse_args()
    model, version = load_registered_model(args.version, args.model_name)
    print(json.dumps({"model_name": args.model_name, "version": version, "predictions": predict(model, [[5.1, 3.5, 1.4, 0.2]])}, indent=2))
