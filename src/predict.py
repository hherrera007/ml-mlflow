import argparse
import json

import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient

from src.config import CLASSES, FEATURES, MODEL_ALIAS, MODEL_NAME, configure


def load_registered_model(version=None, model_name=MODEL_NAME):
    """Resolver el alias una vez y cargar una versión concreta del registro."""
    configure()
    resolved = str(version) if version is not None else MlflowClient().get_model_version_by_alias(model_name, MODEL_ALIAS).version
    return mlflow.sklearn.load_model(f"models:/{model_name}/{resolved}"), resolved


def predict(model, rows):
    # El orden y los nombres coinciden con la firma registrada durante el ajuste.
    frame = pd.DataFrame(rows, columns=FEATURES, dtype=float)
    return [CLASSES[int(value)] for value in model.predict(frame)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reutilizar una versión registrada sin entrenar.")
    parser.add_argument("--version", type=int)
    args = parser.parse_args()
    model, version = load_registered_model(args.version)
    print(json.dumps({"version": version, "predictions": predict(model, [[5.1, 3.5, 1.4, 0.2]])}, indent=2))
