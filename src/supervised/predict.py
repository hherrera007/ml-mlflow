"""Inferencia de Iris: cargar lo aprendido y predecir sin repetir entrenamiento."""

import argparse
import json

import pandas as pd

from src.config import CLASSES, FEATURES, MODEL_NAME
from src.registry import load_registered_model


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
