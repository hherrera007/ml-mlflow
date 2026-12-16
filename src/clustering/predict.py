"""Inferencia por lotes: asignar un cluster a cada fila de un CSV de Wine."""

import argparse
import json

from src.clustering.train_cluster import MODEL_NAME
from src.data import WINE_CSV, WINE_FEATURES, read_dataset
from src.predict import load_registered_model


def predict_clusters(version=None, data_path=WINE_CSV, model_name=MODEL_NAME):
    """Devolver versión y cluster_ids en el mismo orden que las filas del CSV.

    El archivo debe incluir las 13 características esperadas; las etiquetas
    originales son opcionales y se ignoran. No se ejecuta fit ni se exporta otro
    CSV: el resultado se imprime como JSON y también se devuelve como diccionario.
    """
    _, x = read_dataset(data_path, WINE_FEATURES)
    model, resolved = load_registered_model(version, model_name)
    # Un cluster es un identificador arbitrario, no una clase de vino ni su calidad.
    # predict aplica el escalado aprendido y asigna cada fila al centro más cercano.
    labels = model.predict(x)
    result = {"model_name": model_name, "version": resolved,
              "cluster_ids": [int(label) for label in labels]}
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Asignar clusters a un CSV con el modelo registrado.")
    parser.add_argument("--model-name", default=MODEL_NAME, help="Nombre del modelo Wine que se cargará del registro.")
    parser.add_argument("--version", type=int)
    parser.add_argument("--data", default=str(WINE_CSV))
    args = parser.parse_args()
    predict_clusters(args.version, args.data, args.model_name)
