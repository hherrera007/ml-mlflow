import argparse
import json

from src.clustering.train_cluster import MODEL_NAME
from src.data import WINE_CSV, WINE_FEATURES, read_dataset
from src.predict import load_registered_model


def predict_clusters(version=None, data_path=WINE_CSV):
    """Reutilizar el pipeline registrado para asignar grupos a filas de un CSV."""
    _, x = read_dataset(data_path, WINE_FEATURES)
    model, resolved = load_registered_model(version, MODEL_NAME)
    # Un cluster es un identificador arbitrario, no una clase de vino ni su calidad.
    labels = model.predict(x)
    result = {"model_name": MODEL_NAME, "version": resolved,
              "cluster_ids": [int(label) for label in labels]}
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Asignar clusters a un CSV con el modelo registrado.")
    parser.add_argument("--version", type=int)
    parser.add_argument("--data", default=str(WINE_CSV))
    args = parser.parse_args()
    predict_clusters(args.version, args.data)
