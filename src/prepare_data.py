"""Exportación explícita y única de las copias incluidas en scikit-learn."""

import argparse

from sklearn.datasets import load_iris, load_wine

from src.config import FEATURES
from src.data import IRIS_CSV, WINE_CSV, WINE_FEATURES


def prepare_data(overwrite=False):
    # Estas funciones se usan solo para preparar los archivos, nunca al entrenar.
    # Los datos vienen con scikit-learn; no hace falta una conexión a Internet.
    for loader, path, features in [
        (load_iris, IRIS_CSV, FEATURES), (load_wine, WINE_CSV, WINE_FEATURES)
    ]:
        if path.exists() and not overwrite:
            print(f"Se conserva {path}; usa --overwrite para regenerarlo.")
            continue
        dataset = loader(as_frame=True)
        frame = dataset.data.set_axis(features, axis=1)
        frame["target"] = dataset.target
        frame["target_name"] = [str(dataset.target_names[i]) for i in dataset.target]
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False, encoding="utf-8")
        print(f"Creado {path}: {len(frame)} filas.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Guardar Iris y Wine en CSV separados.")
    parser.add_argument("--overwrite", action="store_true")
    prepare_data(parser.parse_args().overwrite)
