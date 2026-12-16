"""Exportación explícita y única de las copias incluidas en scikit-learn."""

import argparse

from sklearn.datasets import load_iris, load_wine

from src.config import FEATURES
from src.data import IRIS_CSV, WINE_CSV, WINE_FEATURES


def prepare_data(overwrite=False):
    """Exportar dos tablas locales para separar preparación y entrenamiento.

    overwrite=False conserva los archivos existentes. True los regenera desde
    las copias incluidas en scikit-learn, reemplazando cualquier edición local.
    """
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
        # target contiene el código de clase; target_name facilita su lectura.
        # Iris aprende de target, mientras que el clustering de Wine lo excluye.
        frame["target"] = dataset.target
        frame["target_name"] = [str(dataset.target_names[i]) for i in dataset.target]
        path.parent.mkdir(parents=True, exist_ok=True)
        # Sin índice adicional: cada columna exportada corresponde a una variable
        # o etiqueta del diccionario; UTF-8 permite texto portable entre sistemas.
        frame.to_csv(path, index=False, encoding="utf-8")
        print(f"Creado {path}: {len(frame)} filas.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Guardar Iris y Wine en CSV separados.")
    parser.add_argument("--overwrite", action="store_true")
    prepare_data(parser.parse_args().overwrite)
