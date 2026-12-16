"""Lectura de los CSV locales; los entrenamientos no cargan datasets integrados."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT, FEATURES

IRIS_CSV = ROOT / "data" / "iris" / "iris.csv"
WINE_CSV = ROOT / "data" / "wine" / "wine.csv"
WINE_FEATURES = [
    "alcohol", "malic_acid", "ash", "alcalinity_of_ash", "magnesium",
    "total_phenols", "flavanoids", "nonflavanoid_phenols", "proanthocyanins",
    "color_intensity", "hue", "od280_od315", "proline",
]


def read_dataset(path, features, require_target=False):
    """Leer y validar un CSV; devolver (tabla completa, variables de entrada X).

    features establece las columnas y su orden. require_target exige la etiqueta
    de especie para Iris; Wine puede agruparse sin etiquetas. Se rechazan tablas
    sin entradas y valores ausentes o infinitos en las variables seleccionadas.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No existe {path}. Ejecuta python -m src.prepare_data.")
    frame = pd.read_csv(path)
    required = features + (["target"] if require_target else [])
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Faltan columnas: {sorted(missing)}")
    # Seleccionar solo features evita que target o target_name entren en X.
    # Convertir a float también hace fallar entradas que no representan números.
    x = frame[features].astype(float)
    if x.empty or not np.isfinite(x.to_numpy()).all():
        raise ValueError("Las variables deben contener números finitos y no estar vacías.")
    if require_target and not frame["target"].isin([0, 1, 2]).all():
        raise ValueError("target debe contener únicamente 0, 1 o 2.")
    return frame, x


def dataset_hash(path):
    """Obtener una huella SHA-256 de 64 caracteres hexadecimales del archivo.

    El mismo contenido byte a byte genera la misma huella, independientemente
    del algoritmo entrenado. Cambiar datos, etiquetas o formato puede cambiarla.
    No es cifrado, firma digital ni copia de seguridad: identifica el archivo,
    pero no permite reconstruirlo. La copia se guarda por separado en MLflow.
    """
    # read_bytes lee el archivo completo; sha256 calcula la huella y hexdigest
    # la expresa como texto hexadecimal que podemos registrar en un tag del run.
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
