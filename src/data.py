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
    """Validar el esquema antes de entrenar y mantener el orden de variables."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No existe {path}. Ejecuta python -m src.prepare_data.")
    frame = pd.read_csv(path)
    required = features + (["target"] if require_target else [])
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Faltan columnas: {sorted(missing)}")
    x = frame[features].astype(float)
    if x.empty or not np.isfinite(x.to_numpy()).all():
        raise ValueError("Las variables deben contener números finitos y no estar vacías.")
    if require_target and not frame["target"].isin([0, 1, 2]).all():
        raise ValueError("target debe contener únicamente 0, 1 o 2.")
    return frame, x


def dataset_hash(path):
    # Incluye todos los bytes del CSV, también sus etiquetas, para trazabilidad.
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
