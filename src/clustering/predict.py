"""Inferencia por lotes: asignar un cluster a cada fila de un CSV de Wine."""

import argparse
import json
from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter

from src.clustering.train_cluster import MODEL_NAME
from src.config import ROOT
from src.data import WINE_CSV, WINE_FEATURES, read_dataset
from src.registry import load_registered_model
from src.monitoring import log_wine_batch


def predict_clusters(version=None, data_path=WINE_CSV, model_name=MODEL_NAME, output_path=None):
    """Devolver versión y cluster_ids en el mismo orden que las filas del CSV.

    El archivo debe incluir las 13 características esperadas; las etiquetas
    originales son opcionales y no entran al modelo. El archivo de salida conserva
    todas las columnas originales y añade cluster_id. No se ejecuta fit.
    La salida predeterminada vive en outputs/wine con fecha/hora UTC única.
    """
    batch_started = perf_counter()
    frame, x = read_dataset(data_path, WINE_FEATURES)
    if "cluster_id" in frame.columns:
        raise ValueError("El CSV de entrada ya tiene cluster_id; usa el archivo original para conservar sus columnas.")
    if output_path is None:
        directory = ROOT / "outputs" / "wine"
        stem = Path(data_path).stem
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        destination = directory / f"{stem}_predictions_{timestamp}.csv"
    else:
        destination = Path(output_path).resolve()
    if destination.resolve() == Path(data_path).resolve():
        raise ValueError("El archivo de salida debe ser distinto del CSV de entrada.")
    if destination.exists():
        raise FileExistsError(f"La salida ya existe: {destination}. Elige un nombre nuevo con --output.")
    load_started = perf_counter()
    model, resolved = load_registered_model(version, model_name)
    model_load_ms = (perf_counter() - load_started) * 1000
    # Un cluster es un identificador arbitrario, no una clase de vino ni su calidad.
    # predict aplica el escalado aprendido y asigna cada fila al centro más cercano.
    inference_started = perf_counter()
    labels = model.predict(x)
    batch_inference_ms = (perf_counter() - inference_started) * 1000
    # Se conserva el orden de filas y todas sus columnas, incluidas las etiquetas
    # de referencia si estaban presentes. Solo X se envía al modelo.
    export_started = perf_counter()
    enriched = frame.copy()
    enriched["cluster_id"] = [int(label) for label in labels]
    destination.parent.mkdir(parents=True, exist_ok=True)
    # mode='x' crea exclusivamente un archivo nuevo, incluso ante otra ejecución.
    enriched.to_csv(destination, index=False, encoding="utf-8", mode="x")
    csv_export_ms = (perf_counter() - export_started) * 1000
    # El total llega hasta el CSV escrito; no incluye las escrituras de métricas.
    timings = {"rows_total": len(enriched), "batch_inference_ms": batch_inference_ms,
               "inference_ms_per_row": batch_inference_ms / len(enriched),
               "model_load_ms": model_load_ms, "csv_export_ms": csv_export_ms,
               "batch_total_ms": (perf_counter() - batch_started) * 1000}
    monitoring_run_id = log_wine_batch(model_name, resolved, timings)
    result = {"model_name": model_name, "version": resolved,
              "cluster_ids": [int(label) for label in labels],
              "rows": len(enriched), "output_csv": str(destination.resolve()),
              "monitoring_run_id": monitoring_run_id, **timings}
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Asignar clusters a un CSV con el modelo registrado.")
    parser.add_argument("--model-name", default=MODEL_NAME, help="Nombre del modelo Wine que se cargará del registro.")
    parser.add_argument("--version", type=int)
    parser.add_argument("--data", default=str(WINE_CSV))
    parser.add_argument("--output", help="Ruta de un CSV nuevo de salida; por defecto outputs/wine/.")
    args = parser.parse_args()
    predict_clusters(args.version, args.data, args.model_name, args.output)
