"""Seleccionar una entrega registrada sin borrar el historial de versiones."""

import argparse

from mlflow import MlflowClient

from src.config import MODEL_ALIAS, MODEL_NAME, configure


def promote(version, model_name=MODEL_NAME):
    """Hacer que champion apunte a una versión que aprobó su barrera de calidad.

    Promoción es la selección de una versión; rollback es seleccionar una anterior.
    No se reentrena ni se comparan métricas contra el champion existente.
    Una API ya iniciada necesita reiniciarse para cargar la versión elegida.
    """
    configure()
    client = MlflowClient()
    model = client.get_model_version(model_name, str(version))
    # La versión apunta al run que la creó: allí consultamos la evaluación.
    run = client.get_run(model.run_id)
    if run.data.tags.get("quality_gate") != "passed":
        raise ValueError("La versión no ha superado la evaluación.")
    # Cambia el destino del alias; conserva los números y archivos de las versiones.
    client.set_registered_model_alias(model_name, MODEL_ALIAS, str(version))
    print(f"{model_name}@{MODEL_ALIAS} apunta a la versión {version}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Promover una versión o volver a una anterior.")
    parser.add_argument("--version", required=True, type=int)
    parser.add_argument("--model-name", default=MODEL_NAME)
    args = parser.parse_args()
    promote(args.version, args.model_name)
