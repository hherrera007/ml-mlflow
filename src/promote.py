import argparse

from mlflow import MlflowClient

from src.config import MODEL_ALIAS, MODEL_NAME, configure


def promote(version, model_name=MODEL_NAME):
    """Mover el alias a una versión evaluada; también permite un rollback."""
    configure()
    client = MlflowClient()
    model = client.get_model_version(model_name, str(version))
    run = client.get_run(model.run_id)
    if run.data.tags.get("quality_gate") != "passed":
        raise ValueError("La versión no ha superado la evaluación.")
    client.set_registered_model_alias(model_name, MODEL_ALIAS, str(version))
    print(f"{model_name}@{MODEL_ALIAS} apunta a la versión {version}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Promover una versión o volver a una anterior.")
    parser.add_argument("--version", required=True, type=int)
    parser.add_argument("--model-name", default=MODEL_NAME)
    args = parser.parse_args()
    promote(args.version, args.model_name)
