import mlflow
import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from mlflow import MlflowClient

from src.api import app
from src.registry import load_registered_model
from src.supervised.predict import predict
from src.promote import promote
from src.supervised.train_iris import METHODS, QualityGateRejected, build_pipeline, train, train_all
from src.clustering.train_cluster import (
    CLUSTER_COUNTS, ClusteringRejected, train as train_clusters, train_all_clusters,
)
from src.clustering.predict import predict_clusters
from src.data import IRIS_CSV, WINE_CSV, FEATURES, WINE_FEATURES, read_dataset


def test_lifecycle(tmp_path, monkeypatch, caplog):
    # Un registro temporal evita modificar los modelos del usuario.
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    monkeypatch.setattr("src.supervised.train_iris.ROOT", tmp_path)
    first = train()
    second = train(c=0.5)
    assert int(second["version"]) == int(first["version"]) + 1
    promote(first["version"])
    model, version = load_registered_model()
    assert version == first["version"]
    assert predict(model, [[5.1, 3.5, 1.4, 0.2]]) == ["setosa"]
    with TestClient(app) as client:
        assert client.get("/health").json()["model_version"] == version
        response = client.post("/predict", json={"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2})
        assert response.status_code == 200
        assert response.json()["prediction"] == "setosa"
        assert client.post("/predict", json={"sepal_length": -1}).status_code == 422
    promote(second["version"])
    promote(first["version"])
    assert load_registered_model()[1] == first["version"]
    with pytest.raises(ValueError, match="modelo no registrado"):
        train(min_accuracy=1.1)
    client = MlflowClient()
    assert len(client.search_model_versions("name='iris-classifier'")) == 2
    # El rechazo debe explicar su motivo en consola y conservar un informe en el run.
    experiment = client.get_experiment_by_name("iris-training")
    rejected = client.search_runs([experiment.experiment_id], "tags.registration_status = 'rejected'")
    assert len(rejected) == 1
    assert "inferior al mínimo" in rejected[0].data.tags["registration_reason"]
    report = json.loads(Path(client.download_artifacts(rejected[0].info.run_id, "registration.json")).read_text())
    assert report["version"] is None
    assert report["accuracy"] == rejected[0].data.metrics["accuracy"]
    assert report["registration_status"] == "rejected"
    assert "NO REGISTRADO" in caplog.text
    mlflow.end_run()


def test_clustering_lifecycle(tmp_path, monkeypatch):
    import pandas as pd

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'wine.db').as_posix()}")
    monkeypatch.setattr("src.clustering.train_cluster.ROOT", tmp_path)
    monkeypatch.setattr("src.clustering.predict.ROOT", tmp_path)
    # Quitamos las etiquetas para demostrar que el modelo aprende sin target.
    _, x = read_dataset(WINE_CSV, WINE_FEATURES)
    csv = tmp_path / "unlabeled.csv"
    x.to_csv(csv, index=False)
    model_name = "wine-clase"
    first = train_clusters(data_path=csv, model_name=model_name)
    second = train_clusters(clusters=2, data_path=csv, model_name=model_name)
    assert first["model_name"] == model_name
    assert int(second["version"]) == int(first["version"]) + 1
    promote(first["version"], model_name)
    source_bytes = csv.read_bytes()
    result = predict_clusters(data_path=csv, model_name=model_name)
    assert result["model_name"] == model_name
    assert result["version"] == first["version"]
    assert len(result["cluster_ids"]) == len(x)
    assert set(result["cluster_ids"]) <= {0, 1, 2}
    exported = pd.read_csv(result["output_csv"])
    pd.testing.assert_frame_equal(exported.drop(columns="cluster_id"), pd.read_csv(csv))
    assert exported["cluster_id"].tolist() == result["cluster_ids"]
    assert csv.read_bytes() == source_bytes
    assert result["rows"] == len(x)
    # La exportación batch también registra sus tiempos con el modelo real.
    monitoring = MlflowClient().get_run(result["monitoring_run_id"])
    assert monitoring.data.metrics["rows_total"] == len(x)
    assert monitoring.data.metrics["batch_inference_ms"] == result["batch_inference_ms"]
    assert result["inference_ms_per_row"] == result["batch_inference_ms"] / len(x)
    assert result["batch_total_ms"] >= result["batch_inference_ms"]
    assert monitoring.data.tags["model_version"] == str(result["version"])
    # Una segunda ejecución conserva el primer archivo y elige otro nombre.
    first_output_bytes = Path(result["output_csv"]).read_bytes()
    repeated = predict_clusters(data_path=csv, model_name=model_name)
    assert repeated["output_csv"] != result["output_csv"]
    assert Path(result["output_csv"]).read_bytes() == first_output_bytes
    # Conservar también etiquetas y columnas adicionales ajenas a las entradas.
    frame = pd.read_csv(WINE_CSV)
    frame["sample_id"] = [f"vino-{i}" for i in range(len(frame))]
    rich_csv = tmp_path / "wine-with-labels.csv"
    frame.to_csv(rich_csv, index=False)
    explicit_output = tmp_path / "batch-results.csv"
    rich_result = predict_clusters(data_path=rich_csv, model_name=model_name, output_path=explicit_output)
    enriched = pd.read_csv(rich_result["output_csv"])
    pd.testing.assert_frame_equal(enriched.drop(columns="cluster_id"), pd.read_csv(rich_csv))
    with pytest.raises(FileExistsError):
        predict_clusters(data_path=rich_csv, model_name=model_name, output_path=explicit_output)
    with pytest.raises(ValueError, match="distinto"):
        predict_clusters(data_path=rich_csv, model_name=model_name, output_path=rich_csv)
    with pytest.raises(ValueError, match="modelo no registrado"):
        train_clusters(min_silhouette=1.1, data_path=csv, model_name=model_name)
    assert len(MlflowClient().search_model_versions("name='wine-clase'")) == 2
    assert {model.name for model in MlflowClient().search_registered_models()} == {model_name}


def test_csv_validation(tmp_path):
    import pandas as pd

    assert len(read_dataset(IRIS_CSV, FEATURES, require_target=True)[0]) == 150
    assert len(read_dataset(WINE_CSV, WINE_FEATURES)[0]) == 178
    invalid = tmp_path / "invalid.csv"
    pd.DataFrame({"wrong": [1]}).to_csv(invalid, index=False)
    with pytest.raises(ValueError, match="Faltan columnas"):
        read_dataset(invalid, FEATURES)
    pd.DataFrame({feature: [float("inf")] for feature in FEATURES}).to_csv(invalid, index=False)
    with pytest.raises(ValueError, match="finitos"):
        read_dataset(invalid, FEATURES)


@pytest.mark.parametrize("method", METHODS)
def test_iris_methods(tmp_path, monkeypatch, method):
    # Cada método debe poder entrenarse, registrarse y reutilizarse sin cambiar predict.
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'methods.db').as_posix()}")
    monkeypatch.setattr("src.supervised.train_iris.ROOT", tmp_path)
    model_name = f"iris-{method}"
    # Esta prueba verifica guardar/cargar cada método, no que todos superen
    # la barrera operativa actual del 91 %. Los rechazos se prueban por separado.
    result = train(method=method, model_name=model_name, min_accuracy=0.0)
    assert result["model_name"] == model_name
    client = MlflowClient()
    run = client.get_run(result["run_id"])
    assert run.data.params["method"] == method
    assert run.data.params["model_name"] == model_name
    assert "accuracy" in run.data.metrics and "f1_macro" in run.data.metrics
    assert ("C" in run.data.params) == (method in ("logistic-regression", "svm"))
    promote(result["version"], model_name)
    model, _ = load_registered_model(model_name=model_name)
    assert predict(model, [[5.1, 3.5, 1.4, 0.2]]) == ["setosa"]
    assert {model.name for model in client.search_registered_models()} == {model_name}
    # La API también debe cargar el nombre configurado y mostrarlo en la respuesta.
    if method == "random-forest":
        monkeypatch.setattr("src.api.MODEL_NAME", model_name)
        with TestClient(app) as api_client:
            assert api_client.get("/health").json()["model_name"] == model_name
            response = api_client.post("/predict", json={"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2})
            assert response.json()["model_name"] == model_name
            assert response.json()["prediction"] == "setosa"


def test_unknown_method():
    with pytest.raises(ValueError, match="Método desconocido"):
        build_pipeline("invalid")


def test_train_all_continues_after_rejections_and_errors(monkeypatch, caplog):
    attempted = []

    def fake_train(c, seed, min_accuracy, data_path, method, model_name):
        attempted.append((method, c, seed, min_accuracy, data_path, model_name))
        if method == "decision-tree":
            raise QualityGateRejected({"method": method, "version": None,
                                       "registration_status": "rejected", "reason": "mínimo no alcanzado"})
        if method == "random-forest":
            raise RuntimeError("fallo de almacenamiento")
        return {"method": method, "version": "1", "registration_status": "registered"}

    monkeypatch.setattr("src.supervised.train_iris.train", fake_train)
    results = train_all(c=0.5, seed=7, min_accuracy=0.95, data_path="example.csv", model_name="iris-clase")
    assert [row[0] for row in attempted] == list(METHODS)
    assert all(row[1:] == (0.5, 7, 0.95, "example.csv", "iris-clase") for row in attempted)
    assert [row["registration_status"] for row in results] == ["registered", "rejected", "error", "registered", "registered"]
    assert results[2]["reason"] == "fallo de almacenamiento"
    assert results[2]["model_name"] == "iris-clase"
    assert "fallo de almacenamiento" in caplog.text


def test_all_clusters_registered_with_same_data(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'all-wine.db').as_posix()}")
    monkeypatch.setattr("src.clustering.train_cluster.ROOT", tmp_path)
    results = train_all_clusters(model_name="wine-comparacion")
    assert [row["clusters"] for row in results] == list(CLUSTER_COUNTS)
    assert all(row["registration_status"] == "registered" for row in results)
    client = MlflowClient()
    assert len(client.search_model_versions("name='wine-comparacion'")) == 4
    assert not client.get_registered_model("wine-comparacion").aliases
    hashes = set()
    for result in results:
        run = client.get_run(result["run_id"])
        assert run.data.params["clusters"] == str(result["clusters"])
        assert run.data.params["seed"] == "42"
        hashes.add(run.data.tags["dataset_sha256"])
        assert result["silhouette_test"] == run.data.metrics["silhouette_test"]
        assert result["inertia_train"] == run.data.metrics["inertia_train"]
        report = json.loads(Path(client.download_artifacts(result["run_id"], "registration.json")).read_text())
        assert report == result
    assert len(hashes) == 1


def test_all_clusters_continues_after_rejections_and_errors(monkeypatch, caplog):
    attempted = []

    def fake_train(clusters, seed, min_silhouette, data_path, model_name):
        attempted.append((clusters, seed, min_silhouette, data_path, model_name))
        if clusters == 3:
            raise ClusteringRejected({"clusters": clusters, "registration_status": "rejected",
                                      "reason": "silueta insuficiente"})
        if clusters == 4:
            raise RuntimeError("fallo de almacenamiento Wine")
        return {"clusters": clusters, "registration_status": "registered", "version": "1"}

    monkeypatch.setattr("src.clustering.train_cluster.train", fake_train)
    results = train_all_clusters(seed=7, min_silhouette=0.2, data_path="wine.csv", model_name="wine-clase")
    assert [row[0] for row in attempted] == list(CLUSTER_COUNTS)
    assert all(row[1:] == (7, 0.2, "wine.csv", "wine-clase") for row in attempted)
    assert [row["registration_status"] for row in results] == ["registered", "rejected", "error", "registered"]
    assert results[2]["reason"] == "fallo de almacenamiento Wine"
    assert "fallo de almacenamiento Wine" in caplog.text
