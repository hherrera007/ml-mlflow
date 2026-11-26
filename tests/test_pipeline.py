import mlflow
import pytest
from fastapi.testclient import TestClient
from mlflow import MlflowClient

from src.api import app
from src.predict import load_registered_model, predict
from src.promote import promote
from src.train_iris import METHODS, build_pipeline, train
from src.clustering.train_cluster import train as train_clusters
from src.clustering.predict import predict_clusters
from src.data import IRIS_CSV, WINE_CSV, FEATURES, WINE_FEATURES, read_dataset


def test_lifecycle(tmp_path, monkeypatch):
    # Un registro temporal evita modificar los modelos del usuario.
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    monkeypatch.setattr("src.train_iris.ROOT", tmp_path)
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
    assert len(MlflowClient().search_model_versions("name='iris-classifier'")) == 2
    mlflow.end_run()


def test_clustering_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'wine.db').as_posix()}")
    monkeypatch.setattr("src.clustering.train_cluster.ROOT", tmp_path)
    # Quitamos las etiquetas para demostrar que el modelo aprende sin target.
    _, x = read_dataset(WINE_CSV, WINE_FEATURES)
    csv = tmp_path / "unlabeled.csv"
    x.to_csv(csv, index=False)
    first = train_clusters(data_path=csv)
    second = train_clusters(clusters=2, data_path=csv)
    assert int(second["version"]) == int(first["version"]) + 1
    promote(first["version"], "wine-kmeans")
    result = predict_clusters(data_path=csv)
    assert result["version"] == first["version"]
    assert len(result["cluster_ids"]) == len(x)
    assert set(result["cluster_ids"]) <= {0, 1, 2}
    with pytest.raises(ValueError, match="modelo no registrado"):
        train_clusters(min_silhouette=1.1, data_path=csv)
    assert len(MlflowClient().search_model_versions("name='wine-kmeans'")) == 2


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
    monkeypatch.setattr("src.train_iris.ROOT", tmp_path)
    result = train(method=method)
    client = MlflowClient()
    run = client.get_run(result["run_id"])
    assert run.data.params["method"] == method
    assert "accuracy" in run.data.metrics and "f1_macro" in run.data.metrics
    assert ("C" in run.data.params) == (method in ("logistic-regression", "svm"))
    promote(result["version"])
    model, _ = load_registered_model()
    assert predict(model, [[5.1, 3.5, 1.4, 0.2]]) == ["setosa"]


def test_unknown_method():
    with pytest.raises(ValueError, match="Método desconocido"):
        build_pipeline("invalid")
