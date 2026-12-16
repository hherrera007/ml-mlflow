import pytest
from fastapi.testclient import TestClient
from mlflow import MlflowClient

from src.api import app
from src.config import configure
from src.monitoring import EXPERIMENT, InferenceMonitor, log_wine_batch


def test_monitor_aggregates_times_errors_and_steps(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'monitor.db').as_posix()}")
    configure()
    monitor = InferenceMonitor("iris-test", "7")
    monitor.record(10.0, 2.0, 200)
    monitor.record(30.0, 4.0, 200)
    monitor.record(8.0, None, 422)
    run = monitor.client.get_run(monitor.run_id)
    metrics = run.data.metrics
    assert metrics["requests_total"] == 3
    assert metrics["inferences_total"] == 2
    assert metrics["errors_total"] == 1
    assert metrics["error_rate"] == pytest.approx(1 / 3)
    assert metrics["api_latency_avg_ms"] == 16
    assert metrics["inference_latency_avg_ms"] == 3
    assert metrics["api_latency_p95_last1000_ms"] == 30
    assert metrics["inference_latency_p95_last1000_ms"] == 4
    assert run.data.params["model_version"] == "7"
    history = monitor.client.get_metric_history(monitor.run_id, "api_latency_ms")
    assert [entry.step for entry in history] == [1, 2, 3]
    monitor.close()
    assert monitor.client.get_run(monitor.run_id).info.status == "FINISHED"


class ExampleModel:
    def predict(self, frame):
        return [0] * len(frame)


def test_api_records_live_metrics_without_changing_responses(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'api-monitor.db').as_posix()}")
    monkeypatch.setenv("MLFLOW_INFERENCE_MONITORING", "true")
    monkeypatch.setattr("src.api.MODEL_NAME", "iris-monitored")

    def load_model(**kwargs):
        configure()
        assert kwargs["model_name"] == "iris-monitored"
        return ExampleModel(), "8"

    monkeypatch.setattr("src.api.load_registered_model", load_model)
    payload = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
    with TestClient(app) as client:
        client.get("/health")
        client.get("/docs")
        for _ in range(2):
            response = client.post("/predict", json=payload)
            assert response.json() == {"prediction": "setosa", "model_name": "iris-monitored", "model_version": "8"}
        assert client.post("/predict", json={"sepal_length": -1}).status_code == 422
        # Los contadores ya deben estar disponibles con la API aún en ejecución.
        monitor = app.state.monitor
        run = monitor.client.get_run(monitor.run_id)
        assert run.info.status == "RUNNING"
        assert run.data.metrics["requests_total"] == 3
        assert run.data.metrics["inferences_total"] == 2
        assert run.data.metrics["errors_total"] == 1
        assert run.data.metrics["inference_latency_avg_ms"] > 0
        assert run.data.metrics["api_latency_avg_ms"] > 0
        assert run.data.tags["model_version"] == "8"
    assert monitor.client.get_run(monitor.run_id).info.status == "FINISHED"


def test_api_monitoring_can_be_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'disabled.db').as_posix()}")
    monkeypatch.setenv("MLFLOW_INFERENCE_MONITORING", "false")
    monkeypatch.setattr("src.api.load_registered_model", lambda **kwargs: (ExampleModel(), "1"))
    configure()
    with TestClient(app) as client:
        assert app.state.monitor is None
        assert client.get("/health").status_code == 200
        response = client.post("/predict", json={"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2})
        assert response.status_code == 200
    assert MlflowClient().get_experiment_by_name(EXPERIMENT) is None


def test_wine_batch_metrics_use_separate_experiment(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'batch-monitor.db').as_posix()}")
    configure()
    metrics = {"rows_total": 5, "batch_inference_ms": 10.0, "inference_ms_per_row": 2.0,
               "batch_total_ms": 35.0, "model_load_ms": 20.0, "csv_export_ms": 3.0}
    run_id = log_wine_batch("wine-test", "2", metrics)
    client = MlflowClient()
    run = client.get_run(run_id)
    assert run.info.experiment_id == client.get_experiment_by_name("wine-inference").experiment_id
    assert run.info.status == "FINISHED"
    assert run.data.metrics == metrics
    assert run.data.params["model_name"] == "wine-test"
    assert run.data.tags["model_version"] == "2"
    monkeypatch.setenv("MLFLOW_INFERENCE_MONITORING", "false")
    assert log_wine_batch("wine-test", "2", metrics) is None
