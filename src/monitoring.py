"""Métricas locales de inferencia en MLflow, separadas de los entrenamientos.

Cada arranque de la API crea un run asociado al modelo y versión cargados.
Se guardan tiempos y contadores, no medidas de flores ni predicciones individuales.
"""

import logging
import math
import os
from collections import deque
from threading import Lock
from time import time

import mlflow
from mlflow import MlflowClient
from mlflow.entities import Metric, Param
from mlflow.exceptions import MlflowException

LOGGER = logging.getLogger(__name__)
EXPERIMENT = "iris-inference"
WINDOW = 1000


def experiment_id(client, name):
    """Localizar o crear un experimento sin confundirlo con los entrenamientos."""
    experiment = client.get_experiment_by_name(name)
    if experiment is None:
        try:
            client.create_experiment(name)
        except MlflowException:
            if client.get_experiment_by_name(name) is None:
                raise
        experiment = client.get_experiment_by_name(name)
    return experiment.experiment_id


def log_wine_batch(model_name, model_version, metrics):
    """Registrar una ejecución batch terminada sin subir el CSV ni reentrenar.

    La media por fila es amortizada: tiempo del lote / número de filas; no es
    una distribución de latencias individuales ni un percentil por cada vino.
    Un fallo de registro se informa y no elimina el CSV generado correctamente.
    """
    if os.getenv("MLFLOW_INFERENCE_MONITORING", "true").lower() in ("false", "0", "no"):
        return None
    client = None
    run_id = None
    try:
        client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())
        run = client.create_run(experiment_id(client, "wine-inference"), tags={
            "mlflow.runName": f"{model_name}-v{model_version}-batch",
            "task": "batch_inference_monitoring", "model_name": model_name,
            "model_version": str(model_version),
        })
        run_id = run.info.run_id
        timestamp = int(time() * 1000)
        client.log_batch(run_id, params=[
            Param("model_name", model_name), Param("model_version", str(model_version)),
            Param("latency_unit", "milliseconds"),
        ], metrics=[Metric(key, float(value), timestamp, 0) for key, value in metrics.items()])
        client.set_terminated(run_id)
        LOGGER.info("Batch registrado en wine-inference | run_id=%s", run_id)
        return run_id
    except Exception:
        LOGGER.exception("No se pudieron registrar las métricas batch de Wine en MLflow")
        if client is not None and run_id is not None:
            try:
                client.set_terminated(run_id, status="FAILED")
            except Exception:
                LOGGER.exception("No se pudo cerrar el run batch %s", run_id)
        return None


def percentile95(values):
    """Percentil por rango más cercano: 95 % de las muestras no lo supera."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


class InferenceMonitor:
    """Acumular métricas de una instancia del servicio con escrituras protegidas.

    Se usa MlflowClient con un run_id explícito, sin activar un run global que
    pudiera confundirse con el entrenamiento. El registro ocurre en segundo
    plano después de enviar la respuesta, y fuera de la medición de latencia.
    """

    def __init__(self, model_name, model_version):
        self.client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())
        run = self.client.create_run(experiment_id(self.client, EXPERIMENT), tags={
            "mlflow.runName": f"{model_name}-v{model_version}-serving",
            "task": "inference_monitoring", "model_name": model_name,
            "model_version": str(model_version),
        })
        self.run_id = run.info.run_id
        self.lock = Lock()
        self.requests = self.errors = self.inferences = 0
        self.api_sum = self.inference_sum = 0.0
        self.api_min = self.inference_min = float("inf")
        self.api_max = self.inference_max = 0.0
        # Ventana limitada: el p95 usa las últimas 1000 mediciones, no todo el historial.
        self.api_window = deque(maxlen=WINDOW)
        self.inference_window = deque(maxlen=WINDOW)
        self.client.log_batch(self.run_id, params=[
            Param("model_name", model_name), Param("model_version", str(model_version)),
            Param("p95_window_size", str(WINDOW)),
            Param("latency_unit", "milliseconds"),
        ])
        LOGGER.info("Monitoreo MLflow: experimento=%s | run_id=%s", EXPERIMENT, self.run_id)

    def record(self, api_ms, inference_ms, status_code):
        """Registrar un POST /predict; HTTP >=400 cuenta como error de petición.

        api_ms mide procesamiento dentro del servidor hasta obtener la respuesta,
        sin red/cliente ni escrituras de métricas. inference_ms mide la función
        predict de Iris (preparación de tabla, pipeline y traducción a especie).
        Una entrada inválida no ejecuta predict y no aporta tiempo de inferencia.
        """
        with self.lock:
            self.requests += 1
            self.errors += int(status_code >= 400)
            self.api_sum += api_ms
            self.api_min = min(self.api_min, api_ms)
            self.api_max = max(self.api_max, api_ms)
            self.api_window.append(api_ms)
            metrics = {
                "requests_total": self.requests, "errors_total": self.errors,
                "successes_total": self.requests - self.errors,
                "error_rate": self.errors / self.requests,
                "http_status": status_code,
                "api_latency_ms": api_ms,
                "api_latency_avg_ms": self.api_sum / self.requests,
                "api_latency_min_ms": self.api_min, "api_latency_max_ms": self.api_max,
                "api_latency_p95_last1000_ms": percentile95(self.api_window),
            }
            if inference_ms is not None:
                self.inferences += 1
                self.inference_sum += inference_ms
                self.inference_min = min(self.inference_min, inference_ms)
                self.inference_max = max(self.inference_max, inference_ms)
                self.inference_window.append(inference_ms)
                metrics.update({
                    "inference_latency_ms": inference_ms,
                    "inference_latency_avg_ms": self.inference_sum / self.inferences,
                    "inference_latency_min_ms": self.inference_min,
                    "inference_latency_max_ms": self.inference_max,
                    "inference_latency_p95_last1000_ms": percentile95(self.inference_window),
                })
            metrics["inferences_total"] = self.inferences
            timestamp = int(time() * 1000)
            try:
                self.client.log_batch(self.run_id, metrics=[
                    Metric(key, float(value), timestamp, self.requests)
                    for key, value in metrics.items()
                ])
            except Exception:
                # Un problema de observabilidad no debe romper una predicción válida.
                # Se informa en la terminal; puede faltar ese punto de la curva.
                LOGGER.exception("No se pudieron registrar las métricas de inferencia en MLflow")

    def close(self):
        """Cerrar el run cuando la API termina normalmente."""
        with self.lock:
            try:
                self.client.set_terminated(self.run_id)
            except Exception:
                LOGGER.exception("No se pudo cerrar el run de monitoreo %s", self.run_id)
