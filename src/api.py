"""Servicio HTTP local que reutiliza la versión seleccionada de Iris."""

from contextlib import asynccontextmanager
import logging
import os
from time import perf_counter

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field
from starlette.background import BackgroundTasks

from src.registry import load_registered_model
from src.supervised.predict import predict
from src.config import MODEL_NAME
from src.monitoring import InferenceMonitor

LOGGER = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app):
    """Preparar el modelo al arrancar el servidor, antes de atender peticiones."""
    # Cargamos una sola vez; reiniciar la API aplica un cambio del alias champion.
    # app.state comparte el modelo entre peticiones sin cargarlo en cada consulta.
    # Uvicorn inicia este módulo: el nombre se configura con la variable MODEL_NAME.
    app.state.model_name = MODEL_NAME
    app.state.model, app.state.version = load_registered_model(model_name=MODEL_NAME)
    app.state.monitor = None
    if os.getenv("MLFLOW_INFERENCE_MONITORING", "true").lower() not in ("false", "0", "no"):
        try:
            app.state.monitor = InferenceMonitor(MODEL_NAME, app.state.version)
        except Exception:
            LOGGER.exception("La API continúa disponible, pero no se pudo iniciar el monitoreo en MLflow")
    try:
        yield
    finally:
        if app.state.monitor is not None:
            app.state.monitor.close()


app = FastAPI(title="Clasificador Iris · MLOps", lifespan=lifespan)


@app.middleware("http")
async def monitor_prediction(request: Request, call_next):
    """Medir solo POST /predict; health y docs no aumentan los contadores."""
    monitor = getattr(request.app.state, "monitor", None)
    if request.url.path != "/predict" or request.method != "POST" or monitor is None:
        return await call_next(request)
    started = perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        # Un fallo no controlado también se contabiliza como error del servicio.
        # Ejecutamos el registro fuera del bucle asíncrono.
        from starlette.concurrency import run_in_threadpool

        await run_in_threadpool(monitor.record, (perf_counter() - started) * 1000, None, 500)
        raise
    api_ms = (perf_counter() - started) * 1000
    background = BackgroundTasks()
    if response.background is not None:
        background.add_task(response.background)
    background.add_task(monitor.record, api_ms, getattr(request.state, "inference_ms", None), response.status_code)
    response.background = background
    return response


class Flower(BaseModel):
    """Medidas en centímetros: se rechazan valores ausentes, infinitos o negativos."""
    # Pydantic valida el JSON: gt=0 exige un valor positivo; allow_inf_nan=False
    # rechaza NaN e infinitos. Los campos obligatorios ausentes se rechazan también.
    sepal_length: float = Field(gt=0, allow_inf_nan=False)
    sepal_width: float = Field(gt=0, allow_inf_nan=False)
    petal_length: float = Field(gt=0, allow_inf_nan=False)
    petal_width: float = Field(gt=0, allow_inf_nan=False)


@app.get("/health")
def health(request: Request):
    """Mostrar disponibilidad y versión cargada; no mide precisión ni deriva."""
    return {"status": "ok", "model_name": request.app.state.model_name, "model_version": request.app.state.version}


@app.post("/predict")
def classify(flower: Flower, request: Request):
    """Recibir una flor validada y devolver especie y versión del modelo."""
    # model_dump convierte el objeto validado en un diccionario de medidas.
    # Incluimos la versión para poder rastrear qué modelo produjo cada respuesta.
    started = perf_counter()
    label = predict(request.app.state.model, [flower.model_dump()])[0]
    request.state.inference_ms = (perf_counter() - started) * 1000
    return {"prediction": label, "model_name": request.app.state.model_name, "model_version": request.app.state.version}
