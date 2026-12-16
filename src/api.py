"""Servicio HTTP local que reutiliza la versión seleccionada de Iris."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from src.registry import load_registered_model
from src.supervised.predict import predict
from src.config import MODEL_NAME


@asynccontextmanager
async def lifespan(app):
    """Preparar el modelo al arrancar el servidor, antes de atender peticiones."""
    # Cargamos una sola vez; reiniciar la API aplica un cambio del alias champion.
    # app.state comparte el modelo entre peticiones sin cargarlo en cada consulta.
    # Uvicorn inicia este módulo: el nombre se configura con la variable MODEL_NAME.
    app.state.model_name = MODEL_NAME
    app.state.model, app.state.version = load_registered_model(model_name=MODEL_NAME)
    yield


app = FastAPI(title="Clasificador Iris · MLOps", lifespan=lifespan)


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
    label = predict(request.app.state.model, [flower.model_dump()])[0]
    return {"prediction": label, "model_name": request.app.state.model_name, "model_version": request.app.state.version}
