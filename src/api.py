from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from src.predict import load_registered_model, predict


@asynccontextmanager
async def lifespan(app):
    # Cargamos una sola vez; reiniciar la API aplica un cambio del alias champion.
    app.state.model, app.state.version = load_registered_model()
    yield


app = FastAPI(title="Clasificador Iris · MLOps", lifespan=lifespan)


class Flower(BaseModel):
    """Medidas en centímetros: se rechazan valores ausentes, infinitos o negativos."""
    sepal_length: float = Field(gt=0, allow_inf_nan=False)
    sepal_width: float = Field(gt=0, allow_inf_nan=False)
    petal_length: float = Field(gt=0, allow_inf_nan=False)
    petal_width: float = Field(gt=0, allow_inf_nan=False)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model_version": request.app.state.version}


@app.post("/predict")
def classify(flower: Flower, request: Request):
    # Incluimos la versión para poder rastrear qué modelo produjo cada respuesta.
    label = predict(request.app.state.model, [flower.model_dump()])[0]
    return {"prediction": label, "model_version": request.app.state.version}
