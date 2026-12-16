# Interfaz HTML independiente para Iris

La interfaz está separada de FastAPI. No modifica las rutas REST ni requiere configurar CORS. Usa Python estándar para servir el HTML y reenviar sus consultas a la API local.

El código supervisado de Iris vive en `src/supervised/`; el transporte HTTP sigue en `src/api.py`. Los comandos de esta guía mantienen los mismos nombres después de la reorganización. Esta pantalla solo consulta Iris: el batch de Wine se ejecuta por terminal y exporta sus resultados en `outputs/wine/`.

## 1. Iniciar la API

Desde la raíz del proyecto, con un modelo de Iris ya entrenado y promovido:

```text
pipenv run api
```

## 2. Iniciar la interfaz en otra terminal

```text
pipenv run python frontend/server.py
```

Abre <http://127.0.0.1:8080>. Introduce cuatro medidas o carga un ejemplo y pulsa **Descubrir la especie**. El resultado muestra el nombre y la versión recibidos del servicio; no inventa probabilidades ni vuelve a entrenar.

Estos comandos funcionan en Windows, Linux y macOS. Las dos terminales deben mantenerse abiertas. Si cambias champion, reinicia la API para que cargue la nueva versión.

## Cómo se conectan

```text
Navegador :8080 → servidor de frontend → API FastAPI :8000 → modelo cargado
```

`index.html` realiza peticiones a `/api/health` y `/api/predict` de su propio servidor. `server.py` las reenvía a `/health` y `/predict` de FastAPI y devuelve la respuesta, incluidos los errores de validación. Así se evita el bloqueo entre orígenes del navegador sin alterar el REST.

No abras el HTML con doble clic: las peticiones requieren este servidor. Si el servicio no está disponible, la página muestra un aviso y el intento de predicción informa del problema.

Puedes elegir otros puertos:

```text
pipenv run python frontend/server.py --port 8081 --api-url http://127.0.0.1:8000
```

La página sirve únicamente al modelo Iris. El dibujo es decorativo y los ejemplos solo cargan medidas; la especie mostrada siempre procede de una consulta real al servicio. Esta interfaz y el puente están pensados para la demostración local.

## Ver la latencia de los clics en MLflow

Después de actualizar el código, reinicia la API una vez. Pulsa **Descubrir la especie** varias veces y abre MLflow UI con `pipenv run ui`. En **Experiments → iris-inference** selecciona el run de tu nombre y versión cargados. Revisa `inference_latency_avg_ms`, `api_latency_avg_ms`, los p95 y `requests_total`/`errors_total`. Actualiza MLflow UI para consultar las nuevas muestras; no necesitas ejecutar un comando de medición ni reiniciar este frontend.

El run comienza cuando arranca la API y acumula métricas de sus POST /predict; las consultas de salud de esta página no cuentan. Las mediciones no incluyen el tiempo del navegador ni de este puente, ni indican si la especie predicha era correcta. El registro se hace después de enviar la respuesta, por lo que puede aparecer un instante después del resultado en pantalla.

[Índice de documentación](../docs/README.md) · [README principal](../README.md)
