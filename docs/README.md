# Guías del proyecto

Este índice organiza la documentación operativa. Los comandos se ejecutan desde la raíz del proyecto y funcionan en los tres sistemas salvo donde se indique lo contrario.

| Orden | Documento | Contenido |
|---|---|---|
| 1 | [Desde cero](README_DESDE_CERO.md) | Requisitos, instalación en Windows/Linux/macOS, activación, primera ejecución, SHA-256 y reinicio del historial. |
| 2 | [Comandos](README_COMANDOS.md) | Secuencias actuales de Iris, Wine, selección de versiones, API, HTML y exportación de resultados. |
| 3 | [Registros de MLflow](README_REGISTROS_MLFLOW.md) | Parámetros, métricas, versiones y monitoreo automático de latencia en iris-inference y wine-inference. |
| 4 | [Interfaz HTML](../frontend/README.md) | Formulario independiente para la API de Iris y ejecución de sus dos procesos. |
| 5 | [Diccionario de Iris](../data/iris/diccionario_datos.md) | Entradas y etiquetas de la clasificación supervisada. |
| 6 | [Diccionario de Wine](../data/wine/diccionario_datos.md) | Trece entradas, etiquetas de referencia, muestra batch y cluster_id de salida. |

## Organización actual

Iris vive en `src/supervised/`; Wine en `src/clustering/`. La carga de modelos es común y vive en `src/registry.py`. Configuración, datos, promoción y transporte HTTP permanecen compartidos en `src/`.

Los atajos `pipenv run train-iris`, `predict`, `train-cluster`, `predict-clusters`, `promote`, `api`, `ui` y `test` mantienen sus nombres. Los CSV batch se generan en `outputs/wine/` con fecha/hora UTC para distinguir ejecuciones.

Iris registra tiempos y contadores al usar la API o su formulario. Wine registra tiempos y filas de cada lote completado. Ambos usan el MLflow local ya instalado, sin suscripción ni comando de medición adicional. Es necesario reiniciar Iris tras actualizar el código.

[Volver al README principal](../README.md)
