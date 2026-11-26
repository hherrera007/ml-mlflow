# Clase teórica: MLOps y el ciclo de vida de un modelo

**Nivel:** introductorio. **Duración sugerida:** 60 minutos. **Requisitos:** reconocer qué son una tabla de datos, una variable de entrada y una predicción.

Esta clase desarrolla los dos puntos del curso:

> **2. Comprensión del ciclo de vida de un modelo en producción.**
>
> **3. Implementación de un pipeline MLOps que permita entrenar, registrar, versionar y reutilizar un modelo.**


## Objetivos de aprendizaje

Al terminar, el estudiante podrá explicar qué ocurre antes y después del entrenamiento, distinguir una ejecución de una versión, describir un pipeline reproducible y justificar cómo elegir, reutilizar y recuperar un modelo.

## Guion para el docente

| Tiempo | Actividad |
|---|---|
| 0–10 minutos | Presentar un problema y definir MLOps. |
| 10–30 minutos | Desarrollar el ciclo de vida de un modelo en producción. |
| 30–45 minutos | Explicar entrenamiento, registro, versionado y reutilización. |
| 45–55 minutos | Resolver los casos de decisión. |
| 55–60 minutos | Comprobar comprensión y enlazar con la práctica. |

## 1. ¿Qué es MLOps?

**MLOps** significa *Machine Learning Operations*. Es el conjunto de prácticas que organiza la construcción, entrega y operación de sistemas que utilizan modelos de aprendizaje automático.

Imagina que entrenaste un modelo que reconoce flores. Hoy funciona en tu computadora. Para que otra aplicación lo use mañana, debes poder responder:

- ¿Con qué datos y código se entrenó?
- ¿Qué resultados obtuvo y con qué configuración?
- ¿Dónde está guardado el modelo completo?
- ¿Qué versión está respondiendo a los usuarios?
- ¿Cómo sabemos si sigue funcionando bien?
- ¿Cómo regresamos a una versión anterior si aparece un problema?

MLOps ayuda a responder esas preguntas mediante procesos, herramientas y responsabilidades claras. MLflow es una herramienta que nos ayuda a implementarlo; instalar MLflow por sí solo no completa todo MLOps.

### Conceptos que conviene separar

| Concepto | Explicación sencilla |
|---|---|
| Algoritmo | Procedimiento que aprende a partir de los datos, como un árbol de decisión. |
| Modelo entrenado | Resultado de aplicar un algoritmo a unos datos: contiene lo aprendido. |
| Entrenamiento | Proceso de ajustar el modelo con ejemplos. |
| Inferencia o predicción | Uso de un modelo ya entrenado para procesar nuevas entradas. |
| Producción | Entorno en el que el sistema se utiliza de forma real para atender usuarios o procesos. |
| Pipeline | Secuencia organizada de pasos que transforma entradas en resultados. |

La predicción puede ocurrir por una API o en un proceso por lotes, por ejemplo al procesar un CSV cada noche. Ejecutar una API local es una demostración de servicio; operar en producción añade necesidades de disponibilidad, acceso, seguimiento y mantenimiento.

## 2. Comprensión del ciclo de vida de un modelo en producción

El trabajo no termina cuando el modelo aprende. Su ciclo de vida conecta el problema inicial con su uso y mantenimiento.

```mermaid
flowchart LR
    A[Definir el problema] --> B[Preparar y validar datos]
    B --> C[Entrenar]
    C --> D[Evaluar]
    D --> E[Registrar y versionar]
    E --> F[Seleccionar y desplegar]
    F --> G[Predecir y monitorear]
    G --> H[Revisar y reentrenar]
    H --> B
```

### 2.1. Definir el problema

Primero se decide para qué sirve el sistema y cómo se juzgará su utilidad. Predecir una especie, estimar una cantidad y descubrir grupos son tareas distintas.

| Tarea | Pregunta | Ejemplo de salida |
|---|---|---|
| Clasificación | ¿A qué categoría pertenece? | Especie de flor. |
| Regresión | ¿Qué cantidad esperamos? | Una demanda estimada. |
| Clustering | ¿Qué observaciones se parecen? | Un grupo de vinos similares. |

La regresión logística, pese a su nombre, se utiliza aquí para **clasificación**. K-Means realiza **clustering**.

### 2.2. Preparar y validar los datos

Hay que conocer la procedencia, las columnas, los tipos, los valores ausentes y el significado de las unidades. Un diccionario de datos ayuda a mantener ese acuerdo.

Las características de entrada se suelen representar como **X**. En aprendizaje supervisado, la respuesta conocida se representa como **y**, etiqueta o target. El modelo usa X para aprender a predecir y; introducir la respuesta entre las entradas produce fuga de información.

En clustering no proporcionamos una respuesta correcta durante el ajuste. Aunque el archivo incluya clases originales, podemos excluirlas y agrupar solo por las características.

### 2.3. Separar entrenamiento y evaluación

El modelo necesita ejemplos para aprender y ejemplos reservados para examinarlo. Una división didáctica es 80 % para entrenamiento y 20 % para evaluación.

El preprocesamiento que aprende de los datos, como calcular medias y desviaciones para escalar, también se ajusta solo con entrenamiento. Después se aplica la misma transformación a evaluación y a las entradas futuras.

Para comparar algoritmos, debemos mantener condiciones equivalentes: mismos datos, mismas particiones y métricas apropiadas. En problemas temporales, la división debe respetar el tiempo; una división aleatoria no sirve para todos los casos.

### 2.4. Entrenar y experimentar

Se elige un algoritmo, se fijan sus parámetros y se ejecuta el ajuste. Cada intento constituye una **ejecución** o *run*.

El resultado depende de los datos, la configuración y el entorno. Por eso interesa conservar el código, las dependencias, los parámetros, la identidad de los datos y las semillas utilizadas. Una semilla ayuda a repetir operaciones aleatorias; por sí sola no garantiza reproducibilidad entre todos los entornos.

### 2.5. Evaluar y decidir

Una métrica resume un aspecto del comportamiento del modelo.

| Métrica | Uso en esta clase | Interpretación |
|---|---|---|
| Accuracy | Clasificación | Fracción de predicciones correctas. |
| F1 macro | Clasificación | Promedio del F1 de las clases, dando a cada una el mismo peso. |
| Silueta | Clustering | Cohesión y separación de los grupos; va de -1 a 1. |
| Inercia | K-Means | Suma de distancias cuadradas a los centroides. |

Una silueta mayor suele sugerir grupos más definidos. La inercia suele reducirse al aumentar el número de grupos, por lo que no basta con elegir la menor. Accuracy y silueta miden propiedades distintas y no se comparan entre sí.

Una **barrera de calidad** establece un mínimo aceptable. Superar el mínimo permite considerar el candidato; no demuestra que sea mejor que el modelo actual. También pueden importar latencia, coste, estabilidad y utilidad para el problema.

Si probamos muchas configuraciones y elegimos siempre por la misma partición de evaluación, podemos terminar adaptando la selección a esos datos. Para una estimación final más sólida se pueden usar validación cruzada y un conjunto final independiente.

### 2.6. Registrar y versionar

Registrar una ejecución permite conservar sus parámetros, métricas, anotaciones y archivos. Registrar un modelo permite organizar entregas que posteriormente se pueden cargar.

El **versionado** distingue esas entregas: versión 1, versión 2, etc. Una versión nueva no tiene por qué mejorar la anterior. Las versiones previas facilitan comparar y recuperar comportamientos anteriores.

### 2.7. Seleccionar, desplegar y reutilizar

Se elige una versión y se integra con la aplicación o el proceso que la necesita. Un alias como `champion` puede señalar la versión elegida sin cambiar su número original.

Hay tres operaciones diferentes:

| Operación | Qué hace |
|---|---|
| Registrar | Hace que una versión esté disponible en el catálogo. |
| Promover | Selecciona una versión para un uso determinado. |
| Desplegar o cargar en el servicio | Hace que el proceso que atiende predicciones utilice esa versión. |

Cambiar un alias no garantiza que un servicio ya iniciado recargue el modelo. Esa actualización debe estar definida por la aplicación.

### 2.8. Monitorear en producción

Conviene observar varias dimensiones:

| Dimensión | Qué observamos | Ejemplo |
|---|---|---|
| Operación del servicio | Disponibilidad, errores, tiempos de respuesta | La API responde, pero tarda demasiado. |
| Calidad de las entradas | Esquema, ausencias, valores inesperados | Llegan medidas en otra unidad. |
| Cambios en los datos | Diferencias respecto a datos anteriores | Las entradas actuales tienen otra distribución. |
| Rendimiento predictivo | Resultados frente a respuestas reales, cuando existen | Baja la accuracy después de recibir las etiquetas reales. |
| Utilidad del resultado | Si las salidas siguen ayudando al proceso | Los grupos de clientes ya no permiten acciones útiles. |

Una respuesta de salud correcta no demuestra calidad predictiva. Un cambio de distribución de entradas tampoco prueba por sí solo que el modelo empeoró; requiere investigación. La relación entre las entradas y la respuesta también puede cambiar con el tiempo.

### 2.9. Mantener, reentrenar o retirar

Ante un problema, se investiga su causa. Puede ser necesario corregir los datos, ajustar la aplicación, reentrenar o volver a una versión anterior mediante **rollback**.

El reentrenamiento produce otro candidato que debe evaluarse antes de sustituir al actual. También puede llegar el momento de retirar un modelo si deja de ser útil.

## 3. Implementación de un pipeline MLOps para entrenar, registrar, versionar y reutilizar

Un pipeline transforma estos conceptos en pasos repetibles con entradas y salidas claras.

| Paso | Entrada | Acción | Salida o evidencia |
|---|---|---|---|
| Preparar | Datos de origen | Construir un dataset y validar su esquema | Datos identificables y documentados. |
| Entrenar | Datos de entrenamiento y parámetros | Ajustar preprocesamiento y algoritmo | Pipeline entrenado. |
| Evaluar | Modelo y datos reservados | Calcular métricas y aplicar criterios | Métricas y decisión de aceptación. |
| Registrar | Resultados y archivos | Asociarlos a una ejecución | Historial consultable y trazable. |
| Versionar | Modelo candidato aceptado | Crear una entrega identificada | Nombre y número de versión. |
| Seleccionar | Versiones y criterios | Elegir el candidato para uso | Referencia o alias a la versión elegida. |
| Reutilizar | Referencia del modelo y nuevas entradas | Cargar y ejecutar predict | Predicciones sin reentrenar. |

### Dos significados de pipeline

El **pipeline del modelo** encadena preprocesamiento y algoritmo. Por ejemplo: escalador → clasificador. Guardarlos juntos evita que la aplicación olvide aplicar la transformación aprendida.

El **pipeline MLOps** es más amplio: incluye datos, entrenamiento, evaluación, registro, selección y operación. Puede coordinarse con comandos manuales o con herramientas de automatización. Tener un pipeline no significa que todas sus decisiones sean automáticas.

### Qué conviene conservar

| Elemento | Motivo |
|---|---|
| Código y configuración | Entender cómo se construyó el modelo. |
| Dependencias | Reconstruir el entorno de ejecución. |
| Datos o una referencia recuperable | Identificar los ejemplos utilizados. Un hash identifica cambios, pero no reconstruye datos perdidos. |
| Parámetros y métricas | Comparar experimentos con criterios explícitos. |
| Pipeline completo | Reutilizar preprocesamiento y modelo juntos. |
| Firma y ejemplo de entrada | Conocer el formato esperado. |
| Versión seleccionada | Saber qué está utilizando la aplicación. |

El versionado de código, el de datos y el de modelos son responsabilidades relacionadas. Un registro de modelos no reemplaza automáticamente a los otros dos.

### ¿La sustitución debe ser automática?

Puede ser manual o automática según el contexto. Una regla automática podría exigir un mínimo de calidad, una mejora relevante frente al modelo actual, compatibilidad de entradas y condiciones operativas aceptables.

La regla debe definir también cómo manejar empates y cómo volver atrás. Una mejora pequeña en una métrica de un conjunto pequeño no basta para asegurar que la sustitución convenga.

## 4. Casos para discutir en clase

### Caso A: la versión nueva no mejora

La versión 1 tiene accuracy 0.96 y la versión 2 tiene 0.93. Ambas superan el mínimo de 0.90. ¿Debemos usar la versión 2?

**Respuesta esperada:** no por ser más reciente. Ambas pasan la barrera, pero hay que comparar calidad y demás criterios. Podemos mantener la versión 1.

### Caso B: la API está disponible

`/health` responde correctamente, pero los usuarios informan errores en las predicciones. ¿Está resuelto el monitoreo?

**Respuesta esperada:** no. La disponibilidad del servicio y el rendimiento predictivo son dimensiones diferentes.

### Caso C: hay tres clases y cuatro clusters

Un dataset tiene tres clases originales, pero K-Means encuentra cuatro grupos. ¿Es necesariamente un error?

**Respuesta esperada:** no. El agrupamiento no usa esas etiquetas y puede representar otra estructura. Hay que evaluar los grupos y su utilidad; sus números no equivalen a las clases originales.

### Caso D: archivo del modelo sin contexto

Un compañero entrega un archivo llamado `modelo_final` sin datos, métricas ni dependencias. ¿Podemos evaluar bien esa entrega?

**Respuesta esperada:** falta trazabilidad y evidencia. Necesitamos conocer cómo se entrenó, su interfaz y sus resultados antes de decidir su uso.

## 5. Comprobación de comprensión

Pide al estudiante que responda con sus propias palabras:

1. ¿En qué se diferencia entrenar de predecir?
2. ¿Por qué reservamos datos para evaluar?
3. ¿Qué diferencia hay entre parámetro y métrica?
4. ¿Por qué una ejecución puede no crear una versión registrada?
5. ¿Por qué no se debe escalar todo el dataset antes de dividirlo?
6. ¿Qué significa promover y cuándo debe recargarse el servicio?
7. ¿Qué información necesitas para volver a una versión anterior?
8. ¿Qué falta observar después de publicar una API?

Para demostrar los puntos 2 y 3 del curso, el estudiante debe poder explicar el recorrido completo y mostrar evidencia de entrenamiento, evaluación, registro, versionado y reutilización. Estas operaciones permiten demostrar que el modelo se puede recuperar y utilizar después de entrenarlo.
