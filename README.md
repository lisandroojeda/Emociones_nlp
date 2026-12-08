# Clasificación emocional de mensajes breves en español

Trabajo Práctico de Procesamiento del Lenguaje Natural, Maestría en Inteligencia Artificial, Universidad de Palermo. Modalidad A. Lisandro Ojeda Fernández.

El proyecto compara un clasificador por reglas con uno supervisado que usa TF-IDF y regresión logística para predecir una categoría por mensaje breve en español. El chat muestra la categoría como texto y color. Las cinco categorías son amor o afecto, alegría, enojo, tristeza y neutral.

En los mismos 2.080 mensajes de prueba, las reglas obtuvieron **0,605** de F1 macro y el modelo supervisado **0,593**. La comparación se hizo sobre comentarios traducidos de GoEmotions.

## Probar el chat

En la carpeta descomprimida, abrí `resultados/Chat_Emociones.html` en un navegador. Funciona con doble clic, sin servidor, conexión ni instalación. Escribí un mensaje, elegí **Reglas** o **TF-IDF + regresión logística** y presioná **Clasificar**. La burbuja muestra el nombre de la categoría, su color y el método que la produjo.

## Reproducir en Google Colab

1. Descargá el [ZIP de la rama main](https://github.com/lisandroojeda/Emociones_nlp/archive/refs/heads/main.zip).
2. [Abrí el notebook en Colab](https://colab.research.google.com/github/lisandroojeda/Emociones_nlp/blob/main/NLP_Emociones_Colab.ipynb) y ejecutá la primera celda de código. Cuando aparezca el selector, subí el ZIP que descargaste.
3. Ejecutá las celdas restantes en orden. Los tres archivos Parquet vienen en `datos/`. La segunda celda prepara el corpus y valida sus hashes. El entrenamiento corre en CPU y puede tardar unos minutos.
4. Los nuevos archivos se generan en `resultados_notebook/`. Desde el panel **Archivos** de Colab podés descargar el chat y las salidas.

La corrida de referencia usó Python 3.12 y NumPy 2.3.5. La primera celda imprime las versiones activas del entorno.

## Reproducir en tu equipo

Desde la carpeta descomprimida, con Python 3.12.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python evaluar.py --salida resultados_locales
python analisis.py --resultados resultados_locales
```

En Windows, activá el entorno con `.venv\Scripts\activate` en cmd o `.venv\Scripts\Activate.ps1` en PowerShell y ejecutá los últimos tres comandos. Si ya tenés NumPy 2.3.5, podés ejecutar los scripts con ese intérprete. El paquete trae un lector para esta versión de los Parquet y usa PyArrow si está disponible. Trabajar en `resultados_locales` conserva los archivos de referencia de la carpeta `resultados/`.

## Revisar el protocolo y los datos

| Archivo | Contenido |
|---|---|
| `datos/` | Tres Parquet originales de entrenamiento, desarrollo y prueba, más procedencia y licencia. |
| `emociones.py`, `evaluar.py`, `analisis.py` | Filtros, reglas, regresión logística, evaluación, exportación del chat y análisis complementario. |
| `resultados/protocolo_ejecutado.json` | Huellas del corpus y del código, semilla, criterios de selección, recuentos y resultados de desarrollo. |
| `resultados/metricas.json` y `resultados/predicciones_test.csv` | F1 macro, medidas por clase, matrices con cantidades y predicciones conjuntas por ID. |
| `resultados/muestra_auditoria_desarrollo.csv` y `auditoria_cualitativa.csv` | Los 25 pares inglés/español de desarrollo y sus observaciones sobre traducción y etiqueta. Las filas se relacionan por ID. La revisión es cualitativa y asistida por IA. |
| `analisis_de_casos.csv` | Ocho casos de prueba, con las predicciones de ambos métodos y observaciones sobre el método, la traducción o la etiqueta. |
| `resultados/analisis_complementario.json` | Diferencia pareada de F1 macro y análisis por longitud del mensaje. |
| `resultados/ejemplo_extremo_a_extremo.json` | Ejemplos para probar el chat. |

La preparación retuvo 16.573 mensajes de entrenamiento, 2.032 de desarrollo y 2.080 de prueba. Las categorías son amor o afecto, alegría, enojo, tristeza y neutral. Las reglas y los parámetros del clasificador se eligieron en desarrollo. La prueba se usó para el resultado final. Los tres archivos Parquet corresponden a comentarios de Reddit traducidos al español. [Ficha del corpus traducido](https://huggingface.co/datasets/mrm8488/go_emotions-es-mt)

## Experimento con más datos en español

La sección 6 de Colab añade los textos de entrenamiento en español de BRIGHTER que pasan el filtro del trabajo. Para ejecutar solo el experimento, corré la primera celda de código y después la de la sección 6. En tu equipo también podés ejecutarlo con este comando.

```sh
python evaluar_ampliacion.py --out-dir resultados_locales/ampliacion
```

El experimento compara reglas, el modelo original y el modelo ampliado en las mismas particiones. Los CSV de BRIGHTER vienen en `datos/brighter/`. Su prueba es independiente del entrenamiento y contiene tres clases de referencia (alegría, enojo y tristeza). El desarrollo original de GoEmotions permite observar qué pasa con los mensajes neutros de forma exploratoria. En `resultados/ampliacion/` están las matrices de confusión, los soportes y las predicciones por ID. La prueba de GoEmotions y el chat corresponden a la comparación principal.

Las referencias del corpus complementario y su licencia se encuentran en `datos/brighter/FUENTE.md`.
