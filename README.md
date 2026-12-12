# ETP25: triaje de devoluciones y simulación de logística inversa

Código y datos sintéticos para estudiar cómo el registro digital, el triaje con aprendizaje automático y la notificación automatizada podrían cambiar los tiempos de gestión de devoluciones de electrodomésticos.

El proyecto combina dos análisis: un clasificador que asigna un destino a cada devolución (reparación, reacondicionamiento, reventa o reciclaje) y una simulación de eventos discretos que compara el proceso manual (**AS-IS**) con el proceso propuesto (**TO-BE**).

## Instalación y ejecución

Necesitas Python 3 y `pip`. Desde la raíz del repositorio, instala las dependencias y ejecuta los scripts en este orden:

**Linux y macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python 01_dataset_clasificador.py
python 02_simulacion_sed.py
python 03_figuras.py
```

**Windows**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe 01_dataset_clasificador.py
.\.venv\Scripts\python.exe 02_simulacion_sed.py
.\.venv\Scripts\python.exe 03_figuras.py
```

La simulación puede tardar unos minutos. Los scripts guardan sus resultados en `out/` y sobrescriben los archivos generados con el mismo nombre.

## Flujo de trabajo

| Script | Qué hace | Salidas principales |
| --- | --- | --- |
| [`01_dataset_clasificador.py`](01_dataset_clasificador.py) | Genera 6 000 devoluciones sintéticas a partir de reglas de negocio y ruido. Evalúa regresión logística, árbol de decisión y Random Forest. | [Dataset](out/dataset_sintetico_devoluciones.csv), [comparación de modelos](out/tabla_modelos.csv), [resumen del clasificador](out/resumen_clasificador.json) y figura de la matriz de confusión. |
| [`02_simulacion_sed.py`](02_simulacion_sed.py) | Usa la exactitud del clasificador como parámetro de TO-BE. Compara ambos escenarios con 30 réplicas por escenario y analiza la contribución de cada componente y la sensibilidad a la demanda y a la exactitud del clasificador. | [Comparación base](out/comparacion_base.csv), [parámetros](out/parametros_base.json), [ablación](out/ablacion.csv), [sensibilidad a la demanda](out/sens_demanda.csv) y [sensibilidad a la exactitud](out/sens_precision.csv). |
| [`03_figuras.py`](03_figuras.py) | Lee los resultados de la simulación y genera gráficos de ablación y sensibilidad, además de los diagramas del artículo. | Archivos `out/fig_*.png`. |

## Resultados incluidos

En el conjunto de prueba sintético, **Random Forest** obtuvo una exactitud del **88,72 %** y un **F1 macro de 0,813** ([resumen del clasificador](out/resumen_clasificador.json)). La siguiente tabla muestra promedios de la [simulación base](out/comparacion_base.csv):

| Indicador | AS-IS | TO-BE |
| --- | ---: | ---: |
| Tiempo medio de ciclo (días laborables de 8 horas) | 6,83 | 3,11 |
| Percentil 90 del tiempo de ciclo (días laborables) | 8,28 | 4,08 |
| Devoluciones completadas dentro del plazo de 7 días laborables | 57,72 % | 100,00 % |

## Reproducibilidad y alcance

- Los registros y sus etiquetas son sintéticos. Las métricas del clasificador no demuestran su desempeño con devoluciones reales.
- Los resultados de la simulación dependen de los supuestos del escenario base y no representan mejoras observadas en una operación real.
- Los scripts usan semillas fijas. Como `requirements.txt` no fija versiones, pueden aparecer diferencias numéricas al instalar versiones distintas de las dependencias.

## Licencia

El repositorio no incluye una licencia. El acceso público al código y a los datos no implica permiso para reutilizarlos o redistribuirlos.
