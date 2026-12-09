# ¿A quién mandarle el SMS? Priorización de una campaña de Lenta con CRISP-DM

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.x-1baf7a)](https://lightgbm.readthedocs.io/)
[![Licencia](https://img.shields.io/badge/Licencia-MIT-blue.svg)](LICENSE)
[![Tablero en vivo](https://img.shields.io/badge/%F0%9F%93%8A%20Tablero-en%20vivo-1baf7a)](https://gustavomieb.github.io/lenta-crisp-dm/)

> Con un presupuesto que solo alcanza para contactar al 20 % de los clientes, ¿a quién le mandas el SMS? Un proyecto
> completo de ciencia de datos bajo CRISP-DM: de la pregunta de negocio al modelo, y del modelo a la decisión.

**🇲🇽 Español (esta página) · [🇬🇧 English version](README.en.md) · [📊 Tablero interactivo en vivo](https://gustavomieb.github.io/lenta-crisp-dm/) · [📄 Artículo (PDF)](articulo.pdf)**

[![Tablero interactivo](resultados/figuras/tablero_demo.gif)](https://gustavomieb.github.io/lenta-crisp-dm/)

<p align="center"><em>Tablero interactivo autocontenido — mueve el presupuesto y ve el alcance al instante. <a href="https://gustavomieb.github.io/lenta-crisp-dm/">Haz clic para explorarlo en el navegador</a>.</em></p>

Proyecto final de Minería de Datos, Licenciatura en Ciencia de Datos, IIMAS-UNAM.

Equipo: Gustavo Mier Basilio, Isaac Monroy Villegas y Carlo Killiano Ferrera Guardarrama.

## De qué se trata

Lenta es una cadena rusa de supermercados. En 2020 organizó con Microsoft el hackatón BigTarget y publicó los datos de
una campaña de SMS: 687 029 clientes con 193 variables de compras, descuentos, frecuencia de visita y respuesta a
mensajes anteriores, y una columna que indica si el cliente visitó la tienda después de la campaña.

Nos preguntamos lo siguiente: si solo se puede contactar al 20 % de los clientes, ¿un modelo elige mejor a quiénes van
a visitar la tienda que ordenarlos por su historial de respuesta a SMS?

Resultado en la prueba final (103 179 clientes que no se usaron para entrenar ni para elegir nada):

| Estrategia | Visitas dentro del 20 % contactado | Recall@20% |
|---|---:|---:|
| Selección aleatoria | 2 272 | 20.0 % |
| Historial de SMS | 2 070 | 18.2 % |
| Índice de actividad a 12 meses | 5 468 | 48.1 % |
| Regla manual de actividad reciente | 6 237 | 54.9 % |
| Regresión logística | 6 408 | 56.4 % |
| **LightGBM** | **6 484** | **57.1 %** |

Ordenar por historial de SMS rinde peor que el azar, porque el 56 % de los clientes tiene ese historial igual a 1.0.
Lo que mejor predice la visita es la actividad reciente de compra. Al comparar con el grupo de control vimos que el
modelo elige sobre todo a clientes que visitarían de todos modos (en el 20 % priorizado visita el 31.4 % de campaña y
el 30.1 % de control).

Las extensiones (notebooks 07 y 08) traducen eso a negocio y atacan la pregunta causal. En términos de presupuesto, para
alcanzar a la mitad de los visitantes el modelo contacta al 16 % de la base frente al 51 % del azar (69 % menos SMS). Y
cuando modelamos el *efecto* del SMS (uplift) en vez de la propensión, ordenar por efecto triplica el incremental dentro
del 20 % contactado (+4.16 pp frente a +1.34 pp). El efecto promedio es pequeño (≈ +0.6–0.8 pp) pero sobrevive al ajuste
por confusores observados (ingenuo +0.76 → estandarizado +0.58 → IPW +0.61 pp); como la asignación campaña/control no es
un experimento documentado, lo tratamos como descriptivo, no como causalidad probada.

## Resultados en imágenes

| Alcance según el presupuesto | Curva Qini (uplift) | Calibración y ganancias |
|:---:|:---:|:---:|
| [![Presupuesto](resultados/figuras/negocio_curva_presupuesto.png)](resultados/figuras/negocio_curva_presupuesto.png) | [![Qini](resultados/figuras/uplift_qini.png)](resultados/figuras/uplift_qini.png) | [![Calibración](resultados/figuras/evaluacion_ganancias_calibracion.png)](resultados/figuras/evaluacion_ganancias_calibracion.png) |
| Mismo alcance con 69 % menos SMS | Ordenar por efecto concentra el incremento | Las puntuaciones se leen como probabilidades |

## Cómo está organizado

Cada notebook es una fase de CRISP-DM y se corre en orden:

| Notebook | Fase |
|---|---|
| `notebooks/01_comprension_negocio.ipynb` | Comprensión del negocio |
| `notebooks/02_comprension_datos.ipynb` | Comprensión de los datos |
| `notebooks/03_preparacion_datos.ipynb` | Preparación de los datos |
| `notebooks/04_modelado.ipynb` | Modelado |
| `notebooks/05_evaluacion.ipynb` | Evaluación |
| `notebooks/06_despliegue.ipynb` | Despliegue y conclusiones |

Los notebooks 01 a 06 son el proyecto CRISP-DM completo. Añadimos dos extensiones que usan el modelo ya congelado (no
reentrenan ni reeligen nada) para darle más valor de negocio:

| Notebook | Extensión |
|---|---|
| `notebooks/07_caso_negocio.ipynb` | Caso económico (presupuesto → visitas, ahorro de SMS, ROI), perfil del cliente objetivo y enriquecimiento (RFM, categorías de producto, mapa 2D) |
| `notebooks/08_uplift.ipynb` | Uplift / incrementalidad: T-learner, S-learner y transformación de clase, curva Qini, diagnóstico de balance y ajuste (estandarización, IPW, bootstrap) |

```
funciones.py      funciones que usan varios notebooks (métricas, preparación, modelos, validación cruzada,
                  caso de negocio y uplift)
data/             aquí se descarga el dataset (no se sube a GitHub)
docs/             versión del tablero publicada en GitHub Pages
resultados/
  tablas/         tablas que generan los notebooks (incluye experimentos.csv)
  figuras/        gráficas
  modelos/        modelo LightGBM final y predicciones de la prueba
  oof/            predicciones fuera de fold de los modelos elegidos
  tablero/        dashboard_lenta.html, un tablero interactivo autónomo (se abre en el navegador)
```

El tablero `resultados/tablero/dashboard_lenta.html` reúne en una sola página la curva de presupuesto (con un control
deslizante), el perfil del cliente, los segmentos RFM, el mapa 2D y el resumen de uplift. No necesita servidor ni
conexión: se abre con doble clic, o en línea en **https://gustavomieb.github.io/lenta-crisp-dm/**.

El artículo del proyecto está en `articulo.tex` (y su PDF compilado `articulo.pdf`), a dos columnas y organizado por las
fases de CRISP-DM más las dos extensiones. Para recompilarlo: `latexmk -pdf articulo.tex` desde la raíz del repositorio
(toma las figuras de `resultados/figuras/`).

## Qué técnicas usa

- **Metodología:** CRISP-DM de punta a punta, con la prueba final congelada antes del análisis supervisado.
- **Modelado:** LightGBM y regresión logística, selección por validación cruzada de 5 folds, calibración de probabilidades.
- **Evaluación:** Recall@20 %, lift, curvas de ganancias, bootstrap para intervalos de confianza y prueba de robustez (ablación de ventanas recientes).
- **Causalidad / uplift:** T-learner, S-learner y transformación de clase; curva y coeficiente Qini; diagnóstico de balance (SMD) y ajuste por IPW, con honestidad sobre sus límites.
- **Negocio:** traducción a presupuesto, ahorro de mensajes y punto de equilibrio; segmentación RFM; tablero interactivo.

## Cómo correrlo

Necesitas Python 3.11 o 3.12 y unos 8 GB de RAM. En Mac, LightGBM necesita OpenMP (`brew install libomp`).

```
python -m venv .venv
source .venv/bin/activate          # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

El notebook 02 descarga el dataset (unos 145 MB) desde la dirección que usa scikit-uplift y revisa su MD5. Después se
corren los notebooks en orden.

Sobre los tiempos: los notebooks 02, 03, 05 y 06 tardan menos de un minuto cada uno en una laptop reciente. La
validación cruzada completa del notebook 04 (8 configuraciones de regresión logística y 10 de LightGBM, 5 folds cada
una) tardó **alrededor de 2 horas**. Por eso el notebook 04 tiene la variable `CORRER_EXPERIMENTOS`: con `False` (el
valor por defecto) carga los resultados guardados en `resultados/tablas/experimentos.csv`; con `True` repite todo. El
notebook 05 tiene la misma variable para la prueba de sensibilidad de las ventanas de tiempo.

Las extensiones siguen la misma idea. El notebook 07 corre en un par de minutos (carga el modelo para puntuar el control
y calcular el caso de negocio) y deja tras la bandera `CORRER_TSNE` el único paso lento, la proyección 2D del mapa. El
notebook 08 carga por defecto las puntuaciones de uplift ya guardadas (`resultados/tablas/uplift_eval.parquet`) y hace en
vivo la evaluación, el ajuste por `response_sms` y el bootstrap; las banderas `CORRER_UPLIFT`, `CORRER_BALANCE` y
`CORRER_IPW` repiten los pasos que vuelven a entrenar modelos sobre toda la base.

El proyecto lo empezamos con Python 3.11 y scikit-learn 1.2.2, y la versión final la corrimos con Python 3.12 y
scikit-learn 1.3.2 (la 1.2.2 no se instala en Python 3.12). La partición y todas las métricas salen iguales; las
probabilidades de la regresión logística difieren en menos de 0.0000001.

## Fuente de los datos

- Documentación del dataset: https://www.uplift-modeling.com/en/latest/api/datasets/fetch_lenta.html
- Archivo: https://sklift.s3.eu-west-2.amazonaws.com/lenta_dataset.csv.gz (MD5 `6ab28ff0989ed8b8647f530e2e86452f`)
- Anuncio del hackatón BigTarget: https://habr.com/ru/post/506960

Los datos no tienen identificador de cliente ni fechas.

## Licencia

Código bajo licencia [MIT](LICENSE). El dataset Lenta pertenece a sus autores originales (ver *Fuente de los datos*).
