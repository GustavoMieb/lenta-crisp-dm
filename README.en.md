# Who should get the SMS? Prioritizing a Lenta campaign with CRISP-DM

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.x-1baf7a)](https://lightgbm.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Live dashboard](https://img.shields.io/badge/%F0%9F%93%8A%20Dashboard-live-1baf7a)](https://gustavomieb.github.io/lenta-crisp-dm/)

> With a budget that only reaches 20 % of your customers, who do you text? An end-to-end data science project under
> CRISP-DM: from the business question to the model, and from the model to the decision.

**🇬🇧 English (this page) · [🇲🇽 Versión en español](README.md) · [📊 Live interactive dashboard](https://gustavomieb.github.io/lenta-crisp-dm/) · [📄 Paper (PDF)](articulo.pdf)**

[![Interactive dashboard](resultados/figuras/tablero_demo.gif)](https://gustavomieb.github.io/lenta-crisp-dm/)

<p align="center"><em>Self-contained interactive dashboard — move the budget and watch the reach update live. <a href="https://gustavomieb.github.io/lenta-crisp-dm/">Click to explore it in the browser</a>.</em></p>

Final project for the Data Mining course, BSc in Data Science, IIMAS-UNAM.

Team: Gustavo Mier Basilio, Isaac Monroy Villegas, and Carlo Killiano Ferrera Guardarrama.

## What it is about

Lenta is a Russian supermarket chain. In 2020 it ran the BigTarget hackathon with Microsoft and released the data from an
SMS campaign: 687,029 customers with 193 pre-campaign features (purchases, discounts, visit frequency, and response to
previous messages), plus a column indicating whether the customer visited the store after the campaign.

Our question: if you can only contact 20 % of customers, does a model pick store visitors better than ranking them by
their past SMS-response history?

Results on the held-out test set (103,179 customers never used for training or for any decision):

| Strategy | Visits within the contacted 20 % | Recall@20% |
|---|---:|---:|
| Random selection | 2,272 | 20.0 % |
| SMS-response history | 2,070 | 18.2 % |
| 12-month activity index | 5,468 | 48.1 % |
| Manual recent-activity rule | 6,237 | 54.9 % |
| Logistic regression | 6,408 | 56.4 % |
| **LightGBM** | **6,484** | **57.1 %** |

Ranking by SMS history does worse than random, because 56 % of customers have that history pinned at 1.0. What best
predicts a visit is recent purchase activity. Comparing against the control group, we found the model mostly picks
customers who would have visited anyway (within the prioritized 20 %, 31.4 % of the campaign group visits vs. 30.1 % of
the control group).

The extensions (notebooks 07 and 08) turn this into a business case and tackle the causal question. In budget terms, to
reach half of the visitors the model contacts 16 % of the base vs. 51 % at random (69 % fewer SMS). And when we model the
SMS *effect* (uplift) instead of propensity, ranking by effect triples the incremental lift within the contacted 20 %
(+4.16 pp vs. +1.34 pp). The average effect is small (≈ +0.6–0.8 pp) but survives adjustment for observed confounders
(naive +0.76 → standardized +0.58 → IPW +0.61 pp); since the campaign/control assignment is not a documented experiment,
we treat it as descriptive, not proven causality.

## Results at a glance

| Reach by budget | Qini curve (uplift) | Calibration & gains |
|:---:|:---:|:---:|
| [![Budget](resultados/figuras/negocio_curva_presupuesto.png)](resultados/figuras/negocio_curva_presupuesto.png) | [![Qini](resultados/figuras/uplift_qini.png)](resultados/figuras/uplift_qini.png) | [![Calibration](resultados/figuras/evaluacion_ganancias_calibracion.png)](resultados/figuras/evaluacion_ganancias_calibracion.png) |
| Same reach with 69 % fewer SMS | Ranking by effect concentrates the lift | Scores read as real probabilities |

## How it is organized

Each notebook is a CRISP-DM phase and runs in order:

| Notebook | Phase |
|---|---|
| `notebooks/01_comprension_negocio.ipynb` | Business understanding |
| `notebooks/02_comprension_datos.ipynb` | Data understanding |
| `notebooks/03_preparacion_datos.ipynb` | Data preparation |
| `notebooks/04_modelado.ipynb` | Modeling |
| `notebooks/05_evaluacion.ipynb` | Evaluation |
| `notebooks/06_despliegue.ipynb` | Deployment & conclusions |

Notebooks 01–06 are the full CRISP-DM project. We added two extensions that use the already-frozen model (no retraining,
no re-selection) to add business value:

| Notebook | Extension |
|---|---|
| `notebooks/07_caso_negocio.ipynb` | Business case (budget → visits, SMS savings, ROI), target-customer profile, and enrichment (RFM, product categories, 2D map) |
| `notebooks/08_uplift.ipynb` | Uplift / incrementality: T-learner, S-learner, and class transformation; Qini curve; balance diagnostics and adjustment (standardization, IPW, bootstrap) |

```
funciones.py      shared functions used across notebooks (metrics, preparation, models,
                  cross-validation, business case, and uplift)
data/             the dataset is downloaded here (not committed to GitHub)
docs/             the dashboard version published on GitHub Pages
resultados/
  tablas/         tables produced by the notebooks (includes experimentos.csv)
  figuras/        figures
  modelos/        final LightGBM model and test-set predictions
  oof/            out-of-fold predictions for the selected models
  tablero/        dashboard_lenta.html, a standalone interactive dashboard (opens in the browser)
```

The dashboard `resultados/tablero/dashboard_lenta.html` gathers on a single page the budget curve (with a slider), the
customer profile, the RFM segments, the 2D map, and the uplift summary. No server or connection needed: double-click to
open it, or view it online at **https://gustavomieb.github.io/lenta-crisp-dm/**.

The project paper is in `articulo.tex` (compiled PDF in `articulo.pdf`), two-column and organized by the CRISP-DM phases
plus the two extensions. To rebuild it: `latexmk -pdf articulo.tex` from the repo root (it reads figures from
`resultados/figuras/`). The paper is written in Spanish.

## Techniques used

- **Methodology:** end-to-end CRISP-DM, with the final test set frozen before any supervised analysis.
- **Modeling:** LightGBM and logistic regression, 5-fold cross-validated selection, probability calibration.
- **Evaluation:** Recall@20 %, lift, gains curves, bootstrap confidence intervals, and a robustness check (ablation of recent time windows).
- **Causality / uplift:** T-learner, S-learner, and class transformation; Qini curve and coefficient; balance diagnostics (SMD) and IPW adjustment, with honesty about their limits.
- **Business:** translation to budget, message savings, and break-even; RFM segmentation; interactive dashboard.

## How to run it

You need Python 3.11 or 3.12 and about 8 GB of RAM. On Mac, LightGBM needs OpenMP (`brew install libomp`).

```
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Notebook 02 downloads the dataset (~145 MB) from the address scikit-uplift uses and checks its MD5. Then the notebooks
run in order.

On timing: notebooks 02, 03, 05, and 06 each take under a minute on a recent laptop. The full cross-validation in notebook
04 (8 logistic-regression configs and 10 LightGBM configs, 5 folds each) took **about 2 hours**. That is why notebook 04
has a `CORRER_EXPERIMENTOS` flag: with `False` (the default) it loads the saved results in
`resultados/tablas/experimentos.csv`; with `True` it reruns everything. Notebook 05 has the same flag for the time-window
sensitivity test.

The extensions follow the same idea. Notebook 07 runs in a couple of minutes (it loads the model to score the control
group and compute the business case) and leaves the only slow step, the 2D map projection, behind the `CORRER_TSNE` flag.
Notebook 08 loads the pre-computed uplift scores by default (`resultados/tablas/uplift_eval.parquet`) and does the
evaluation, the `response_sms` adjustment, and the bootstrap live; the `CORRER_UPLIFT`, `CORRER_BALANCE`, and `CORRER_IPW`
flags rerun the steps that retrain models on the whole base.

We started the project on Python 3.11 with scikit-learn 1.2.2, and ran the final version on Python 3.12 with scikit-learn
1.3.2 (1.2.2 does not install on Python 3.12). The split and all metrics come out identical; logistic-regression
probabilities differ by less than 0.0000001.

## Data source

- Dataset documentation: https://www.uplift-modeling.com/en/latest/api/datasets/fetch_lenta.html
- File: https://sklift.s3.eu-west-2.amazonaws.com/lenta_dataset.csv.gz (MD5 `6ab28ff0989ed8b8647f530e2e86452f`)
- BigTarget hackathon announcement: https://habr.com/ru/post/506960

The data has no customer identifier and no dates.

## License

Code under the [MIT](LICENSE) license. The Lenta dataset belongs to its original authors (see *Data source*).
