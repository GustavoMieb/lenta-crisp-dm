"""Funciones que usamos en varios notebooks del proyecto Lenta.

Aquí están las métricas de priorización, la preparación de datos, los modelos y la validación cruzada. Las juntamos
en un archivo para no copiar el mismo código en cada notebook: si algo cambia, cambia en todos al mismo tiempo.
Lo que solo se usa en un notebook está escrito directamente en ese notebook.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

# ------------------------------------------------------------------------------------------------------------
# Rutas y parámetros del estudio
# ------------------------------------------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent
DATOS = RAIZ / "data"
ARCHIVO_CRUDO = DATOS / "lenta_dataset.csv.gz"
PARQUET = DATOS / "lenta_float32.parquet"
PARTICIONES = DATOS / "particiones.csv"
HASH_PERFIL = DATOS / "hash_perfil.parquet"
RESULTADOS = RAIZ / "resultados"
TABLAS = RESULTADOS / "tablas"
FIGURAS = RESULTADOS / "figuras"
MODELOS = RESULTADOS / "modelos"
OOF = RESULTADOS / "oof"
DICCIONARIO = TABLAS / "diccionario_datos.csv"

URL_DATOS = "https://sklift.s3.eu-west-2.amazonaws.com/lenta_dataset.csv.gz"
MD5_OFICIAL = "6ab28ff0989ed8b8647f530e2e86452f"  # el que valida sklift.datasets.fetch_lenta (versión 0.5.1)

SEMILLA = 20241113            # misma semilla para partición, folds, desempates, bootstrap y modelos
CAPACIDAD = 0.20              # capacidad principal: contactar al 20 % de los registros
CAPACIDADES = [0.05, 0.10, 0.20, 0.30, 0.50]
N_FOLDS = 5
N_BOOTSTRAP = 1000
COLUMNAS_NO_PREDICTORAS = ("idRegistro", "group", "response_att", "fold")

for carpeta in (TABLAS, FIGURAS, MODELOS, OOF):
    carpeta.mkdir(parents=True, exist_ok=True)


def cargarDatos(columnas: list[str] | None = None, filtros=None) -> pd.DataFrame:
    """Lee la copia Parquet en float32 (el CSV completo en float64 no cabe cómodo en 8 GB de RAM)."""
    df = pd.read_parquet(PARQUET, columns=columnas, filters=filtros)
    for c in ("gender", "group"):
        if c in df.columns:
            df[c] = df[c].astype("category")
    return df


def columnasPredictoras(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in COLUMNAS_NO_PREDICTORAS]


def hashSecuencia(valores) -> str:
    """SHA-256 de una secuencia de enteros; sirve para comprobar que la partición no cambió."""
    return hashlib.sha256(np.asarray(valores, dtype=np.int64).tobytes()).hexdigest()


def cargarDesarrollo(columnas: list[str] | None = None) -> pd.DataFrame:
    """Registros de desarrollo (80 % del grupo de campaña) con su número de fold."""
    particiones = pd.read_csv(PARTICIONES)
    df = cargarDatos(columnas)
    return df.merge(particiones.loc[particiones.particion == "desarrollo", ["idRegistro", "fold"]], on="idRegistro")


# ------------------------------------------------------------------------------------------------------------
# Métricas de priorización
#   k = floor(capacidad * n), mínimo 1. Orden por puntuación descendente; los empates se rompen con una
#   permutación aleatoria con semilla fija (no depende de la respuesta) y los nulos van al final.
# ------------------------------------------------------------------------------------------------------------
def calcularK(n: int, capacidad: float) -> int:
    if not 0 < capacidad <= 1:
        raise ValueError("capacidad debe estar en (0, 1]")
    return int(min(n, max(1, math.floor(capacidad * n))))


def ordenarPorPuntuacion(puntuaciones, semilla: int = SEMILLA, nulosAlFinal: bool = True) -> np.ndarray:
    p = np.asarray(puntuaciones, dtype=np.float64)
    p = np.where(np.isnan(p), -np.inf if nulosAlFinal else 0.0, p)
    desempate = np.random.default_rng(semilla).permutation(len(p))
    return np.lexsort((desempate, -p))  # primero -p (mayor puntuación primero), luego el desempate


def seleccionarTopK(puntuaciones, capacidad: float = CAPACIDAD, semilla: int = SEMILLA, nulosAlFinal: bool = True) -> np.ndarray:
    orden = ordenarPorPuntuacion(puntuaciones, semilla, nulosAlFinal)
    mascara = np.zeros(len(orden), dtype=bool)
    mascara[orden[:calcularK(len(orden), capacidad)]] = True
    return mascara


def rangoDePuntuacion(puntuaciones, semilla: int = SEMILLA) -> np.ndarray:
    orden = ordenarPorPuntuacion(puntuaciones, semilla)
    rango = np.empty(len(orden), dtype=np.int64)
    rango[orden] = np.arange(1, len(orden) + 1)
    return rango


def metricasEnK(y, puntuaciones, capacidad: float = CAPACIDAD, semilla: int = SEMILLA, nulosAlFinal: bool = True) -> dict:
    """Recall@k, Precision@k y Lift@k."""
    y = np.asarray(y).astype(np.int64)
    n, positivosTotales = len(y), int(y.sum())
    mascara = seleccionarTopK(puntuaciones, capacidad, semilla, nulosAlFinal)
    k, positivosSeleccionados = int(mascara.sum()), int(y[mascara].sum())
    prevalencia = positivosTotales / n
    precision = positivosSeleccionados / k
    return {"capacidad": capacidad, "n": n, "k": k, "positivosTotales": positivosTotales,
            "positivosSeleccionados": positivosSeleccionados, "prevalencia": prevalencia,
            "recallK": positivosSeleccionados / positivosTotales if positivosTotales else float("nan"),
            "precisionK": precision, "liftK": precision / prevalencia if prevalencia else float("nan")}


def recallEsperadoConEmpates(y, puntuaciones, capacidad: float = CAPACIDAD, nulosAlFinal: bool = True) -> float:
    """Recall@k esperado si los empates se rompieran al azar (no depende de la semilla).

    Los bloques de empate que caben completos cuentan todos sus positivos; el bloque que cruza la frontera aporta
    la fracción proporcional a los lugares que le quedan.
    """
    y = np.asarray(y).astype(np.float64)
    p = np.asarray(puntuaciones, dtype=np.float64)
    p = np.where(np.isnan(p), -np.inf if nulosAlFinal else 0.0, p)
    k = calcularK(len(y), capacidad)
    _, inversa = np.unique(-p, return_inverse=True)
    tamanos, positivos = np.bincount(inversa), np.bincount(inversa, weights=y)
    acumulado, esperado = 0, 0.0
    for tam, pos in zip(tamanos, positivos):
        if acumulado + tam <= k:
            esperado += pos
        else:
            esperado += pos * (k - acumulado) / tam
            break
        acumulado += tam
        if acumulado >= k:
            break
    return float(esperado / y.sum())


def metricasGlobales(y, probabilidades) -> dict:
    """Average Precision (definición de scikit-learn), ROC AUC y Brier."""
    y = np.asarray(y).astype(np.int64)
    p = np.asarray(probabilidades, dtype=np.float64)
    salida = {"averagePrecision": float(average_precision_score(y, p)), "rocAuc": float(roc_auc_score(y, p))}
    salida["brier"] = float(brier_score_loss(y, p)) if (p.min() >= 0 and p.max() <= 1) else float("nan")
    return salida


def resumenEstrategia(y, puntuaciones, capacidad: float = CAPACIDAD, semilla: int = SEMILLA, esProbabilidad: bool = True) -> dict:
    salida = metricasEnK(y, puntuaciones, capacidad, semilla)
    p = np.asarray(puntuaciones, dtype=np.float64)
    if np.isnan(p).any():
        # para AP y AUC los nulos también van al final
        p = np.where(np.isnan(p), np.nanmin(p) - 1.0, p)
        esProbabilidad = False
    globales = metricasGlobales(y, p)
    if not esProbabilidad:
        globales["brier"] = float("nan")
    salida.update(globales)
    return salida


def _recallConPesos(yOrdenado: np.ndarray, pesosOrdenados: np.ndarray, capacidad: float) -> float:
    """Recall@k de una muestra bootstrap representada con pesos (cuántas veces salió cada registro)."""
    k = calcularK(int(pesosOrdenados.sum()), capacidad)
    acumulado = np.cumsum(pesosOrdenados)
    frontera = int(np.searchsorted(acumulado, k, side="left"))
    positivos = float((yOrdenado[:frontera] * pesosOrdenados[:frontera]).sum())
    lugaresRestantes = k - (acumulado[frontera - 1] if frontera > 0 else 0)
    if frontera < len(acumulado) and lugaresRestantes > 0:
        positivos += float(yOrdenado[frontera]) * lugaresRestantes
    return positivos / float((yOrdenado * pesosOrdenados).sum())


def bootstrapPareado(y, puntuacionesA, puntuacionesB, capacidad: float = CAPACIDAD, nReplicas: int = N_BOOTSTRAP,
                     semilla: int = SEMILLA, nivel: float = 0.95) -> dict:
    """IC percentil de Recall@k(A) - Recall@k(B) remuestreando los mismos registros para A y B."""
    y = np.asarray(y).astype(np.float64)
    ordenA, ordenB = ordenarPorPuntuacion(puntuacionesA), ordenarPorPuntuacion(puntuacionesB)
    rng = np.random.default_rng(semilla)
    difs = np.empty(nReplicas)
    for r in range(nReplicas):
        pesos = np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y))
        difs[r] = _recallConPesos(y[ordenA], pesos[ordenA], capacidad) - _recallConPesos(y[ordenB], pesos[ordenB], capacidad)
    alfa = (1 - nivel) / 2
    return {"diferenciaObservada": metricasEnK(y, puntuacionesA, capacidad)["recallK"] - metricasEnK(y, puntuacionesB, capacidad)["recallK"],
            "icInferior": float(np.quantile(difs, alfa)), "icSuperior": float(np.quantile(difs, 1 - alfa)),
            "fraccionReplicasAMayor": float((difs > 0).mean())}


# ------------------------------------------------------------------------------------------------------------
# Preparación de datos
# ------------------------------------------------------------------------------------------------------------
CATEGORIAS_GENERO = ("Ж", "М", "Не определен")


def cargarBloquesVariables(rutaDiccionario: Path = DICCIONARIO) -> dict[str, list[str]]:
    """Bloques de variables definidos por su significado comercial (no por su relación con la respuesta)."""
    dic = pd.read_csv(rutaDiccionario)
    admisibles = dic[dic["esPredictorAdmisible"]]
    porBloque = admisibles.groupby("bloque")["columna"].apply(list).to_dict()
    comunicaciones = sorted(porBloque.get("comunicaciones", []))
    comprasPromociones = comunicaciones + sorted(porBloque.get("compras", [])) + sorted(porBloque.get("promociones", []))
    completo = sorted(admisibles["columna"].tolist())
    # Para la prueba de sensibilidad a las ventanas cortas: solo ventanas largas y variables sin ventana
    ventana = admisibles["ventana"].fillna("")
    sinVentana = admisibles[(ventana == "") & admisibles["bloque"].isin(["demografia", "comunicaciones"])]["columna"].tolist()
    ventanas12m = sorted(sinVentana + admisibles[ventana == "12 meses"]["columna"].tolist())
    ventanas6y12m = sorted(sinVentana + admisibles[ventana.isin(["6 meses", "12 meses"])]["columna"].tolist())
    return {"comunicaciones": comunicaciones, "comprasPromociones": comprasPromociones, "completo": completo,
            "ventanas12m": ventanas12m, "ventanas6y12m": ventanas6y12m}


def columnasParaLog(rutaDiccionario: Path = DICCIONARIO) -> list[str]:
    """Conteos e importes no negativos, a los que la logística les aplica log1p."""
    dic = pd.read_csv(rutaDiccionario)
    unidad = dic["unidad"].fillna("")
    return sorted(dic.loc[dic["esPredictorAdmisible"] & (unidad.str.startswith("conteo") | unidad.str.startswith("importe")), "columna"])


def agregarConteoNulos(X: pd.DataFrame, columnas: list[str]) -> pd.DataFrame:
    """Columnas del bloque más `conteoNulos`, el número de predictores faltantes del registro."""
    salida = X[columnas].copy(deep=False)
    salida["conteoNulos"] = X[columnas].isna().sum(axis=1).astype(np.float32)
    return salida


class PreparadorLogistica:
    """log1p opcional, mediana, un indicador de faltante por bloque de columnas con la misma máscara de nulos,
    dummies de género y estandarización. Todo se aprende con `fit` (solo el entrenamiento de cada fold)."""

    def __init__(self, usarIndicadores: bool = True, columnasLog: list[str] | None = None, minimoFraccionNulos: float = 0.001):
        self.usarIndicadores = usarIndicadores
        self.columnasLog = list(columnasLog or [])
        self.minimoFraccionNulos = minimoFraccionNulos

    def fit(self, X: pd.DataFrame):
        self.columnasNumericas_ = [c for c in X.columns if c != "gender"]
        self.indicesLog_ = [j for j, c in enumerate(self.columnasNumericas_) if c in set(self.columnasLog)]
        self.tieneGenero_ = "gender" in X.columns
        numerico = self._numerico(X)
        self.medianas_ = np.nanmedian(numerico, axis=0).astype(np.float32)
        self.medianas_[np.isnan(self.medianas_)] = 0.0
        self.bloquesIndicador_ = []
        if self.usarIndicadores:
            grupos: dict[str, list[str]] = {}
            for j, c in enumerate(self.columnasNumericas_):
                mascara = np.isnan(numerico[:, j])
                nNulos = int(mascara.sum())
                if nNulos / len(X) >= self.minimoFraccionNulos and nNulos < len(X):
                    clave = hashlib.blake2b(np.packbits(mascara).tobytes(), digest_size=8).hexdigest()
                    grupos.setdefault(clave, []).append(c)
            self.bloquesIndicador_ = [(cols[0], cols) for cols in grupos.values()]
        self.indicesIndicador_ = [self.columnasNumericas_.index(rep) for rep, _ in self.bloquesIndicador_]
        self.nombresSalida_ = list(self.columnasNumericas_)
        if self.tieneGenero_:
            self.nombresSalida_ += [f"gender_{g}" for g in CATEGORIAS_GENERO]
        self.nombresSalida_ += [f"falta_{rep}" for rep, _ in self.bloquesIndicador_]
        matriz = self._ensamblar(X, numerico)
        self.media_ = matriz.mean(axis=0, dtype=np.float64).astype(np.float32)
        desv = matriz.std(axis=0, dtype=np.float64).astype(np.float32)
        desv[desv == 0] = 1.0
        self.desv_ = desv
        return self

    def _numerico(self, X: pd.DataFrame) -> np.ndarray:
        numerico = X[self.columnasNumericas_].to_numpy(dtype=np.float32, copy=True)
        if self.indicesLog_:
            sub = numerico[:, self.indicesLog_]
            np.log1p(np.maximum(sub, 0), out=sub)
            numerico[:, self.indicesLog_] = sub
        return numerico

    def _ensamblar(self, X: pd.DataFrame, numerico: np.ndarray) -> np.ndarray:
        indicadores = np.isnan(numerico[:, self.indicesIndicador_]).astype(np.float32) if self.indicesIndicador_ else None
        for j in range(numerico.shape[1]):
            col = numerico[:, j]
            nan = np.isnan(col)
            if nan.any():
                col[nan] = self.medianas_[j]
        partes = [numerico]
        if self.tieneGenero_:
            g = X["gender"].astype("string")
            partes.append(np.stack([(g == cat).fillna(False).to_numpy() for cat in CATEGORIAS_GENERO], axis=1).astype(np.float32))
        if indicadores is not None:
            partes.append(indicadores)
        return np.concatenate(partes, axis=1) if len(partes) > 1 else partes[0]

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        matriz = self._ensamblar(X, self._numerico(X))
        matriz -= self.media_
        matriz /= self.desv_
        return matriz

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)


def prepararParaLgbm(X: pd.DataFrame) -> pd.DataFrame:
    """LightGBM recibe los NaN tal cual y `gender` como categoría."""
    salida = X.copy(deep=False)
    if "gender" in salida.columns:
        salida["gender"] = pd.Categorical(salida["gender"].astype("string"), categories=list(CATEGORIAS_GENERO))
    return salida


# ------------------------------------------------------------------------------------------------------------
# Reglas de referencia (no aprenden nada, solo ordenan)
# ------------------------------------------------------------------------------------------------------------
def puntuacionSms(X: pd.DataFrame) -> np.ndarray:
    """Historial de respuesta a SMS; los nulos (sin historial) se mandan al final en las métricas."""
    return X["response_sms"].to_numpy(dtype=np.float64)


def puntuacionActividad12m(X: pd.DataFrame) -> np.ndarray:
    """Índice de actividad a 12 meses: suma de los conteos de tickets por grupo de producto.
    Un ticket puede contar en varios grupos, así que no es un número de compras."""
    cols = [c for c in X.columns if c.startswith("cheque_count_12m_")]
    return X[cols].sum(axis=1, min_count=1).to_numpy(dtype=np.float64)


def puntuacionTickets3m(X: pd.DataFrame) -> np.ndarray:
    """Regla manual R1: índice de actividad a 3 meses (nulos = 0)."""
    cols = [c for c in X.columns if c.startswith("cheque_count_3m_")]
    return X[cols].sum(axis=1, min_count=0).to_numpy(dtype=np.float64)


def puntuacionActividadReciente(X: pd.DataFrame) -> np.ndarray:
    """Regla manual R2, en orden lexicográfico: variabilidad positiva de días entre visitas a 15 días, luego a 1 mes,
    luego índice de actividad a 3 meses y al final a 12 meses. Las bases grandes hacen que cada clave domine a la
    siguiente."""
    visitas15 = (X["k_var_days_between_visits_15d"].fillna(0) > 0).to_numpy(dtype=np.int8)
    visitas1m = (X["k_var_days_between_visits_1m"].fillna(0) > 0).to_numpy(dtype=np.int8)
    t12 = np.nan_to_num(puntuacionActividad12m(X), nan=0.0)
    return visitas15 * 1e12 + visitas1m * 1e11 + puntuacionTickets3m(X) * 1e6 + t12


REFERENCIAS = {"referenciaSms": puntuacionSms, "referenciaActividad12m": puntuacionActividad12m,
               "referenciaTickets3m": puntuacionTickets3m, "referenciaActividadReciente": puntuacionActividadReciente}

# ------------------------------------------------------------------------------------------------------------
# Modelos y configuraciones (presupuesto fijado antes de ver resultados: máximo 12 por familia)
# ------------------------------------------------------------------------------------------------------------
CONFIGS_LOGISTICA = {
    "lr01": {"C": 1.0, "indicadores": True, "log1p": True, "class_weight": None},
    "lr02": {"C": 0.1, "indicadores": True, "log1p": True, "class_weight": None},
    "lr03": {"C": 0.01, "indicadores": True, "log1p": True, "class_weight": None},
    "lr04": {"C": 0.001, "indicadores": True, "log1p": True, "class_weight": None},
    "lr05": {"C": 0.1, "indicadores": False, "log1p": True, "class_weight": None},
    "lr06": {"C": 0.1, "indicadores": True, "log1p": False, "class_weight": None},
    "lr07": {"C": 0.01, "indicadores": True, "log1p": False, "class_weight": None},
    "lr08": {"C": 0.1, "indicadores": True, "log1p": True, "class_weight": "balanced"},
}
BASE_LGBM = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 100,
             "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 0.0,
             "verbosity": -1, "num_threads": 10, "max_bin": 255}
CONFIGS_LGBM = {
    "gb01": {}, "gb02": {"num_leaves": 63}, "gb03": {"num_leaves": 15},
    "gb04": {"num_leaves": 127, "min_child_samples": 200}, "gb05": {"learning_rate": 0.02},
    "gb06": {"feature_fraction": 0.5}, "gb07": {"lambda_l2": 10.0}, "gb08": {"min_child_samples": 500},
    "gb09": {"num_leaves": 63, "learning_rate": 0.03, "feature_fraction": 0.6, "lambda_l2": 5.0},
    "gb10": {"is_unbalance": True},
}


def parametrosLgbm(config: dict, semilla: int = SEMILLA) -> dict:
    return {**BASE_LGBM, **config, "seed": semilla}


def ajustarLogistica(Xtr: pd.DataFrame, ytr: np.ndarray, config: dict, columnasLog: list[str]):
    t0 = time.time()
    prep = PreparadorLogistica(usarIndicadores=config["indicadores"], columnasLog=columnasLog if config["log1p"] else [])
    Ztr = prep.fit_transform(Xtr)
    modelo = LogisticRegression(C=config["C"], class_weight=config["class_weight"], solver="lbfgs", max_iter=500, tol=1e-4, random_state=SEMILLA)
    modelo.fit(Ztr, ytr)
    info = {"segundosAjuste": time.time() - t0, "nFeatures": Ztr.shape[1], "iteraciones": int(modelo.n_iter_[0]),
            "convergio": bool(modelo.n_iter_[0] < 500)}
    return prep, modelo, info


def puntuarLogistica(prep, modelo, X: pd.DataFrame) -> np.ndarray:
    return modelo.predict_proba(prep.transform(X))[:, 1]


def ajustarLgbm(Xtr: pd.DataFrame, ytr: np.ndarray, config: dict):
    """Early stopping con un 10 % estratificado del propio entrenamiento (nunca con el fold de validación)."""
    t0 = time.time()
    idxAj, idxEs = train_test_split(np.arange(len(ytr)), test_size=0.10, stratify=ytr, random_state=SEMILLA)
    Xl = prepararParaLgbm(Xtr)
    dAj = lgb.Dataset(Xl.iloc[idxAj], label=ytr[idxAj], free_raw_data=True)
    dEs = lgb.Dataset(Xl.iloc[idxEs], label=ytr[idxEs], reference=dAj, free_raw_data=True)
    params = {**parametrosLgbm(config), "metric": "average_precision"}
    booster = lgb.train(params, dAj, num_boost_round=3000, valid_sets=[dEs], valid_names=["es"],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
    info = {"segundosAjuste": time.time() - t0, "nArboles": int(booster.best_iteration),
            "apEarlyStopping": float(booster.best_score["es"]["average_precision"]), "nFeatures": Xl.shape[1]}
    return booster, info


def puntuarLgbm(booster, X: pd.DataFrame) -> np.ndarray:
    return booster.predict(prepararParaLgbm(X), num_iteration=booster.best_iteration)


def reentrenarLgbm(X: pd.DataFrame, y: np.ndarray, config: dict, nArboles: int):
    """Modelo final: número de árboles fijado en desarrollo y todo el conjunto de desarrollo."""
    return lgb.train(parametrosLgbm(config), lgb.Dataset(prepararParaLgbm(X), label=y), num_boost_round=nArboles)


def seleccionar(experimentos: pd.DataFrame, estrategia: str, tolerancia: float = 0.002) -> tuple[str, pd.DataFrame]:
    """Regla de selección fijada antes de ver resultados: mayor Recall@20 % medio; si otra configuración está a menos
    de 0.002, gana la más simple (logística: menor C; LightGBM: menos hojas y más regularización)."""
    t = experimentos[(experimentos.estrategia == estrategia) & (experimentos.bloque == "completo")]
    resumen = (t.groupby("config").agg(recallMedio=("recallK", "mean"), recallDesv=("recallK", "std"), folds=("fold", "count"))
               .sort_values("recallMedio", ascending=False))
    resumen = resumen[resumen.folds == N_FOLDS]
    candidatas = resumen[resumen.recallMedio >= resumen.recallMedio.iloc[0] - tolerancia].index
    if estrategia == "logistica":
        mejor = sorted(candidatas, key=lambda c: (CONFIGS_LOGISTICA[c]["C"], CONFIGS_LOGISTICA[c]["indicadores"]))[0]
    else:
        mejor = sorted(candidatas, key=lambda c: (parametrosLgbm(CONFIGS_LGBM[c])["num_leaves"], -parametrosLgbm(CONFIGS_LGBM[c])["lambda_l2"]))[0]
    return mejor, resumen


def validacionCruzada(dev: pd.DataFrame, estrategia: str, columnas: list[str], bloque: str = "completo",
                      config: str = "regla", columnasLog: list[str] | None = None, verbose: bool = True):
    """Validación cruzada de 5 folds en desarrollo, con los mismos folds para todas las estrategias.

    Devuelve una tabla con una fila por fold y las predicciones fuera de fold (OOF)."""
    y, folds = dev["response_att"].to_numpy(), dev["fold"].to_numpy()
    oof = np.full(len(dev), np.nan)
    filas = []
    for f in range(N_FOLDS):
        t0 = time.time()
        tr, va = folds != f, folds == f
        info, parametros = {}, {}
        if estrategia == "aleatoria":
            punt = np.random.default_rng(SEMILLA + f).random(int(va.sum()))
        elif estrategia in REFERENCIAS:
            punt = REFERENCIAS[estrategia](dev.loc[va, columnas])
        else:
            Xtr, Xva = agregarConteoNulos(dev.loc[tr], columnas), agregarConteoNulos(dev.loc[va], columnas)
            if estrategia == "logistica":
                parametros = CONFIGS_LOGISTICA[config]
                prep, modelo, info = ajustarLogistica(Xtr, y[tr], parametros, columnasLog)
                punt = puntuarLogistica(prep, modelo, Xva)
            else:
                parametros = CONFIGS_LGBM[config]
                booster, info = ajustarLgbm(Xtr, y[tr], parametros)
                punt = puntuarLgbm(booster, Xva)
            del Xtr, Xva
        oof[va] = punt
        r = resumenEstrategia(y[va], punt, esProbabilidad=estrategia in ("logistica", "lightgbm"))
        for c in CAPACIDADES:
            r[f"recall@{int(c * 100)}"] = metricasEnK(y[va], punt, c)["recallK"]
        if estrategia == "referenciaSms":
            r["recallEsperadoEmpates"] = recallEsperadoConEmpates(y[va], punt)
            r["recallNulosComoCero"] = metricasEnK(y[va], punt, nulosAlFinal=False)["recallK"]
        r.update({"estrategia": estrategia, "bloque": bloque, "config": config, "fold": f,
                  "parametros": json.dumps(parametros), "segundosFold": time.time() - t0, **info})
        filas.append(r)
        if verbose:
            print(f"  {estrategia}/{bloque}/{config} fold {f}: recall@20 = {r['recallK']:.4f} ({r['segundosFold']:.0f} s)")
    oofTabla = pd.DataFrame({"idRegistro": dev["idRegistro"].to_numpy(), "fold": folds, "y": y, "puntuacion": oof})
    return pd.DataFrame(filas), oofTabla


# ------------------------------------------------------------------------------------------------------------
# Gráficas
# ------------------------------------------------------------------------------------------------------------
COLORES = {"aleatoria": "#8a8984", "referenciaSms": "#eb6834", "referenciaActividad12m": "#eda100",
           "referenciaManual": "#6250d6", "logistica": "#2a78d6", "lightgbm": "#1baf7a", "control": "#6250d6",
           "neutro": "#52514e"}
ETIQUETAS = {"aleatoria": "Selección aleatoria", "referenciaSms": "Referencia: historial SMS",
             "referenciaActividad12m": "Referencia: actividad 12 m", "referenciaManual": "Regla manual: actividad reciente",
             "logistica": "Regresión logística", "lightgbm": "LightGBM"}


def configurarEstilo() -> None:
    mpl.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "axes.edgecolor": "#c3c2b7", "axes.grid": True,
                         "grid.color": "#e6e5df", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.titlelocation": "left",
                         "legend.frameon": False, "lines.linewidth": 2})


def guardarFigura(fig, nombre: str) -> Path:
    ruta = FIGURAS / f"{nombre}.png"
    fig.savefig(ruta, bbox_inches="tight")
    return ruta


def barrasTasa(tabla: pd.DataFrame, columnaCategoria: str, titulo: str, tasaBase: float, color: str = COLORES["logistica"], nombreArchivo: str | None = None):
    """Barras horizontales con la tasa de visita por categoría, el n de cada barra y la tasa base."""
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(tabla) + 1.6))
    etiquetas = [f"{c}  (n={int(n):,})" for c, n in zip(tabla[columnaCategoria], tabla["registros"])]
    ax.barh(etiquetas, 100 * tabla["tasa"], color=color, height=0.62)
    for i, v in enumerate(tabla["tasa"]):
        ax.text(100 * v + 0.15, i, f"{100 * v:.1f} %", va="center", fontsize=8.5, color=COLORES["neutro"])
    ax.axvline(100 * tasaBase, color=COLORES["neutro"], linestyle="--", linewidth=1, label=f"Tasa base: {100 * tasaBase:.1f} %")
    ax.legend(loc="lower right")
    ax.invert_yaxis()
    ax.set_xlabel("Registros con visita (%)")
    ax.set_title(titulo)
    ax.grid(axis="y", visible=False)
    if nombreArchivo:
        guardarFigura(fig, nombreArchivo)
    return fig, ax


# ============================================================================================================
# Extensiones (notebooks 07 y 08): caso de negocio, enriquecimiento del cliente y uplift
#   Todo se apoya en las métricas y la preparación de arriba, y en el modelo final ya congelado (no se reentrena
#   ni se reelige nada). Separamos estas funciones para no repetir código entre los dos notebooks de extensión.
# ============================================================================================================
MODELO_FINAL = MODELOS / "modelo_lightgbm_final.txt"
PREDICCIONES_PRUEBA = MODELOS / "predicciones_prueba.parquet"

# Colores de los segmentos RFM (notebook 07) y de los métodos de uplift (notebook 08).
PALETA_SEGMENTOS = {"Campeones": "#1baf7a", "Leales": "#2a78d6", "Prometedores": "#17b3c4",
                    "En riesgo": "#eda100", "Hibernando": "#8a8984", "Ocasionales": "#b0778f"}
ORDEN_SEGMENTOS = ["Campeones", "Leales", "Prometedores", "En riesgo", "Ocasionales", "Hibernando"]


def ic95Diferencia(p1: float, n1: int, p0: float, n0: int) -> tuple[float, float]:
    """Intervalo de Wald al 95 % para la diferencia de dos proporciones p1 - p0."""
    ee = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    d = p1 - p0
    return d - 1.96 * ee, d + 1.96 * ee


# ------------------------------------------------------------------------------------------------------------
# Caso de negocio (notebook 07)
# ------------------------------------------------------------------------------------------------------------
def puntuarControl(columnas: list[str]) -> pd.DataFrame:
    """Puntúa el grupo de control con el modelo final, con la misma preparación que la prueba (notebook 05).

    El control nunca entró al entrenamiento ni a la selección; se puntúa solo para describir la tasa de visita
    sin contacto y comparar campaña contra control dentro de los tramos que prioriza el modelo."""
    necesarias = list(dict.fromkeys(list(columnas) + ["idRegistro", "response_att", "group"]))
    df = cargarDatos(necesarias)
    control = df[df["group"] == "control"].copy()
    booster = lgb.Booster(model_file=str(MODELO_FINAL))
    punt = booster.predict(prepararParaLgbm(agregarConteoNulos(control, columnas)))
    return pd.DataFrame({"idRegistro": control["idRegistro"].to_numpy(),
                         "response_att": control["response_att"].to_numpy(dtype=np.int64),
                         "lightgbm": punt})


def curvaPresupuesto(pred: pd.DataFrame, estrategias: dict[str, str]) -> pd.DataFrame:
    """Para una malla fina de presupuestos (1..100 %), visitantes alcanzados y recall de cada estrategia."""
    y = pred["response_att"].to_numpy()
    n, totalVisitas = len(y), int(pred["response_att"].sum())
    capacidades = np.round(np.arange(0.01, 1.0001, 0.01), 2)
    filas = []
    for etiqueta, columna in estrategias.items():
        yOrden = y[ordenarPorPuntuacion(pred[columna].to_numpy())]
        acum = np.cumsum(yOrden)
        for cap in capacidades:
            k = calcularK(n, cap)
            visitas = int(acum[k - 1])
            filas.append({"estrategia": etiqueta, "capacidad": cap, "contactos": k,
                          "visitantesAlcanzados": visitas, "recall": visitas / totalVisitas,
                          "precision": visitas / k})
    return pd.DataFrame(filas)


def presupuestoParaRecall(curva: pd.DataFrame, estrategia: str, objetivoRecall: float) -> float:
    """Menor capacidad a la que la estrategia alcanza (o supera) el recall objetivo."""
    sub = curva[(curva.estrategia == estrategia) & (curva.recall >= objetivoRecall)]
    return float(sub.capacidad.min()) if len(sub) else float("nan")


def tablaEficiencia(curva: pd.DataFrame, pred: pd.DataFrame,
                    puntos=(0.05, 0.10, 0.15, 0.20, 0.30, 0.50)) -> pd.DataFrame:
    """Comparación modelo vs azar vs regla SMS en los presupuestos de interés."""
    n = len(pred)
    filas = []
    for cap in puntos:
        fila = {"capacidad": cap, "contactos": calcularK(n, cap)}
        for etq in ["lightgbm", "aleatoria", "referenciaSms"]:
            r = curva[(curva.estrategia == etq) & (curva.capacidad == round(cap, 2))].iloc[0]
            fila[f"visitantes_{etq}"] = int(r.visitantesAlcanzados)
            fila[f"recall_{etq}"] = float(r.recall)
        fila["liftVsAzar"] = fila["recall_lightgbm"] / cap
        fila["visitantesExtraVsAzar"] = fila["visitantes_lightgbm"] - fila["visitantes_aleatoria"]
        filas.append(fila)
    return pd.DataFrame(filas)


def tablaSmsAhorrados(curva: pd.DataFrame, n: int, objetivos=(0.25, 0.50, 0.75)) -> pd.DataFrame:
    """Para alcanzar a X % de los visitantes, cuántos contactos necesita cada estrategia y cuántos SMS ahorra el modelo."""
    filas = []
    for objetivo in objetivos:
        capModelo = presupuestoParaRecall(curva, "lightgbm", objetivo)
        capAzar = presupuestoParaRecall(curva, "aleatoria", objetivo)
        kModelo = calcularK(n, capModelo) if capModelo == capModelo else float("nan")
        kAzar = calcularK(n, capAzar) if capAzar == capAzar else float("nan")
        filas.append({"objetivoRecall": objetivo, "capacidadModelo": capModelo, "contactosModelo": kModelo,
                      "capacidadAzar": capAzar, "contactosAzar": kAzar,
                      "capacidadReglaSms": presupuestoParaRecall(curva, "referenciaSms", objetivo),
                      "ahorroContactosVsAzar": kAzar - kModelo,
                      "reduccionPorcentualVsAzar": 1 - kModelo / kAzar if kAzar == kAzar else float("nan")})
    return pd.DataFrame(filas)


def analisisIncremental(pred: pd.DataFrame, control: pd.DataFrame, capacidad: float = CAPACIDAD) -> dict:
    """Diferencia DESCRIPTIVA de tasa de visita campaña - control, global y en el tramo que prioriza el modelo.

    El umbral del tramo se fija con la puntuación de campaña-prueba (posición k) y se aplica igual al control.
    No es una estimación causal: la asignación de grupos no está documentada como aleatoria (ver notebook 08)."""
    y = pred["response_att"].to_numpy()
    n, k = len(y), calcularK(len(y), capacidad)
    orden = ordenarPorPuntuacion(pred["lightgbm"].to_numpy())
    umbral = float(pred["lightgbm"].to_numpy()[orden[k - 1]])
    pCamp, pCtrl = y.mean(), control["response_att"].to_numpy().mean()
    icG = ic95Diferencia(pCamp, n, pCtrl, len(control))
    selCamp = pred["lightgbm"].to_numpy() >= umbral
    selCtrl = control["lightgbm"].to_numpy() >= umbral
    pCampSel = y[selCamp].mean()
    pCtrlSel = control["response_att"].to_numpy()[selCtrl].mean()
    icSel = ic95Diferencia(pCampSel, int(selCamp.sum()), pCtrlSel, int(selCtrl.sum()))
    return {"umbralSeleccion": umbral,
            "global": {"tasaCampana": float(pCamp), "nCampana": int(n), "tasaControl": float(pCtrl),
                       "nControl": int(len(control)), "difPp": float((pCamp - pCtrl) * 100),
                       "ic95InfPp": float(icG[0] * 100), "ic95SupPp": float(icG[1] * 100)},
            "seleccionado": {"tasaCampana": float(pCampSel), "nCampana": int(selCamp.sum()),
                             "tasaControl": float(pCtrlSel), "nControl": int(selCtrl.sum()),
                             "difPp": float((pCampSel - pCtrlSel) * 100), "ic95InfPp": float(icSel[0] * 100),
                             "ic95SupPp": float(icSel[1] * 100),
                             "visitasIncrementalesEstimadas": float((pCampSel - pCtrlSel) * selCamp.sum())}}


def tablaRoi(tasaIncremental: float, contactosSel: int,
             costosSms=(0.5, 1.0, 2.0), valoresVisita=(50, 100, 200)) -> pd.DataFrame:
    """ROI del tramo priorizado bajo supuestos ILUSTRATIVOS de costo (no hay cifras reales de Lenta).

    La cifra robusta es el punto de equilibrio: valor por visita a partir del cual conviene, por cada costo de SMS."""
    visitasIncrementales = tasaIncremental * contactosSel
    filas = []
    for c in costosSms:
        for v in valoresVisita:
            costoTotal = c * contactosSel
            neto = v * visitasIncrementales - costoTotal
            filas.append({"costoPorSms": c, "valorPorVisita": v, "contactos": contactosSel,
                          "visitasIncrementalesEst": round(visitasIncrementales, 1),
                          "costoTotal": round(costoTotal, 1), "beneficioBruto": round(v * visitasIncrementales, 1),
                          "netoEstimado": round(neto, 1), "roi": round(neto / costoTotal, 3),
                          "valorVisitaEquilibrio": round(c / tasaIncremental, 1)})
    return pd.DataFrame(filas)


def perfilObjetivo(prueba: pd.DataFrame, capacidad: float = CAPACIDAD) -> pd.DataFrame:
    """En qué se distingue el 20 % priorizado del resto, en variables interpretables (sobre la prueba).

    `prueba` debe traer las puntuaciones (`lightgbm`), `response_att` y las variables de perfil."""
    df = prueba.copy()
    df["grupo"] = np.where(seleccionarTopK(df["lightgbm"].to_numpy(), capacidad), "seleccionado", "resto")
    tickets12m = [c for c in df.columns if c.startswith("cheque_count_12m_g")]
    df["indiceActividad12m"] = df[tickets12m].sum(axis=1, min_count=1)
    df["tieneRegularidadReciente"] = (df["k_var_days_between_visits_1m"].fillna(0) > 0).astype(float)
    df["perfilSinDemografia"] = df["age"].isna().astype(float)
    edadValida = df["age"].where(df["age"] > 0)
    filas = []

    def agregar(nombre, serie, unidad, func="mediana"):
        sel, res = serie[df.grupo == "seleccionado"], serie[df.grupo == "resto"]
        if func == "mediana":
            vs, vr = float(sel.median()), float(res.median())
        elif func == "media":
            vs, vr = float(sel.mean()), float(res.mean())
        else:  # "pct"
            vs, vr = float(sel.mean() * 100), float(res.mean() * 100)
        filas.append({"variable": nombre, "unidad": unidad, "seleccionado": round(vs, 3),
                      "resto": round(vr, 3), "razon": round(vs / vr, 2) if vr else float("nan")})

    agregar("Tasa de visita real", df["response_att"].astype(float), "% que visitó", "pct")
    agregar("Índice de actividad (tickets 12 m)", df["indiceActividad12m"].fillna(0), "tickets, mediana", "mediana")
    agregar("Con regularidad de visita reciente", df["tieneRegularidadReciente"], "% con señal", "pct")
    agregar("Antigüedad", df["months_from_register"], "meses, mediana", "mediana")
    agregar("Edad", edadValida, "años, mediana", "mediana")
    agregar("Perfil sin datos demográficos", df["perfilSinDemografia"], "% del grupo", "pct")
    for valor, etq in [("Ж", "Mujeres"), ("М", "Hombres")]:
        agregar(f"{etq} (género)", (df["gender"].astype("string") == valor).astype(float), "% del grupo", "pct")
    agregar("Formato de tienda 1", (df["main_format"] == 1).astype(float), "% del grupo", "pct")
    return pd.DataFrame(filas)


# ------------------------------------------------------------------------------------------------------------
# Enriquecimiento del cliente: RFM, categorías de producto y mapa 2D (notebook 07)
# ------------------------------------------------------------------------------------------------------------
def puntajeQuintil(serie: pd.Series) -> pd.Series:
    """1..5 por quintiles entre valores positivos; los no positivos reciben 1."""
    s = serie.fillna(0)
    pos = s > 0
    punt = pd.Series(1, index=s.index, dtype=int)
    if pos.sum() > 10:
        try:
            punt.loc[pos] = pd.qcut(s[pos], 5, labels=[1, 2, 3, 4, 5], duplicates="drop").astype(int)
        except ValueError:
            punt.loc[pos] = np.ceil(s[pos].rank(pct=True) * 5).clip(1, 5).astype(int)
    return punt


def asignarSegmento(R: int, F: int, M: int) -> str:
    """Segmento RFM a partir de los puntajes de recencia, frecuencia y monto (1..5)."""
    fm = (F + M) / 2
    if R >= 4 and fm >= 4:
        return "Campeones"
    if fm >= 4:
        return "En riesgo" if R <= 2 else "Leales"
    if R >= 4 and fm <= 3:
        return "Prometedores"
    if R <= 2 and fm <= 2:
        return "Hibernando"
    return "Ocasionales"


def construirRfm(prueba: pd.DataFrame) -> pd.DataFrame:
    """RFM con proxies documentados (el dato está anonimizado y no trae 'días desde la última visita'):
    F = tickets 12 m, M = gasto 12 m, R = intensidad de compra en la ventana reciente (tickets 3 m)."""
    cc12 = [c for c in prueba.columns if c.startswith("cheque_count_12m_g")]
    ss12 = [c for c in prueba.columns if c.startswith("sale_sum_12m_g")]
    cc3 = [c for c in prueba.columns if c.startswith("cheque_count_3m_g")]
    rfm = pd.DataFrame(index=prueba.index)
    rfm["frecuencia"] = prueba[cc12].fillna(0).sum(axis=1)
    rfm["monto"] = prueba[ss12].fillna(0).sum(axis=1)
    rfm["R"] = puntajeQuintil(prueba[cc3].fillna(0).sum(axis=1) if cc3 else pd.Series(0.0, index=prueba.index))
    rfm["F"] = puntajeQuintil(rfm["frecuencia"])
    rfm["M"] = puntajeQuintil(rfm["monto"])
    rfm["segmento"] = [asignarSegmento(r, f, m) for r, f, m in zip(rfm["R"], rfm["F"], rfm["M"])]
    rfm["visito"] = prueba["response_att"].to_numpy()
    rfm["seleccionado"] = prueba["seleccionado"].to_numpy()
    rfm["score"] = prueba["lightgbm"].to_numpy()
    return rfm


def tablaSegmentos(rfm: pd.DataFrame) -> pd.DataFrame:
    g = rfm.groupby("segmento")
    tabla = pd.DataFrame({
        "n": g.size(), "pctBase": g.size() / len(rfm) * 100, "tasaVisita": g["visito"].mean() * 100,
        "scoreMedio": g["score"].mean(), "pctSeleccionadoPorModelo": g["seleccionado"].mean() * 100,
        "frecuenciaMediana": g["frecuencia"].median(), "montoMediano": g["monto"].median(),
    }).reindex([s for s in ORDEN_SEGMENTOS if s in g.groups])
    sel = rfm[rfm.seleccionado]
    tabla["pctDelTramoPriorizado"] = (sel.groupby("segmento").size().reindex(tabla.index).fillna(0) / len(sel) * 100)
    return tabla.round(2)


def tablaCategorias(prueba: pd.DataFrame) -> pd.DataFrame:
    """Lift de visita de los compradores de cada categoría de producto (grupos g##) y su sobrerrepresentación
    en el tramo priorizado."""
    grupos = sorted({c.split("_g")[-1] for c in prueba.columns if c.startswith("cheque_count_12m_g")}, key=int)
    y, sel = prueba["response_att"].to_numpy(), prueba["seleccionado"].to_numpy()
    tasaBase = y.mean()
    filas = []
    for g in grupos:
        comprador = prueba[f"cheque_count_12m_g{g}"].fillna(0).to_numpy() > 0
        if comprador.sum() < 50:
            continue
        filas.append({"categoria": f"Cat. {g}", "pctCompradores": comprador.mean() * 100,
                      "tasaVisitaCompradores": y[comprador].mean() * 100,
                      "tasaVisitaNoCompradores": y[~comprador].mean() * 100 if (~comprador).sum() else np.nan,
                      "liftVisita": y[comprador].mean() / tasaBase,
                      "pctCompradoresEnPriorizados": comprador[sel].mean() * 100,
                      "pctCompradoresEnResto": comprador[~sel].mean() * 100})
    t = pd.DataFrame(filas).sort_values("liftVisita", ascending=False)
    t["sobrerrepresentacionEnPriorizados"] = t["pctCompradoresEnPriorizados"] / t["pctCompradoresEnResto"]
    return t.round(3)


def matrizNumerica(prueba: pd.DataFrame) -> np.ndarray:
    """Matriz estandarizada de variables numéricas para el mapa 2D (imputa con la mediana)."""
    excluir = {"idRegistro", "response_att", "lightgbm", "group", "response_sms", "response_viber",
               "seleccionado", "gender", "main_format"}
    cols = [c for c in prueba.columns if c not in excluir and prueba[c].dtype.kind in "fiu"]
    X = prueba[cols].to_numpy(dtype=np.float32)
    med = np.nanmedian(X, axis=0)
    inds = np.where(np.isnan(X))
    X[inds] = np.take(med, inds[1])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    return (X - mu) / sd


def embedding(prueba: pd.DataFrame, rfm: pd.DataFrame, nMuestra: int = 8000) -> pd.DataFrame:
    """Proyección 2D (PCA -> t-SNE) de una muestra de la base. Es el análogo honesto de un mapa: el dato NO
    tiene geografía (sin ciudad, tienda, coordenadas ni fechas)."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    rng = np.random.default_rng(SEMILLA)
    idx = rng.choice(len(prueba), size=min(nMuestra, len(prueba)), replace=False)
    pca = PCA(n_components=30, random_state=SEMILLA).fit_transform(matrizNumerica(prueba.iloc[idx]))
    xy = TSNE(n_components=2, perplexity=40, learning_rate="auto", init="pca",
              random_state=SEMILLA).fit_transform(pca)
    return pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1],
                         "score": prueba["lightgbm"].to_numpy()[idx],
                         "visito": prueba["response_att"].to_numpy()[idx].astype(int),
                         "seleccionado": prueba["seleccionado"].to_numpy()[idx].astype(int),
                         "segmento": rfm["segmento"].to_numpy()[idx]})


# ------------------------------------------------------------------------------------------------------------
# Uplift / incrementalidad (notebook 08)
#   LightGBM superficial como base (como las soluciones destacadas de X5 RetailHero). Las métricas de uplift
#   están implementadas a mano para dejar ver la definición.
# ------------------------------------------------------------------------------------------------------------
PARAMS_UPLIFT = dict(objective="binary", num_leaves=15, max_depth=4, learning_rate=0.05, feature_fraction=0.8,
                     bagging_fraction=0.8, bagging_freq=1, min_child_samples=100, verbosity=-1, seed=SEMILLA)


def entrenarUplift(X: pd.DataFrame, y: np.ndarray, params: dict = PARAMS_UPLIFT) -> "lgb.Booster":
    """LightGBM superficial con early stopping sobre un 10 % estratificado del propio entrenamiento."""
    idxTr, idxEs = train_test_split(np.arange(len(y)), test_size=0.10, stratify=y, random_state=SEMILLA)
    dTr = lgb.Dataset(X.iloc[idxTr], label=y[idxTr])
    dEs = lgb.Dataset(X.iloc[idxEs], label=y[idxEs], reference=dTr)
    return lgb.train(params, dTr, num_boost_round=800, valid_sets=[dEs],
                     callbacks=[lgb.early_stopping(60, verbose=False)])


def curvaQini(uplift: np.ndarray, tratamiento: np.ndarray, y: np.ndarray):
    """Curva Qini: visitas incrementales acumuladas al ordenar por uplift estimado."""
    orden = ordenarPorPuntuacion(uplift)
    t, yy = tratamiento[orden].astype(float), y[orden].astype(float)
    n_t, n_c = np.cumsum(t), np.cumsum(1 - t)
    r_t, r_c = np.cumsum(yy * t), np.cumsum(yy * (1 - t))
    qini = r_t - r_c * np.divide(n_t, n_c, out=np.zeros_like(n_t), where=n_c > 0)
    return np.arange(1, len(uplift) + 1) / len(uplift), qini


def coeficienteQini(x: np.ndarray, qini: np.ndarray) -> float:
    """Área entre la curva Qini y la línea aleatoria (de (0,0) a (1, qini_final))."""
    return float(np.trapz(qini, x) - np.trapz(x * qini[-1], x))


def upliftEnK(uplift: np.ndarray, tratamiento: np.ndarray, y: np.ndarray, capacidad: float = CAPACIDAD) -> float:
    """Uplift@k en pp: tasa de los tratados menos tasa del control dentro del k % con mayor uplift estimado."""
    sel = ordenarPorPuntuacion(uplift)[:calcularK(len(uplift), capacidad)]
    t, yy = tratamiento[sel], y[sel]
    if (t == 1).sum() == 0 or (t == 0).sum() == 0:
        return float("nan")
    return float((yy[t == 1].mean() - yy[t == 0].mean()) * 100)


def upliftPorDecil(uplift: np.ndarray, tratamiento: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """Uplift observado por decil de uplift estimado (decil 1 = mayor efecto estimado)."""
    orden = ordenarPorPuntuacion(uplift)
    t, yy, up = tratamiento[orden], y[orden], uplift[orden]
    n = len(uplift)
    filas = []
    for d in range(10):
        ini, fin = d * n // 10, (d + 1) * n // 10
        tt, yd = t[ini:fin], yy[ini:fin]
        rt = yd[tt == 1].mean() * 100 if (tt == 1).any() else np.nan
        rc = yd[tt == 0].mean() * 100 if (tt == 0).any() else np.nan
        filas.append({"decil": d + 1, "upliftPredMedio": float(up[ini:fin].mean()),
                      "tasaTratadosPct": float(rt), "tasaControlPct": float(rc), "upliftObservadoPp": float(rt - rc)})
    return pd.DataFrame(filas)


def bootstrapUplift(score: np.ndarray, t: np.ndarray, y: np.ndarray, func, nReplicas: int = N_BOOTSTRAP) -> np.ndarray:
    """Percentiles [2.5, 50, 97.5] de una métrica de uplift por bootstrap del conjunto de evaluación (modelos fijos)."""
    rng = np.random.default_rng(SEMILLA)
    n = len(score)
    vals = np.array([func(score[(idx := rng.integers(0, n, n))], t[idx], y[idx]) for _ in range(nReplicas)])
    return np.nanpercentile(vals, [2.5, 50, 97.5])


def smd(a: np.ndarray, b: np.ndarray) -> float:
    """Diferencia de medias estandarizada entre dos grupos (|SMD| < 0.1 = equilibrada)."""
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    s = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float((a.mean() - b.mean()) / s) if s > 0 else 0.0
