"""Entrenamiento: regresión logística, árbol, random forest y LightGBM.

Protocolo: hiperparámetros elegidos con 'valid' (ene-jun 2023), modelo final reentrenado con train+valid
y evaluado UNA vez en 'test' (jul-2023 a feb-2024).
"""

from pathlib import Path

import joblib
import lightgbm as lgb
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from variables import CAT, NUM

RAIZ = Path(__file__).resolve().parents[1]
MODELOS = RAIZ / "models"
SEED = 42


def preproc_lineal():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("esc", StandardScaler())]), NUM),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50), CAT),
    ])


def preproc_arbol():
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1), CAT),
    ])


def candidatos():
    """Modelo -> lista de configuraciones a probar en validación."""
    return {
        "Regresión logística": [
            Pipeline([("prep", preproc_lineal()), ("clf", LogisticRegression(C=c, max_iter=2000))]) for c in (0.1, 1.0)],
        "Árbol de decisión": [
            Pipeline([("prep", preproc_arbol()), ("clf", DecisionTreeClassifier(max_depth=d, min_samples_leaf=200, random_state=SEED))])
            for d in (6, 10, 14)],
        "Random forest": [
            Pipeline([("prep", preproc_arbol()), ("clf", RandomForestClassifier(
                n_estimators=150, max_depth=d, min_samples_leaf=20, max_features=0.4, n_jobs=-1, random_state=SEED))])
            for d in (14, 20)],
    }


def a_lgb(df: pd.DataFrame, categorias=None) -> pd.DataFrame:
    X = df[NUM + CAT].copy()
    for c in CAT:
        X[c] = pd.Categorical(X[c], categories=None if categorias is None else categorias[c])
    return X


def tunear_lgb(tr, va, grid=None):
    grid = grid or [{"num_leaves": nl, "min_child_samples": mc, "learning_rate": 0.05}
                    for nl in (31, 63, 127) for mc in (50, 200)]
    cats = {c: pd.Categorical(tr[c]).categories for c in CAT}
    Xtr, Xva = a_lgb(tr, cats), a_lgb(va, cats)
    res = []
    for g in grid:
        m = lgb.LGBMClassifier(n_estimators=2000, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                               random_state=SEED, verbose=-1, **g)
        m.fit(Xtr, tr["y"], eval_set=[(Xva, va["y"])], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(100, verbose=False)])
        p = m.predict_proba(Xva)[:, 1]
        res.append({**g, "n_estimators": m.best_iteration_, "PR-AUC valid": average_precision_score(va["y"], p),
                    "ROC-AUC valid": roc_auc_score(va["y"], p)})
    return pd.DataFrame(res).sort_values("PR-AUC valid", ascending=False)


def entrenar_lgb(df, params, n_estimators):
    cats = {c: pd.Categorical(df[c]).categories for c in CAT}
    m = lgb.LGBMClassifier(n_estimators=n_estimators, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                           random_state=SEED, verbose=-1, **params)
    m.fit(a_lgb(df, cats), df["y"])
    return m, cats


def muestra(df, n, seed=SEED):
    return df.sample(n=min(n, len(df)), random_state=seed)


def guardar(obj, nombre):
    MODELOS.mkdir(exist_ok=True)
    joblib.dump(obj, MODELOS / nombre)
