"""Model zoo + small hyper-parameter grids, tuned with expanding-window CV."""

import warnings

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, mean_squared_error
from sklearn.model_selection import ParameterGrid, TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import SEED


def _gbm_classifier():
    """LightGBM > XGBoost > sklearn HistGB (same histogram GBDT algorithm)."""
    try:
        from lightgbm import LGBMClassifier
        return "LightGBM", LGBMClassifier(random_state=SEED, verbose=-1, n_jobs=-1), {
            "learning_rate": [0.01, 0.03], "n_estimators": [200, 500],
            "num_leaves": [4, 8], "min_child_samples": [50], "subsample": [0.8],
            "subsample_freq": [1], "colsample_bytree": [0.8], "reg_lambda": [1.0]}
    except Exception:
        pass
    try:
        from xgboost import XGBClassifier
        return "XGBoost", XGBClassifier(random_state=SEED, n_jobs=-1, eval_metric="logloss"), {
            "learning_rate": [0.01, 0.03], "n_estimators": [200, 500],
            "max_depth": [2, 3], "min_child_weight": [20], "subsample": [0.8],
            "colsample_bytree": [0.8]}
    except Exception:
        pass
    return "HistGB", HistGradientBoostingClassifier(random_state=SEED), {
        "learning_rate": [0.01, 0.03], "max_iter": [200, 500],
        "max_depth": [2, 3], "min_samples_leaf": [50], "l2_regularization": [1.0]}


def _scaled(m):
    return Pipeline([("sc", StandardScaler()), ("m", m)])


def classifiers():
    """name -> (estimator, param grid). Logistic regression is the baseline."""
    gbm_name, gbm, gbm_grid = _gbm_classifier()
    return {
        "LogReg": (_scaled(LogisticRegression(max_iter=5000)),
                   {"m__C": [0.001, 0.01, 0.1, 1.0]}),
        "KNN": (_scaled(KNeighborsClassifier()),
                {"m__n_neighbors": [50, 150, 300], "m__weights": ["uniform"]}),
        "SVM-RBF": (_scaled(SVC(kernel="rbf", random_state=SEED)),
                    {"m__C": [0.1, 1.0], "m__gamma": ["scale", 0.01]}),
        "RandomForest": (RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=SEED),
                         {"min_samples_leaf": [50, 150], "max_features": ["sqrt", 0.5],
                          "max_depth": [4, None]}),
        f"GBM ({gbm_name})": (gbm, gbm_grid),
    }


def regressors():
    return {
        "Ridge": (_scaled(Ridge()), {"m__alpha": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]}),
        "GBM-Reg (HistGB)": (HistGradientBoostingRegressor(random_state=SEED, loss="absolute_error"),
                             {"learning_rate": [0.01, 0.03], "max_iter": [200, 500],
                              "max_depth": [2, 3], "min_samples_leaf": [50]}),
    }


def score(model, X):
    """Continuous score for AUC / thresholding: P(up) if available."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1]
        except AttributeError:
            pass
    return model.decision_function(X)


def has_proba(model):
    try:
        return hasattr(model, "predict_proba") and model.predict_proba is not None
    except AttributeError:
        return False


def tune(est, grid, X, y, task="clf", n_splits=5, min_train=750):
    """Expanding-window CV over the training period (no shuffling).

    Each fold trains on all earlier data and validates on the next block, so
    the last fold is exactly the proposal's "chronological validation block".
    Returns best params, mean CV score, and per-fold scores.
    """
    tss = TimeSeriesSplit(n_splits=n_splits)
    folds = [(tr, va) for tr, va in tss.split(X) if len(tr) >= min_train]
    best, best_s, best_folds = None, -np.inf, None
    for p in ParameterGrid(grid):
        fold_s = []
        for tr, va in folds:
            m = clone(est).set_params(**p)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(X[tr], y[tr])
            if task == "clf":
                fold_s.append(roc_auc_score(y[va], score(m, X[va])))
            else:
                fold_s.append(-mean_squared_error(y[va], m.predict(X[va])))
        s = float(np.mean(fold_s))
        if s > best_s:
            best, best_s, best_folds = p, s, fold_s
    return best, best_s, best_folds


def fit(est, params, X, y):
    m = clone(est).set_params(**params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(X, y)
    return m
