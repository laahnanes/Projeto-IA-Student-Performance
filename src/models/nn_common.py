"""Funções compartilhadas pelos scripts de melhoria da Neural Network.

Centraliza o carregamento dos dados, o protocolo de validação (10 folds estratificados,
como no artigo) e o cálculo das métricas, para que todos os experimentos sejam comparáveis.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "processed" / "students_performance_processed.csv"
METRICS_DIR = ROOT / "results" / "metrics"
FIGURES_DIR = ROOT / "results" / "figures"

FEATURES = ["mid_term_class", "faculty", "department"]
TARGET = "final_class"
RANDOM_STATE = 42
N_FOLDS = 10


def load_data():
    """Carrega o dataset processado e devolve (X, y)."""
    df = pd.read_csv(DATA_PATH)
    return df[FEATURES], df[TARGET]


def compute_metrics(y, pred, proba, classes):
    """Métricas do artigo (médias ponderadas) + métricas para dados desbalanceados."""
    m = {
        "AUC": roc_auc_score(y, proba, multi_class="ovr", average="weighted"),
        "CA": accuracy_score(y, pred),
        "F1": f1_score(y, pred, average="weighted"),
        "Precision": precision_score(y, pred, average="weighted", zero_division=0),
        "Recall": recall_score(y, pred, average="weighted"),
        # Métricas que não são dominadas pelas classes majoritárias:
        "F1_macro": f1_score(y, pred, average="macro"),
        "Balanced_Acc": balanced_accuracy_score(y, pred),
    }
    return {k: round(float(v), 3) for k, v in m.items()}


def evaluate_cv(model, X, y, n_splits=N_FOLDS):
    """Validação cruzada estratificada; métricas sobre as predições de todos os folds."""
    classes = sorted(y.unique())
    cv = StratifiedKFold(n_splits, shuffle=True, random_state=RANDOM_STATE)
    proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba")
    pred = np.array(classes)[proba.argmax(axis=1)]
    metrics = compute_metrics(y, pred, proba, classes)
    cm = confusion_matrix(y, pred, labels=classes)
    return metrics, cm


def recall_per_class(cm):
    """Recall de cada classe (diagonal / total real)."""
    return [round(float(v), 3) for v in np.diag(cm) / cm.sum(axis=1)]


def save_json(name, obj):
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_DIR / name, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
