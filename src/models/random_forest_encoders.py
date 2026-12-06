"""Melhoria — outros encoders para as variáveis categóricas no Random Forest.

As três entradas (mid_term_class, faculty e department) são categóricas. A replicação usa
One-Hot (uma coluna 0/1 por categoria). Aqui comparamos com outros encoders:

- One-Hot (replicação): 1 coluna por categoria (59 colunas no total).
- Ordinal: troca cada categoria por um número inteiro (3 colunas).
- Frequência: troca cada categoria pelo número de alunos que ela tem (3 colunas).
- Binary: escreve o código de cada categoria em binário (13 colunas).
- Target: troca cada categoria pela média da classe final dos alunos dela (12 colunas).
  O TargetEncoder do scikit-learn usa validação cruzada interna ao treinar, evitando vazamento.
- Hashing: espalha as categorias em 8 colunas por uma função hash (pode misturar categorias).

Todos os encoders são ajustados só com o treino de cada fold (dentro do Pipeline).
Protocolo do projeto: 10 folds estratificados, média de 3 divisões.

Uso, a partir da raiz do projeto:
    python src/models/random_forest_encoders.py
"""

import json
import warnings
from pathlib import Path

import category_encoders as ce
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder

warnings.filterwarnings("ignore")

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src").is_dir() and (p / "data").is_dir())
DATA_PATH = ROOT / "data" / "processed" / "students_performance_processed.csv"
METRICS_DIR = ROOT / "results" / "metrics"
FIGURES_DIR = ROOT / "results" / "figures"

FEATURES = ["mid_term_class", "faculty", "department"]
TARGET = "final_class"
N_FOLDS = 10
SEEDS = (42, 7, 123)
RANDOM_STATE = 42

CORES = ["#1f5f8b", "#e07b39", "#2a9d8f", "#8e6bbf", "#e9a23b", "#9aa5b1"]


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    # As três variáveis são tratadas como categorias (texto), inclusive a classe do mid-term.
    return df[FEATURES].astype(str), df[TARGET]


def forest():
    # Mesmos parâmetros da replicação (random_forest.py).
    return RandomForestClassifier(n_estimators=100, min_samples_split=5, random_state=RANDOM_STATE)


def with_encoder(encoder):
    """Pipeline: o encoder escolhido aplicado às 3 variáveis + Random Forest."""
    return lambda: Pipeline(
        [("enc", ColumnTransformer([("cat", encoder(), FEATURES)])), ("rf", forest())]
    )


def build_variants():
    return {
        "One-Hot\n(replicação)": with_encoder(lambda: OneHotEncoder(handle_unknown="ignore")),
        "Ordinal": with_encoder(lambda: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        "Frequência": with_encoder(lambda: ce.CountEncoder(normalize=False, handle_unknown=0)),
        "Binary": with_encoder(lambda: ce.BinaryEncoder(handle_unknown="value")),
        "Target": with_encoder(lambda: TargetEncoder(target_type="multiclass", random_state=RANDOM_STATE)),
        "Hashing": with_encoder(lambda: ce.HashingEncoder(n_components=8)),
    }


def evaluate(make_model, X, y, seed):
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    proba = cross_val_predict(make_model(), X, y, cv=cv, method="predict_proba")
    classes = sorted(y.unique())
    pred = proba.argmax(axis=1) + 1
    metrics = {
        "AUC": roc_auc_score(y, proba, multi_class="ovr", average="weighted"),
        "CA": accuracy_score(y, pred),
        "F1": f1_score(y, pred, average="weighted"),
        "Precision": precision_score(y, pred, average="weighted", zero_division=0),
        "Recall médio": balanced_accuracy_score(y, pred),  # média simples do recall das 4 classes
    }
    recall = recall_score(y, pred, labels=classes, average=None)
    return metrics, recall


def mean_over_seeds(make_model, X, y):
    runs = [evaluate(make_model, X, y, s) for s in SEEDS]
    metrics = {k: round(float(np.mean([r[0][k] for r in runs])), 3) for k in runs[0][0]}
    recall = [round(float(v), 3) for v in np.mean([r[1] for r in runs], axis=0)]
    return metrics, recall


def n_columns(make_model, X, y):
    """Quantas colunas o encoder gera (informativo)."""
    return int(make_model().named_steps["enc"].fit_transform(X, y).shape[1])


def clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)


def save_metrics_figure(results, path):
    """Métricas de cada encoder, lado a lado."""
    nomes = ["AUC", "CA", "F1", "Recall médio"]
    n = len(results)
    largura = 0.13
    x = np.arange(len(nomes))
    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (nome, res) in enumerate(results.items()):
        valores = [res["metricas"][k] for k in nomes]
        barras = ax.bar(x + (i - (n - 1) / 2) * largura, valores, largura, label=nome.replace("\n", " "), color=CORES[i])
        ax.bar_label(barras, labels=[f"{v:.3f}" for v in valores], padding=2, fontsize=6.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(nomes)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Valor da métrica")
    ax.set_title(f"Random Forest: comparação de encoders ({N_FOLDS}-fold estratificado)")
    ax.legend(loc="upper right", fontsize=9, ncol=2)
    clean(ax)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_columns_figure(results, path):
    """Quantas colunas cada encoder gera, junto com a acurácia."""
    nomes = [n.replace("\n", " ") for n in results]
    colunas = [res["n_colunas"] for res in results.values()]
    acuracia = [res["metricas"]["CA"] for res in results.values()]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    barras = ax.bar(nomes, colunas, color=CORES[: len(nomes)])
    ax.bar_label(barras, labels=[f"{c} colunas\nCA {a:.3f}" for c, a in zip(colunas, acuracia)], padding=3, fontsize=9)
    ax.set_ylim(0, max(colunas) * 1.2)
    ax.set_ylabel("Colunas geradas pelo encoder")
    ax.set_title("Quantas colunas cada encoder gera (e a acurácia obtida)")
    plt.setp(ax.get_xticklabels(), fontsize=9)
    clean(ax)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(path=DATA_PATH):
    X, y = load_data(path)
    print(f"Dados: {len(X)} alunos | variáveis categóricas: {FEATURES}")
    print(f"Protocolo: {N_FOLDS}-fold estratificado, média de {len(SEEDS)} divisões\n")

    results = {}
    for nome, make_model in build_variants().items():
        metricas, recall = mean_over_seeds(make_model, X, y)
        results[nome] = {"n_colunas": n_columns(make_model, X, y), "metricas": metricas, "recall_por_classe": recall}
        print(nome.replace("\n", " "), f"({results[nome]['n_colunas']} colunas)")
        print("  " + "  ".join(f"{k}={v:.3f}" for k, v in metricas.items()))
        print("  recall por classe: " + "  ".join(f"C{c}={v:.2f}" for c, v in zip((1, 2, 3, 4), recall)))

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    saida = {nome.replace("\n", " "): res for nome, res in results.items()}
    with open(METRICS_DIR / "random_forest_encoders.json", "w", encoding="utf-8") as f:
        json.dump({"seeds": list(SEEDS), "n_folds": N_FOLDS, "resultados": saida}, f, ensure_ascii=False, indent=2)

    save_metrics_figure(results, FIGURES_DIR / "random_forest_encoders_metrics.png")
    save_columns_figure(results, FIGURES_DIR / "random_forest_encoders_columns.png")
    print(f"\nResultados salvos em {METRICS_DIR}")
    print(f"Gráficos salvos em {FIGURES_DIR}")


if __name__ == "__main__":
    main()
