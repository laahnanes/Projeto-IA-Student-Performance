import json
import warnings
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, SMOTEN
from imblearn.pipeline import Pipeline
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
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore")

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src").is_dir() and (p / "data").is_dir())
DATA_PATH = ROOT / "data" / "processed" / "students_performance_processed.csv"
METRICS_DIR = ROOT / "results" / "metrics"
FIGURES_DIR = ROOT / "results" / "figures"

FEATURES = ["mid_term_class", "faculty_encoded", "department_encoded"]
TARGET = "final_class"
N_FOLDS = 10
SEEDS = (42, 7, 123)
RANDOM_STATE = 42

CORES = ["#1f5f8b", "#e07b39", "#e9a23b", "#2a9d8f"]


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    return df[FEATURES], df[TARGET]


def partial_strategy(fraction=0.5):

    def strategy(y):
        counts = Counter(y)
        top = max(counts, key=counts.get)
        alvo = int(fraction * counts[top])
        return {c: max(n, alvo) for c, n in counts.items() if c != top}

    return strategy


def encoder():
    return ColumnTransformer([("onehot", OneHotEncoder(handle_unknown="ignore"), FEATURES)])


def forest():
    # Mesmos parâmetros da replicação (random_forest.py).
    return RandomForestClassifier(n_estimators=100, min_samples_split=5, random_state=RANDOM_STATE)


def build_variants():
    return {
        "Sem SMOTE\n(replicação)": lambda: Pipeline([("enc", encoder()), ("rf", forest())]),
        "SMOTE": lambda: Pipeline(
            [("enc", encoder()), ("smote", SMOTE(random_state=RANDOM_STATE)), ("rf", forest())]
        ),
        "SMOTE parcial\n(até 50%)": lambda: Pipeline(
            [("enc", encoder()),
             ("smote", SMOTE(sampling_strategy=partial_strategy(0.5), random_state=RANDOM_STATE)),
             ("rf", forest())]
        ),
        "SMOTEN": lambda: Pipeline(
            [("smoten", SMOTEN(random_state=RANDOM_STATE)), ("enc", encoder()), ("rf", forest())]
        ),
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


def class_counts_before_after(X, y):
    """Tamanho das classes no treino do 1º fold, antes e depois do SMOTE (para o gráfico)."""
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEEDS[0])
    tr, _ = next(cv.split(X, y))
    Xt = encoder().fit_transform(X.iloc[tr])
    yt = y.iloc[tr]
    antes = Counter(yt)
    total = Counter(SMOTE(random_state=RANDOM_STATE).fit_resample(Xt, yt)[1])
    parcial = Counter(SMOTE(sampling_strategy=partial_strategy(0.5), random_state=RANDOM_STATE).fit_resample(Xt, yt)[1])
    return [[c[k] for k in sorted(antes)] for c in (antes, total, parcial)]


def clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)


def grouped_bars(ax, grupos, series, fmt, largura):
    x = np.arange(len(grupos))
    n = len(series)
    for i, (nome, valores) in enumerate(series):
        barras = ax.bar(x + (i - (n - 1) / 2) * largura, valores, largura, label=nome.replace("\n", " "), color=CORES[i])
        ax.bar_label(barras, labels=[fmt(v) for v in valores], padding=2, fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(grupos)
    clean(ax)


def save_recall_figure(results, sizes, path):
    """Recall de cada classe em cada variante: mostra o efeito do SMOTE nas classes pequenas."""
    grupos = [f"Classe {c}\n({n} alunos)" for c, n in zip(sorted(sizes), [sizes[c] for c in sorted(sizes)])]
    series = [(nome, [100 * v for v in res["recall_por_classe"]]) for nome, res in results.items()]
    fig, ax = plt.subplots(figsize=(10, 5.8))
    grouped_bars(ax, grupos, series, lambda v: f"{v:.0f}%", 0.2)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Recall (% dos alunos da classe que o modelo encontra)")
    ax.set_title("Random Forest: recall por classe com e sem SMOTE")
    ax.legend(loc="upper left", fontsize=9)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_metrics_figure(results, path):
    """Métricas gerais de cada variante."""
    nomes = list(next(iter(results.values()))["metricas"])
    series = [(nome, [res["metricas"][k] for k in nomes]) for nome, res in results.items()]
    fig, ax = plt.subplots(figsize=(10, 5.8))
    grouped_bars(ax, nomes, series, lambda v: f"{v:.3f}", 0.2)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Valor da métrica")
    ax.set_title(f"Random Forest com SMOTE: métricas gerais ({N_FOLDS}-fold estratificado)")
    ax.legend(loc="upper right", fontsize=9)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_distribution_figure(counts, path):
    """Quantos alunos de cada classe o modelo vê no treino, antes e depois do SMOTE."""
    grupos = [f"Classe {c}" for c in (1, 2, 3, 4)]
    series = [("Antes (original)", counts[0]), ("SMOTE", counts[1]), ("SMOTE parcial (até 50%)", counts[2])]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    grouped_bars(ax, grupos, series, lambda v: f"{v:.0f}", 0.26)
    ax.set_ylim(0, 1.25 * max(max(c) for c in counts))
    ax.set_ylabel("Alunos no conjunto de treino (1 fold)")
    ax.set_title("Efeito do SMOTE no tamanho das classes (treino)")
    ax.legend(loc="upper center", ncol=3, fontsize=9)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(path=DATA_PATH):
    X, y = load_data(path)
    sizes = y.value_counts().to_dict()
    print(f"Dados: {len(X)} alunos | classes: {dict(sorted(sizes.items()))}")
    print(f"Protocolo: {N_FOLDS}-fold estratificado, média de {len(SEEDS)} divisões\n")

    results = {}
    for nome, make_model in build_variants().items():
        metricas, recall = mean_over_seeds(make_model, X, y)
        results[nome] = {"metricas": metricas, "recall_por_classe": recall}
        rotulo = nome.replace("\n", " ")
        print(f"{rotulo}")
        print("  " + "  ".join(f"{k}={v:.3f}" for k, v in metricas.items()))
        print("  recall por classe: " + "  ".join(f"C{c}={v:.2f}" for c, v in zip(sorted(sizes), recall)))

    counts = class_counts_before_after(X, y)
    print("\nTreino do 1º fold (classes 1/2/3/4):")
    print("  antes:", counts[0], "| SMOTE:", counts[1], "| parcial:", counts[2])

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    saida = {nome.replace("\n", " "): res for nome, res in results.items()}
    with open(METRICS_DIR / "random_forest_smote.json", "w", encoding="utf-8") as f:
        json.dump({"seeds": list(SEEDS), "n_folds": N_FOLDS, "resultados": saida}, f, ensure_ascii=False, indent=2)

    save_recall_figure(results, sizes, FIGURES_DIR / "random_forest_smote_recall.png")
    save_metrics_figure(results, FIGURES_DIR / "random_forest_smote_metrics.png")
    save_distribution_figure(counts, FIGURES_DIR / "random_forest_smote_distribution.png")
    print(f"\nResultados salvos em {METRICS_DIR}")
    print(f"Gráficos salvos em {FIGURES_DIR}")


if __name__ == "__main__":
    main()
