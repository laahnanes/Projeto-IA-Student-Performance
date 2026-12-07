"""Melhoria 4 — Interpretabilidade com SHAP.

Explica as previsões da rede neural final (SMOTEN + One-Hot + MLP) usando SHAP.
Como a rede recebe as três variáveis originais (que o pipeline transforma em colunas
One-Hot), a explicação é feita no nível das variáveis ORIGINAIS: o wrapper recebe
[mid_term_class, faculty, department] e devolve as probabilidades das 4 classes. Assim, o
SHAP atribui a cada variável (e não a cada coluna One-Hot) quanto ela empurrou a previsão.

Saídas (em results/figures e results/metrics):
- nn_shap_importance.png: importância média (|SHAP|) de cada variável, por classe prevista.
- nn_shap_midterm.png: efeito médio da classe do mid-term sobre cada classe final.
- nn_shap.json: os valores numéricos.

Uso, a partir da raiz do projeto:
    python src/models/nn_shap.py
"""

import logging
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from nn_common import FEATURES, FIGURES_DIR, RANDOM_STATE, load_data, save_json
from nn_optimization import DEFAULTS, build_pipeline

warnings.filterwarnings("ignore")
logging.getLogger("shap").setLevel(logging.WARNING)

# Modelo final: configuração mais escolhida pelo GridSearch nos folds externos
# (ReLU com alpha = 1,0; 3 de 5 folds). O número de neurônios variou entre os folds.
FINAL_PARAMS = {**DEFAULTS, "alpha": 1.0}

N_BACKGROUND = 100
N_EXPLAIN = 400
CLASS_LABELS = {1: "< 32,5", 2: "32,5–55", 3: "55–77,5", 4: "≥ 77,5"}


def main():
    X, y = load_data()
    model = build_pipeline(**FINAL_PARAMS).fit(X, y)
    classes = list(model.classes_)

    # O explainer trabalha com números: faculty/department viram códigos inteiros.
    fac_cats = sorted(X["faculty"].unique())
    dep_cats = sorted(X["department"].unique())
    X_codes = pd.DataFrame({
        "mid_term_class": X["mid_term_class"].to_numpy(),
        "faculty": X["faculty"].map({c: i for i, c in enumerate(fac_cats)}).to_numpy(),
        "department": X["department"].map({c: i for i, c in enumerate(dep_cats)}).to_numpy(),
    })

    def predict_from_codes(arr):
        arr = np.asarray(arr)
        df = pd.DataFrame({
            "mid_term_class": arr[:, 0].round().astype(int),
            "faculty": [fac_cats[int(round(i))] for i in arr[:, 1]],
            "department": [dep_cats[int(round(i))] for i in arr[:, 2]],
        })[FEATURES]
        return model.predict_proba(df)

    rng = np.random.RandomState(RANDOM_STATE)
    background = X_codes.iloc[rng.choice(len(X_codes), N_BACKGROUND, replace=False)].to_numpy()
    idx = rng.choice(len(X_codes), min(N_EXPLAIN, len(X_codes)), replace=False)
    X_explain = X_codes.iloc[idx].to_numpy()

    explainer = shap.KernelExplainer(predict_from_codes, background)
    sv = explainer.shap_values(X_explain, silent=True)
    sv = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)  # (n, features, classes)

    # 1) Importância global: média de |SHAP| por variável e por classe
    imp = np.abs(sv).mean(axis=0)  # (features, classes)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.2
    for j, c in enumerate(classes):
        ax.bar(np.arange(len(FEATURES)) + j * width, imp[:, j], width, label=f"Classe {c} ({CLASS_LABELS[c]})")
    ax.set_xticks(np.arange(len(FEATURES)) + 1.5 * width)
    ax.set_xticklabels(FEATURES)
    ax.set_ylabel("Média de |SHAP| (impacto na probabilidade)")
    ax.set_title("Importância das variáveis por classe final (SHAP)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "nn_shap_importance.png", dpi=150)
    plt.close(fig)

    # 2) Efeito médio de cada classe de mid-term sobre cada classe final
    mid = X_explain[:, 0].astype(int)
    mid_levels = sorted(set(mid))
    effect = np.array([[sv[mid == m, 0, j].mean() for j in range(len(classes))] for m in mid_levels])
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    lim = np.abs(effect).max()
    im = ax.imshow(effect, cmap="coolwarm", vmin=-lim, vmax=lim)
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels([f"Final {c}" for c in classes])
    ax.set_yticks(range(len(mid_levels)))
    ax.set_yticklabels([f"Mid-term {m}" for m in mid_levels])
    for i in range(effect.shape[0]):
        for j in range(effect.shape[1]):
            ax.text(j, i, f"{effect[i, j]:+.2f}", ha="center", va="center", fontsize=9)
    ax.set_title("Efeito médio (SHAP) da classe do mid-term\nsobre a probabilidade de cada classe final")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "nn_shap_midterm.png", dpi=150)
    plt.close(fig)

    print("Importância média |SHAP| (linhas = variável; colunas = classe final 1..4):")
    print(pd.DataFrame(imp, index=FEATURES, columns=classes).round(3))
    print("\nEfeito médio do mid-term (linhas = classe do mid-term; colunas = classe final):")
    print(pd.DataFrame(effect, index=mid_levels, columns=classes).round(3))

    save_json("nn_shap.json", {
        "n_explained": int(len(idx)), "n_background": N_BACKGROUND,
        "model_params": FINAL_PARAMS,
        "mean_abs_shap": pd.DataFrame(imp, index=FEATURES, columns=classes).round(4).to_dict(),
        "midterm_effect": pd.DataFrame(effect, index=mid_levels, columns=classes).round(4).to_dict(),
    })
    print("\nFiguras salvas em results/figures e valores em results/metrics/nn_shap.json")


if __name__ == "__main__":
    main()
