"""Melhoria 1 — SMOTE para classes desbalanceadas.

As classes de `final_class` são muito desbalanceadas (ex.: 38 alunos na classe 1 contra
1016 na classe 3). Como as três variáveis de entrada são categóricas, usa-se o SMOTEN
(variante do SMOTE para dados categóricos). O oversampling é feito DENTRO de cada fold de
treino (via Pipeline do imbalanced-learn), nunca no fold de teste, para evitar vazamento.

Uso, a partir da raiz do projeto:
    python src/models/nn_smote.py
"""

import warnings

import pandas as pd
from imblearn.over_sampling import SMOTEN
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder

from nn_common import FEATURES, RANDOM_STATE, evaluate_cv, load_data, recall_per_class, save_json

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def moderate_strategy(y):
    """Sobreamostra as classes minoritárias até 50% do tamanho da classe majoritária."""
    counts = pd.Series(y).value_counts()
    target = int(0.5 * counts.max())
    return {cls: target for cls, n in counts.items() if n < target}


def build_model(sampler):
    steps = []
    if sampler is not None:
        steps.append(("smote", sampler))
    steps.append(("encoder", ColumnTransformer(
        [("onehot", OneHotEncoder(handle_unknown="ignore"), FEATURES)])))
    steps.append(("mlp", MLPClassifier(hidden_layer_sizes=(100,), max_iter=500,
                                       random_state=RANDOM_STATE)))
    return ImbPipeline(steps)


def main():
    X, y = load_data()
    counts = y.value_counts().sort_index()
    print("Distribuição de final_class:", counts.to_dict())
    print(f"Razão maior/menor classe: {counts.max() / counts.min():.1f}:1 -> classes desbalanceadas\n")

    experiments = {
        "Sem SMOTE (base)": None,
        "SMOTEN moderado (50% da maior)": SMOTEN(sampling_strategy=moderate_strategy,
                                                 random_state=RANDOM_STATE),
        "SMOTEN total (iguala todas)": SMOTEN(random_state=RANDOM_STATE),
    }

    results = {}
    header = f"{'Experimento':<34}{'CA':>6}{'F1':>7}{'F1macro':>9}{'BalAcc':>8}{'AUC':>7}   recall por classe"
    print(header)
    for name, sampler in experiments.items():
        metrics, cm = evaluate_cv(build_model(sampler), X, y)
        rec = recall_per_class(cm)
        results[name] = {"metrics": metrics, "recall_per_class": rec,
                         "confusion_matrix": cm.tolist()}
        print(f"{name:<34}{metrics['CA']:>6.3f}{metrics['F1']:>7.3f}{metrics['F1_macro']:>9.3f}"
              f"{metrics['Balanced_Acc']:>8.3f}{metrics['AUC']:>7.3f}   {rec}", flush=True)

    save_json("nn_smote.json", {"class_distribution": counts.to_dict(), "results": results})
    print("\nResultados salvos em results/metrics/nn_smote.json")


if __name__ == "__main__":
    main()
