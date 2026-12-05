"""Melhoria 2 — Outros tipos de encoders para as variáveis categóricas.

Compara quatro formas de transformar `mid_term_class`, `faculty` e `department` em números
antes de entrar na rede neural:

- One-Hot: uma coluna 0/1 por categoria (baseline do projeto).
- Ordinal (Label): cada categoria vira um inteiro. Cria uma ordem artificial.
- Target Encoding: cada categoria vira a proporção de cada classe-alvo naquela categoria
  (ajustado só no treino de cada fold, com validação cruzada interna do scikit-learn).
- Frequency Encoding: cada categoria vira a frequência relativa com que aparece.

Os encoders numéricos (Ordinal, Target, Frequency) passam por StandardScaler, porque redes
neurais são sensíveis à escala. Todo o ajuste ocorre dentro do Pipeline, em cada fold de treino.

Uso, a partir da raiz do projeto:
    python src/models/nn_encoders.py
"""

import warnings

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder

from nn_common import FEATURES, RANDOM_STATE, evaluate_cv, load_data, recall_per_class, save_json

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Troca cada categoria pela sua frequência relativa no treino (categoria nova -> 0)."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.maps_ = {c: X[c].value_counts(normalize=True) for c in X.columns}
        self.columns_ = list(X.columns)
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.columns_)
        out = pd.DataFrame({c: X[c].map(self.maps_[c]).fillna(0.0) for c in self.columns_})
        return out.to_numpy(dtype=float)

    def get_feature_names_out(self, input_features=None):
        return [f"{c}_freq" for c in self.columns_]


def make_encoder(name):
    if name == "One-Hot":
        return ColumnTransformer([("enc", OneHotEncoder(handle_unknown="ignore"), FEATURES)])
    if name == "Ordinal (Label)":
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    elif name == "Target Encoding":
        enc = TargetEncoder(target_type="multiclass", random_state=RANDOM_STATE)
    elif name == "Frequency Encoding":
        enc = FrequencyEncoder()
    else:
        raise ValueError(name)
    return ColumnTransformer([("enc", Pipeline([("e", enc), ("scale", StandardScaler())]), FEATURES)])


def build_model(encoder_name):
    return Pipeline([
        ("encoder", make_encoder(encoder_name)),
        ("mlp", MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=RANDOM_STATE)),
    ])


ENCODERS = ["One-Hot", "Ordinal (Label)", "Target Encoding", "Frequency Encoding"]


def main():
    X, y = load_data()
    results = {}
    print(f"{'Encoder':<22}{'CA':>6}{'F1':>7}{'F1macro':>9}{'BalAcc':>8}{'AUC':>7}   recall por classe")
    for name in ENCODERS:
        metrics, cm = evaluate_cv(build_model(name), X, y)
        rec = recall_per_class(cm)
        results[name] = {"metrics": metrics, "recall_per_class": rec,
                         "confusion_matrix": cm.tolist()}
        print(f"{name:<22}{metrics['CA']:>6.3f}{metrics['F1']:>7.3f}{metrics['F1_macro']:>9.3f}"
              f"{metrics['Balanced_Acc']:>8.3f}{metrics['AUC']:>7.3f}   {rec}", flush=True)

    save_json("nn_encoders.json", results)
    print("\nResultados salvos em results/metrics/nn_encoders.json")


if __name__ == "__main__":
    main()
