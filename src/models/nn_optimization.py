"""Melhoria 3 — Otimização de hiperparâmetros: GridSearch + PSO.

Otimiza a rede neural (com SMOTEN + One-Hot no pipeline) por dois métodos:
- GridSearchCV: busca exaustiva em uma grade discreta.
- PSO (Particle Swarm Optimization, via pyswarms): enxame de partículas explorando um
  espaço contínuo (neurônios, alpha, função de ativação e taxa de aprendizado).

Para que a escolha dos hiperparâmetros não contamine a avaliação, usa-se validação cruzada
ANINHADA: em cada fold externo, GridSearch e PSO escolhem a configuração usando só o treino
(com 3 folds internos); o fold externo mede o resultado. O modelo base (hiperparâmetros
padrão) é avaliado nos mesmos folds externos, para a comparação ser justa.
Critério de otimização: F1 macro (não é dominado pelas classes majoritárias).

Uso, a partir da raiz do projeto (leva alguns minutos):
    python src/models/nn_optimization.py
"""

import time
import warnings

import numpy as np
import pandas as pd
import pyswarms as ps
from imblearn.over_sampling import SMOTEN
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder

from nn_common import FEATURES, RANDOM_STATE, compute_metrics, load_data, save_json
from nn_smote import moderate_strategy

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

OUTER_FOLDS = 5
INNER_FOLDS = 3
MAX_ITER = 200
SCORING = "f1_macro"

DEFAULTS = {"n_neurons": 100, "alpha": 1e-4, "activation": "relu", "lr": 1e-3}

# GridSearch: grade discreta (18 configurações)
PARAM_GRID = {
    "mlp__hidden_layer_sizes": [(20,), (50,), (100,)],
    "mlp__alpha": [1e-4, 1e-2, 1.0],
    "mlp__activation": ["relu", "tanh"],
}

# PSO: espaço contínuo [neurônios, log10(alpha), ativação, log10(lr)]
PSO_BOUNDS = (np.array([10, -4.0, 0.0, -4.0]), np.array([150, 1.0, 1.0, -2.0]))
PSO_PARTICLES = 6
PSO_ITERS = 5
PSO_OPTIONS = {"c1": 1.5, "c2": 1.5, "w": 0.7}


def build_pipeline(n_neurons=100, alpha=1e-4, activation="relu", lr=1e-3):
    encoder = ColumnTransformer([("onehot", OneHotEncoder(handle_unknown="ignore"), FEATURES)])
    mlp = MLPClassifier(hidden_layer_sizes=(int(n_neurons),), alpha=alpha, activation=activation,
                        learning_rate_init=lr, max_iter=MAX_ITER, random_state=RANDOM_STATE)
    return ImbPipeline([
        ("smote", SMOTEN(sampling_strategy=moderate_strategy, random_state=RANDOM_STATE)),
        ("encoder", encoder),
        ("mlp", mlp),
    ])


def decode_particle(p):
    """Converte uma posição contínua do PSO em hiperparâmetros."""
    return {
        "n_neurons": int(round(p[0])),
        "alpha": float(10 ** p[1]),
        "activation": "relu" if p[2] < 0.5 else "tanh",
        "lr": float(10 ** p[3]),
    }


def run_pso(X_tr, y_tr, inner):
    def cost(positions):
        costs = []
        for p in positions:
            model = build_pipeline(**decode_particle(p))
            score = cross_val_score(model, X_tr, y_tr, cv=inner, scoring=SCORING).mean()
            costs.append(-score)
        return np.array(costs)

    np.random.seed(RANDOM_STATE)
    optimizer = ps.single.GlobalBestPSO(n_particles=PSO_PARTICLES, dimensions=4,
                                        options=PSO_OPTIONS, bounds=PSO_BOUNDS)
    best_cost, best_pos = optimizer.optimize(cost, iters=PSO_ITERS, verbose=False)
    return decode_particle(best_pos), -best_cost


def main():
    X, y = load_data()
    classes = sorted(y.unique())
    outer = StratifiedKFold(OUTER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    inner = StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    names = ["Base (padrão)", "GridSearch", "PSO"]
    proba = {n: pd.DataFrame(0.0, index=X.index, columns=classes) for n in names}
    chosen = {"GridSearch": [], "PSO": []}
    t0 = time.time()

    for i, (tr, te) in enumerate(outer.split(X, y), start=1):
        X_tr, y_tr, X_te = X.iloc[tr], y.iloc[tr], X.iloc[te]

        base = build_pipeline(**DEFAULTS).fit(X_tr, y_tr)
        proba["Base (padrão)"].iloc[te] = base.predict_proba(X_te)

        grid = GridSearchCV(build_pipeline(), PARAM_GRID, cv=inner, scoring=SCORING)
        grid.fit(X_tr, y_tr)
        proba["GridSearch"].iloc[te] = grid.predict_proba(X_te)
        gp = {k.replace("mlp__", ""): (v[0] if k.endswith("sizes") else v)
              for k, v in grid.best_params_.items()}
        chosen["GridSearch"].append({"params": gp, "inner_score": round(grid.best_score_, 3)})

        pso_params, pso_score = run_pso(X_tr, y_tr, inner)
        pso_model = build_pipeline(**pso_params).fit(X_tr, y_tr)
        proba["PSO"].iloc[te] = pso_model.predict_proba(X_te)
        chosen["PSO"].append({"params": pso_params, "inner_score": round(pso_score, 3)})

        print(f"Fold {i}/{OUTER_FOLDS} ({time.time() - t0:.0f}s) | grid={gp} | pso={pso_params}",
              flush=True)

    results = {}
    print(f"\n{'Método':<16}{'CA':>6}{'F1':>7}{'F1macro':>9}{'BalAcc':>8}{'AUC':>7}")
    for n in names:
        pred = np.array(classes)[proba[n].values.argmax(axis=1)]
        m = compute_metrics(y, pred, proba[n].values, classes)
        results[n] = m
        print(f"{n:<16}{m['CA']:>6.3f}{m['F1']:>7.3f}{m['F1_macro']:>9.3f}"
              f"{m['Balanced_Acc']:>8.3f}{m['AUC']:>7.3f}")

    save_json("nn_optimization.json", {
        "protocol": f"validação cruzada aninhada ({OUTER_FOLDS} externos x {INNER_FOLDS} internos)",
        "objective": SCORING, "grid": {k: [str(x) for x in v] for k, v in PARAM_GRID.items()},
        "pso": {"particles": PSO_PARTICLES, "iterations": PSO_ITERS, "options": PSO_OPTIONS},
        "results": results, "chosen_per_fold": chosen,
    })
    print("\nResultados salvos em results/metrics/nn_optimization.json")


if __name__ == "__main__":
    main()
