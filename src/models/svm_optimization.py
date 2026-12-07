"""
PARTE 2 - Melhorias do SVM (artigo Yağcı, 2022)

Este script aplica, UMA POR VEZ, as melhorias pedidas pelo professor sobre o
SVM que replicamos na parte 1 (one-hot + padronização + SVC RBF, C=1):

  1) SMOTE ........................ balanceamento das classes
  2) Encoders ..................... outras formas de codificar as categorias
  3) GridSearch + PSO + AG ........ otimização de C e gamma
  4) SHAP ......................... explicação de quais variáveis pesam mais
     (+ uma "ablação" que confere o SHAP treinando com uma variável por vez)

Ideias que valem para TODOS os passos:
  - Validação cruzada estratificada de 10 folds (o artigo também usa 10).
  - Tudo que "aprende com os dados" (encoder, SMOTE, busca de parâmetros)
    fica DENTRO do pipeline e só vê o treino de cada fold. Se visse o teste,
    o resultado ficaria artificialmente bom (vazamento de dados).
  - Repetimos a validação com 3 seeds (3 sorteios diferentes dos folds) e
    tiramos a média, para o resultado não depender de um sorteio de sorte.

Como rodar (a partir da raiz do repositório):
    python src/models/svm-model/svm_improvements.py

Bibliotecas extras:
    pip install imbalanced-learn shap category_encoders pyswarms deap

Saídas:
    results/metrics/svm_improvements.json
    results/figures/svm_improvements_comparison.png
    results/figures/svm_shap_importance.png
"""
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # gera as figuras direto em arquivo, sem abrir janela
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyswarms as ps
import shap
import category_encoders as ce
from deap import algorithms, base, creator, tools
from imblearn.over_sampling import SMOTE, BorderlineSMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline  # Pipeline que aceita SMOTE
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    TargetEncoder,
)
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
logging.getLogger("shap").setLevel(logging.WARNING)

# ---------------------------------------------------------------------------
# CONFIGURAÇÃO
# ---------------------------------------------------------------------------

# Procura a pasta raiz do projeto (a que tem "src" e "data") subindo a partir
# deste arquivo. Assim o script funciona não importa de onde você o execute.
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src").is_dir() and (p / "data").is_dir())
DATA_PATH = ROOT / "data" / "processed" / "students_performance_processed.csv"
METRICS_DIR = ROOT / "results" / "metrics"
FIGURES_DIR = ROOT / "results" / "figures"

# As 3 entradas do artigo. Todas são CATEGÓRICAS: mesmo as "_encoded" são só
# códigos (departamento 26 não é "maior" que o 3).
FEATURES = ["mid_term_class", "faculty_encoded", "department_encoded"]
FEATURE_LABELS = {"mid_term_class": "Midterm (faixa)", "faculty_encoded": "Faculdade", "department_encoded": "Departamento"}
TARGET = "final_class"  # 4 classes de nota final

N_FOLDS = 10           # folds da validação cruzada principal
INNER_FOLDS = 3        # folds INTERNOS usados pela busca de parâmetros (passo 3)
SEEDS = (42, 7, 123)   # 3 sorteios diferentes dos folds

# Valores do artigo (Tabela 14, SVM), só para referência nos gráficos
PAPER = {"accuracy": 0.735, "precision": 0.735, "recall": 0.735, "f1": 0.704, "auc": 0.804}

# --- Espaço de busca do passo 3 (C e gamma ficam em escala logarítmica) ---
LOG_C_RANGE = (-1.0, 2.0)   # C de 10^-1 = 0,1  até 10^2 = 100
LOG_G_RANGE = (-3.0, 0.0)   # gamma de 10^-3 = 0,001 até 10^0 = 1
GRID_C = [0.1, 0.3, 1, 3, 10, 30]          # 6 valores de C
GRID_G = [0.003, 0.01, 0.03, 0.1, 0.3]     # 5 valores de gamma  -> 6 x 5 = 30 combinações
PSO_PARTICLES, PSO_ITERS = 10, 10          # 10 partículas andando por 10 iterações
GA_POP, GA_GEN = 10, 10                    # população de 10, durante 10 gerações
# Métrica que a busca maximiza: a acurácia (CA), a mesma com que comparamos com o artigo.
# (O recall ponderado é igual à acurácia; o F1 ponderado dá resultado quase igual aqui.)
OPT_OBJECTIVE = "accuracy"


# ---------------------------------------------------------------------------
# FUNÇÕES BÁSICAS (usadas por todos os passos)
# ---------------------------------------------------------------------------

def to_str(d):
    """Converte as colunas para texto.
    O category_encoders ignora colunas numéricas (inteiras) sem avisar, então
    para ele funcionar precisamos entregar as categorias como texto."""
    return d.astype(str)


def make_encoder(name, cols=None):
    """Monta o 'tradutor' de categorias para números.

    - onehot:    1 coluna 0/1 por categoria (é o que o Orange faz, e o nosso padrão)
    - ordinal:   mantém o código como número (1, 2, 3...) -> impõe uma ordem falsa
    - target:    troca a categoria pela proporção de cada classe final naquele grupo
    - frequency: troca a categoria pela frequência dela na base
    - binary:    escreve o código em binário, 1 coluna por bit
    """
    cols = cols or FEATURES
    onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    # (frequency e binary precisam que as colunas cheguem como texto)
    as_text = lambda enc: Pipeline([("s", FunctionTransformer(to_str, feature_names_out="one-to-one")), ("e", enc)])
    encoders = {
        "onehot": onehot,
        "ordinal": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
        # O TargetEncoder usa a resposta, mas faz validação cruzada interna sozinho
        # para não vazar a resposta do próprio aluno.
        "target": TargetEncoder(target_type="multiclass", random_state=0),
        "frequency": as_text(ce.CountEncoder(normalize=True)),
        "binary": as_text(ce.BinaryEncoder(handle_unknown="value")),
    }
    return ColumnTransformer([("enc", encoders[name], cols)])


def make_svm(encoder="onehot", sampler=None, C=1.0, gamma="scale", probability=True, cols=None):
    """Monta o pipeline completo: encoder -> (SMOTE opcional) -> padronização -> SVM.

    Com os valores padrão (onehot, sem SMOTE, C=1, gamma='scale') este é
    EXATAMENTE o SVM da replicação. Cada passo muda só uma peça dele.

    probability=True faz o SVM calcular probabilidades (necessárias para o AUC),
    mas deixa o treino mais lento; a busca de parâmetros usa False para ganhar tempo.
    """
    steps = [("prep", make_encoder(encoder, cols))]
    if sampler is not None:
        # O SMOTE entra DEPOIS do encoder (ele precisa de números) e ANTES do SVM.
        # Dentro do pipeline, ele só é aplicado nos dados de treino.
        steps.append(("sampler", sampler))
    steps += [
        ("scale", StandardScaler()),  # deixa todas as colunas na mesma escala (o SVM usa distâncias)
        ("svm", SVC(C=C, gamma=gamma, probability=probability, random_state=42)),
    ]
    return ImbPipeline(steps)


def load_data(path):
    df = pd.read_csv(path)
    return df[FEATURES], df[TARGET].values


def metrics_from(y, proba):
    """Calcula as métricas a partir das probabilidades de TODOS os alunos.

    A classe prevista é a de maior probabilidade. As métricas 'weighted'
    ponderam cada classe pelo seu tamanho (como o Orange faz).
    O recall macro dá o MESMO peso às 4 classes, então enxerga as classes
    pequenas (as de risco), que a acurácia esconde.
    """
    pred = proba.argmax(axis=1) + 1  # classes vão de 1 a 4
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, average="weighted", zero_division=0),
        "recall": recall_score(y, pred, average="weighted"),
        "f1": f1_score(y, pred, average="weighted"),
        "auc": roc_auc_score(y, proba, multi_class="ovr", average="weighted"),
        "recall_macro": recall_score(y, pred, average="macro"),
        "pred_class1": int((pred == 1).sum()),  # quantos alunos o modelo previu como classe 1
        "pred_class2": int((pred == 2).sum()),  # idem classe 2 (reais: 38 e 154)
    }


def cross_val(X, y, make_model, seed):
    """Validação cruzada de 10 folds: cada aluno é previsto UMA vez, por um
    modelo que não o viu no treino. Guardamos as probabilidades de todos."""
    proba = np.zeros((len(y), 4))
    for tr, te in StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed).split(X, y):
        modelo = make_model().fit(X.iloc[tr], y[tr])   # treina só com o treino do fold
        proba[te] = modelo.predict_proba(X.iloc[te])    # prevê o fold de teste
    return metrics_from(y, proba)


def mean_over_seeds(X, y, make_model):
    """Repete a validação com 3 seeds e devolve a média de cada métrica."""
    runs = [cross_val(X, y, make_model, s) for s in SEEDS]
    return {k: round(float(np.mean([r[k] for r in runs])), 3) for k in runs[0]}


def show(title, res):
    print(
        f"  {title:34s}"
        f"CA={res['accuracy']:.3f}  F1={res['f1']:.3f}  AUC={res['auc']:.3f}  recall_macro={res['recall_macro']:.3f}"
        f"  previu cl1={res['pred_class1']:.0f} cl2={res['pred_class2']:.0f}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# PASSO 1 - SMOTE
# ---------------------------------------------------------------------------

def stage_smote(X, y):
    """A base é desbalanceada (38 / 154 / 1016 / 646). O SMOTE cria alunos
    'sintéticos' das classes pequenas, misturando alunos parecidos que já
    existem, para o modelo ter mais o que aprender sobre elas.

    k_neighbors=3 porque a classe 1 tem poucos alunos (o padrão, 5, é arriscado).
    Compara 3 técnicas; o SMOTE padrão é o resultado oficial do passo.
    (SMOTENC não se aplica: ele exige ao menos uma variável numérica e as
    nossas 3 são todas categóricas.)
    """
    print("\n[1] SMOTE (aplicado só no treino de cada fold)", flush=True)
    samplers = {
        "SMOTE": lambda: SMOTE(random_state=0, k_neighbors=3),
        "BorderlineSMOTE": lambda: BorderlineSMOTE(random_state=0, k_neighbors=3),  # foca nos exemplos de fronteira
        "RandomOverSampler": lambda: RandomOverSampler(random_state=0),             # só repete alunos, não inventa
    }
    out = {}
    for name, factory in samplers.items():
        out[name] = mean_over_seeds(X, y, lambda f=factory: make_svm(sampler=f()))
        show(name, out[name])
    return out


# ---------------------------------------------------------------------------
# PASSO 2 - ENCODERS
# ---------------------------------------------------------------------------

def stage_encoders(X, y):
    """Troca SÓ o jeito de transformar categorias em números. O resto do
    pipeline (SVM RBF, C=1, padronização) fica igual ao da replicação."""
    print("\n[2] Encoders (SVM RBF, C=1, gamma=scale)", flush=True)
    out = {}
    for name in ["onehot", "ordinal", "target", "frequency", "binary"]:
        out[name] = mean_over_seeds(X, y, lambda n=name: make_svm(encoder=n))
        show(name, out[name])
    return out


# ---------------------------------------------------------------------------
# PASSO 3 - OTIMIZAÇÃO DE C E GAMMA (GridSearch, PSO e Algoritmo Genético)
# ---------------------------------------------------------------------------
# C     = quanto o SVM pune erros no treino (alto = tenta não errar nenhum, pode decorar)
# gamma = raio de influência de cada aluno (alto = fronteira mais recortada)
#
# Os 3 métodos procuram o melhor par (C, gamma). Para saber se um par é bom,
# todos usam a MESMA função: inner_score (abaixo).

def inner_score(X, y, C, gamma, seed=0):
    """Nota de um par (C, gamma): treina o SVM com esse par e mede a
    acurácia em uma validação cruzada de 3 folds (só dentro do treino)."""
    # probability=False: a acurácia só usa a classe prevista. Com True o SVC faria uma validação
    # interna extra de 5 folds (calibração), ~5x mais lento. Na avaliação final usamos True (o AUC precisa).
    model = make_svm(C=C, gamma=gamma, probability=False)
    cv = StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=seed)
    return cross_val_score(model, X, y, cv=cv, scoring=OPT_OBJECTIVE).mean()


def search_grid(X, y):
    """GridSearch: testa TODAS as combinações da tabela (6 x 5 = 30)."""
    best = (-1, None)
    for C in GRID_C:
        for g in GRID_G:
            s = inner_score(X, y, C, g)
            if s > best[0]:
                best = (s, (C, g))
    return best[1]


def search_pso(X, y, seed=0):
    """PSO (enxame de partículas): cada partícula é um par (C, gamma). A cada
    iteração ela se move puxada pela melhor posição que ela mesma já viu e
    pela melhor do grupo todo."""
    cache = {}  # evita recalcular pares repetidos

    def objective(positions):
        # O PSO MINIMIZA, então o custo é 1 - nota.
        costs = []
        for p in positions:
            key = (round(float(p[0]), 3), round(float(p[1]), 3))
            if key not in cache:
                # as posições estão em log10, por isso 10 ** valor
                cache[key] = 1 - inner_score(X, y, 10 ** key[0], 10 ** key[1])
            costs.append(cache[key])
        return np.array(costs)

    np.random.seed(seed)
    bounds = (np.array([LOG_C_RANGE[0], LOG_G_RANGE[0]]), np.array([LOG_C_RANGE[1], LOG_G_RANGE[1]]))
    # c1 = puxão para a melhor posição da própria partícula, c2 = puxão para a melhor do grupo,
    # w = inércia (o quanto ela mantém a direção que já vinha)
    opt = ps.single.GlobalBestPSO(
        n_particles=PSO_PARTICLES, dimensions=2, options={"c1": 1.5, "c2": 1.5, "w": 0.7}, bounds=bounds
    )
    _, pos = opt.optimize(objective, iters=PSO_ITERS, verbose=False)
    return 10 ** pos[0], 10 ** pos[1]


def search_ga(X, y, seed=0):
    """Algoritmo genético: uma população de pares (C, gamma). Os melhores
    'se reproduzem' (cruzamento), sofrem pequenas mutações e os piores somem."""
    import random

    # Cria os tipos do DEAP (precisa ser aqui dentro, porque esta função roda
    # em processos paralelos separados).
    if not hasattr(creator, "IndividualSVM"):
        creator.create("FitnessMaxSVM", base.Fitness, weights=(1.0,))  # queremos MAXIMIZAR a nota
        creator.create("IndividualSVM", list, fitness=creator.FitnessMaxSVM)

    random.seed(seed)
    cache = {}

    def evaluate(ind):
        key = (round(ind[0], 3), round(ind[1], 3))
        if key not in cache:
            cache[key] = inner_score(X, y, 10 ** key[0], 10 ** key[1])
        return (cache[key],)

    def clip(ind):
        # impede que a mutação leve C ou gamma para fora do espaço de busca
        ind[0] = min(max(ind[0], LOG_C_RANGE[0]), LOG_C_RANGE[1])
        ind[1] = min(max(ind[1], LOG_G_RANGE[0]), LOG_G_RANGE[1])
        return ind

    toolbox = base.Toolbox()
    toolbox.register("attr_c", random.uniform, *LOG_C_RANGE)   # sorteia um log10(C)
    toolbox.register("attr_g", random.uniform, *LOG_G_RANGE)   # sorteia um log10(gamma)
    toolbox.register("individual", tools.initCycle, creator.IndividualSVM, (toolbox.attr_c, toolbox.attr_g), n=1)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", evaluate)
    # Operadores e taxas são valores usuais da literatura/exemplos do DEAP (não foram ajustados).
    toolbox.register("mate", tools.cxBlend, alpha=0.3)                       # cruzamento blend: filho entre os pais (genes reais)
    toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=0.4, indpb=0.5)  # mutação: pequeno ruído
    toolbox.register("select", tools.selTournament, tournsize=3)             # seleção: torneio de 3 (não depende da escala do fitness, que aqui varia pouco)

    pop = toolbox.population(n=GA_POP)
    for ind in pop:
        clip(ind)
    hof = tools.HallOfFame(1)  # guarda o melhor indivíduo já visto
    for _ in range(GA_GEN):
        for ind in pop:
            ind.fitness.values = evaluate(ind)
        hof.update(pop)
        # seleciona, cruza (70%) e muta (30%) para gerar a próxima geração
        offspring = algorithms.varAnd(list(map(toolbox.clone, toolbox.select(pop, len(pop)))), toolbox, cxpb=0.7, mutpb=0.3)
        for ind in offspring:
            clip(ind)
            del ind.fitness.values
        pop = offspring
        pop[0] = toolbox.clone(hof[0])  # elitismo: o melhor sempre sobrevive
    for ind in pop:
        ind.fitness.values = evaluate(ind)
    hof.update(pop)
    return 10 ** hof[0][0], 10 ** hof[0][1]


SEARCHES = {"GridSearch": search_grid, "PSO": search_pso, "AlgoritmoGenetico": search_ga}


def outer_fold(X, y, tr, te, method):
    """Um fold da validação cruzada ANINHADA:
      1) a busca (grid, PSO ou AG) roda SÓ no treino deste fold;
      2) o melhor par encontrado treina um SVM com todo o treino;
      3) esse SVM é testado no fold de teste, que a busca nunca viu.
    Se a busca visse o teste, o resultado ficaria otimista."""
    Xtr, ytr = X.iloc[tr].reset_index(drop=True), y[tr]
    C, g = SEARCHES[method](Xtr, ytr)
    proba = make_svm(C=C, gamma=g).fit(Xtr, ytr).predict_proba(X.iloc[te])
    return te, proba, C, g


def stage_optimization(X, y):
    print("\n[3] Otimização de C e gamma (CV aninhada: busca só no treino de cada fold)", flush=True)
    out = {}
    for method in SEARCHES:
        t = time.time()
        folds = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=42).split(X, y))
        # os 10 folds rodam em paralelo (2 processos) para ganhar tempo
        res = Parallel(n_jobs=2)(delayed(outer_fold)(X, y, tr, te, method) for tr, te in folds)
        proba = np.zeros((len(y), 4))
        for te, p, _, _ in res:
            proba[te] = p
        m = {k: round(float(v), 3) for k, v in metrics_from(y, proba).items()}
        m["C_medio"] = round(float(np.mean([r[2] for r in res])), 3)       # C médio escolhido nos 10 folds
        m["gamma_medio"] = round(float(np.mean([r[3] for r in res])), 4)   # gamma médio escolhido
        out[method] = m
        show(method, m)
        print(f"     C médio={m['C_medio']}  gamma médio={m['gamma_medio']}  ({time.time() - t:.0f}s)", flush=True)

    # Só para informar: o melhor par de cada método usando a base inteira
    full = {}
    for method, fn in SEARCHES.items():
        C, g = fn(X, y)
        full[method] = {"C": round(float(C), 3), "gamma": round(float(g), 4)}
    out["melhores_parametros_base_completa"] = full
    print("     melhores parâmetros (base toda):", full, flush=True)
    return out


# ---------------------------------------------------------------------------
# PASSO 4 - SHAP (explicabilidade)
# ---------------------------------------------------------------------------

def stage_ablation(X, y):
    """Confere o SHAP por outro caminho: treina o SVM usando só UMA variável
    (ou duas) e vê quanto de informação cada uma carrega sozinha."""
    print("\n[4a] Ablação: quanto cada variável carrega de informação", flush=True)
    subsets = {
        "so_midterm": ["mid_term_class"],
        "so_faculdade": ["faculty_encoded"],
        "so_departamento": ["department_encoded"],
        "midterm+departamento": ["mid_term_class", "department_encoded"],
        "as_3_variaveis": FEATURES,
    }
    out = {}
    for name, cols in subsets.items():
        out[name] = mean_over_seeds(X[cols], y, lambda c=cols: make_svm(cols=c))
        show(name, out[name])
    return out


def stage_shap(X, y):
    """SHAP responde: 'para esta previsão, quanto cada variável empurrou a
    probabilidade de cada classe?'. Ele testa o modelo com e sem cada variável,
    em todas as combinações, e mede quanto a probabilidade muda.

    O SVM não é um modelo que se 'abre' (como uma árvore), então usamos o
    KernelExplainer, que o trata como caixa-preta. Explicamos as 3 variáveis
    ORIGINAIS (não as colunas one-hot) para o resultado ser legível.
    """
    print("\n[4b] SHAP (SVM da replicação, explicando as 3 variáveis originais)", flush=True)
    model = make_svm().fit(X, y)  # SVM da replicação, treinado com a base toda
    rng = np.random.RandomState(0)
    background = X.iloc[rng.choice(len(X), 100, replace=False)]  # alunos de referência ("sem a variável")
    sample = X.iloc[rng.choice(len(X), 200, replace=False)]      # alunos que vamos explicar
    explainer = shap.KernelExplainer(lambda d: model.predict_proba(pd.DataFrame(d, columns=FEATURES)), background)
    values = np.array(explainer.shap_values(sample, nsamples="auto", silent=True))
    if values.shape[0] == len(sample):  # ajusta o formato conforme a versão da biblioteca
        values = np.transpose(values, (2, 0, 1))
    # Média do valor ABSOLUTO: o tamanho médio da influência, sem importar o sinal.
    # Ex.: 0,12 = em média a variável muda em 12 pontos percentuais a probabilidade da classe.
    mean_abs = np.abs(values).mean(axis=1)
    table = {f"classe_{c + 1}": {FEATURES[j]: round(float(mean_abs[c, j]), 4) for j in range(3)} for c in range(4)}
    overall = {FEATURES[j]: round(float(mean_abs[:, j].mean()), 4) for j in range(3)}
    for c, row in table.items():
        print(f"  {c}: " + "  ".join(f"{k}={v:.4f}" for k, v in row.items()), flush=True)
    print("  média das classes:", overall, flush=True)
    save_shap_figure(mean_abs, FIGURES_DIR / "svm_shap_importance.png")
    return {"mean_abs_shap_por_classe": table, "mean_abs_shap_geral": overall, "amostra_explicada": len(sample)}


# ---------------------------------------------------------------------------
# GRÁFICOS
# ---------------------------------------------------------------------------

def save_shap_figure(mean_abs, path):
    labels = [FEATURE_LABELS[f] for f in FEATURES]
    x = np.arange(len(FEATURES))
    colors = ["#c0504d", "#e9a15a", "#1f5f84", "#4a8f5e"]
    width = 0.2
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for c in range(4):
        ax.bar(x + (c - 1.5) * width, mean_abs[c], width, label=f"Classe {c + 1}", color=colors[c])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Média do |SHAP| (impacto na probabilidade)")
    ax.set_title("SVM: importância das variáveis por classe (SHAP)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_comparison_figure(results, path):
    """Compara a replicação (azul) com a melhor opção de cada passo (laranja)."""
    rows = [
        ("Replicação\n(one-hot)", results["encoders"]["onehot"]),
        ("SMOTE", results["smote"]["SMOTE"]),
        ("Target\nencoder", results["encoders"]["target"]),
        ("GridSearch", results["optimization"]["GridSearch"]),
        ("PSO", results["optimization"]["PSO"]),
        ("Algoritmo\ngenético", results["optimization"]["AlgoritmoGenetico"]),
    ]
    panels = [("accuracy", "Acurácia (CA)"), ("auc", "AUC"), ("recall_macro", "Recall macro (média por classe)")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    for ax, (key, title) in zip(axes, panels):
        vals = [r[1][key] for r in rows]
        colors = ["#1f5f84"] + ["#e9a15a"] * (len(rows) - 1)
        bars = ax.bar(range(len(rows)), vals, color=colors)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, f"{b.get_height():.3f}", ha="center", fontsize=7)
        if key in PAPER:  # linha tracejada com o valor do artigo
            ax.axhline(PAPER[key], color="#666", ls="--", lw=1, label=f"Artigo ({PAPER[key]:.3f})")
            ax.legend(loc="lower right", fontsize=8)
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels([r[0] for r in rows], fontsize=7)
        ax.set_ylim(0, 1)
        ax.set_title(title)
    fig.suptitle("SVM: replicação x melhorias da parte 2", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# PROGRAMA PRINCIPAL: roda os passos na ordem e salva tudo
# ---------------------------------------------------------------------------

def main(path=DATA_PATH):
    X, y = load_data(path)
    print(f"Dados: {X.shape} | classes: {np.bincount(y)[1:].tolist()} | média de {len(SEEDS)} divisões de folds ({N_FOLDS}-fold)")
    print("Artigo (SVM):", PAPER, flush=True)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    results = {}
    results["smote"] = stage_smote(X, y)                    # passo 1
    results["encoders"] = stage_encoders(X, y)              # passo 2
    results["optimization"] = stage_optimization(X, y)      # passo 3
    results["ablacao_variaveis"] = stage_ablation(X, y)     # passo 4 (conferência)
    results["shap"] = stage_shap(X, y)                      # passo 4

    out = {
        "model": "SVM (SVC, kernel RBF)",
        "n_folds": N_FOLDS,
        "seeds": list(SEEDS),
        "metric_aggregation": "probabilidades de todos os folds juntas; média de 3 divisões de folds (otimização: 1 divisão, CV aninhada)",
        "features": FEATURES,
        "target": TARGET,
        "article_reference": PAPER,
        "results": results,
    }
    with open(METRICS_DIR / "svm_improvements.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    save_comparison_figure(results, FIGURES_DIR / "svm_improvements_comparison.png")
    print(f"\nResultados salvos em {METRICS_DIR}")
    print(f"Gráficos salvos em {FIGURES_DIR}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DATA_PATH)