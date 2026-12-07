# Melhorias na Neural Network

**Projeto:** Replicação de Yağcı (2022) — predição de desempenho acadêmico
**Responsável:** Beatriz (`@bibisouza`) — modelo: Neural Network
**Scripts:** `src/models/nn_smote.py`, `nn_encoders.py`, `nn_optimization.py`, `nn_shap.py` (e `nn_common.py`)

---

## 0. Resumo

| Melhoria | O que foi feito | Resultado principal |
|---|---|---|
| SMOTE | SMOTEN (para dados categóricos) dentro de cada fold de treino | Melhora a detecção das classes raras (recall da classe 1: 26% → 42%; classe 2: 8% → 42%), ao custo de ~6 p.p. de acurácia |
| Encoders | One-Hot, Ordinal, Target e Frequency | Sem diferença relevante (acurácia entre 0,697 e 0,710) |
| Otimização | GridSearch e PSO, com validação aninhada | Ganho marginal (GridSearch +0,009 no F1 macro); PSO não superou o modelo base |
| SHAP | Explicação no nível das 3 variáveis originais | A nota do mid-term é o principal determinante das classes extremas; faculdade e departamento pesam mais nas classes intermediárias e altas |

**Protocolo.** Todos os experimentos usam validação cruzada estratificada (semente 42) sobre o
dataset processado (1854 registros). O SMOTE, os encoders e a otimização são ajustados
**apenas nos dados de treino de cada fold**, para não haver vazamento. As diferenças menores
que cerca de 0,01 devem ser lidas como ruído: cada experimento foi executado uma vez, com uma
única semente.

---

## 1. SMOTE (classes desbalanceadas)

**Há desbalanceamento?** Sim. A distribuição de `final_class` é 38 / 154 / 1016 / 646 (classes
1 a 4), uma razão de 26,7 para 1 entre a maior e a menor classe. Por isso o SMOTE se aplica.

**Técnica.** As três variáveis de entrada são categóricas, então foi usado o **SMOTEN**
(variante do SMOTE para dados categóricos), em vez do SMOTE clássico, que interpola valores
numéricos. Foram testadas duas estratégias:

- **Moderado:** sobreamostra cada classe minoritária até 50% do tamanho da classe maior.
- **Total:** iguala todas as classes à maior.

**Resultados** (validação cruzada de 10 folds, One-Hot, rede com 100 neurônios):

| Experimento | Acurácia | F1 (pond.) | F1 macro | Acurácia balanceada | AUC |
|---|---|---|---|---|---|
| Sem SMOTE (base) | 0,700 | 0,678 | 0,465 | 0,456 | 0,791 |
| SMOTEN moderado | 0,642 | 0,654 | **0,506** | **0,537** | 0,775 |
| SMOTEN total | 0,578 | 0,605 | 0,470 | 0,524 | 0,770 |

**Recall por classe (classes 1, 2, 3, 4):**

| Experimento | Classe 1 | Classe 2 | Classe 3 | Classe 4 |
|---|---|---|---|---|
| Sem SMOTE | 26,3% | 8,4% | 86,6% | 61,1% |
| SMOTEN moderado | 42,1% | 41,6% | 71,2% | 59,9% |
| SMOTEN total | 39,5% | 49,4% | 53,9% | 66,9% |

**Interpretação.** O SMOTE troca acurácia geral por capacidade de detectar os alunos de nota
baixa. Sem ele, a rede quase ignora a classe 2 (acerta 8,4%) e prefere a classe 3. Com a
estratégia moderada, o F1 macro sobe de 0,465 para 0,506 e a acurácia balanceada de 0,456
para 0,537. A estratégia total vai longe demais: iguala as classes com muitos exemplos
sintéticos (a classe 1 tem só 38 alunos reais) e prejudica a classe 3, sem ganho adicional.
Como o objetivo do artigo é identificar alunos em risco, a estratégia moderada é a mais
adequada, ainda que com acurácia menor. O custo (cerca de 6 pontos de acurácia) deve ser
explicitado.

---

## 2. Outros encoders para variáveis categóricas

| Encoder | Como funciona |
|---|---|
| One-Hot (base) | Uma coluna 0/1 por categoria |
| Ordinal (Label) | Cada categoria vira um inteiro (cria uma ordem artificial) |
| Target Encoding | Cada categoria vira a proporção de cada classe-alvo (ajustado só no treino, com validação cruzada interna) |
| Frequency Encoding | Cada categoria vira sua frequência relativa |

Os encoders numéricos passam por padronização (`StandardScaler`), porque redes neurais são
sensíveis à escala.

**Resultados** (validação cruzada de 10 folds, sem SMOTE):

| Encoder | Acurácia | F1 (pond.) | F1 macro | Acurácia balanceada | AUC |
|---|---|---|---|---|---|
| One-Hot | 0,700 | 0,678 | 0,465 | 0,456 | 0,791 |
| Ordinal (Label) | 0,697 | 0,666 | 0,475 | 0,462 | 0,776 |
| Target Encoding | 0,709 | 0,680 | 0,468 | 0,453 | 0,802 |
| Frequency Encoding | 0,710 | 0,680 | 0,478 | 0,459 | 0,791 |

**Interpretação.** As quatro codificações ficam praticamente empatadas (acurácia entre 0,697 e
0,710). Isso é plausível: com apenas 134 combinações distintas de entradas, há pouca
informação para o encoder extrair. O Ordinal tem o AUC mais baixo (0,776), coerente com o
fato de impor uma ordem que não existe entre faculdades e departamentos. Target e Frequency
são ligeiramente melhores em acurácia, mas dentro do ruído. Foi mantido o One-Hot nas etapas
seguintes por ser o padrão do projeto e o mais fácil de interpretar.

---

## 3. Otimização de hiperparâmetros: GridSearch e PSO

**Modelo otimizado:** pipeline completo (SMOTEN moderado + One-Hot + MLP). Critério de
otimização: **F1 macro**, coerente com o uso do SMOTE (não é dominado pelas classes grandes).

**Métodos:**

- **GridSearch:** 18 configurações (neurônios 20/50/100 × alpha 0,0001/0,01/1,0 × ativação ReLU/tanh).
- **PSO** (Particle Swarm Optimization, biblioteca `pyswarms`): 6 partículas × 5 iterações
  (30 avaliações), explorando um espaço contínuo de 4 dimensões: neurônios (10 a 150),
  log10(alpha) (−4 a 1), ativação (ReLU/tanh) e log10 da taxa de aprendizado (−4 a −2).
  Parâmetros do enxame: c1 = c2 = 1,5, w = 0,7.

**Validação aninhada:** em cada um dos 5 folds externos, GridSearch e PSO escolhem a
configuração usando apenas o treino (3 folds internos); o fold externo só mede o resultado.
O modelo base (hiperparâmetros padrão: 100 neurônios, ReLU, alpha 0,0001) é avaliado nos
mesmos folds externos.

**Resultados** (validação aninhada 5 × 3, 200 iterações por rede):

| Método | Acurácia | F1 (pond.) | F1 macro | Acurácia balanceada | AUC |
|---|---|---|---|---|---|
| Base (padrão) | 0,659 | 0,667 | 0,502 | 0,521 | 0,775 |
| GridSearch | 0,667 | 0,674 | **0,511** | **0,539** | 0,776 |
| PSO | 0,656 | 0,664 | 0,493 | 0,513 | 0,771 |

> Os números do modelo base aqui (acurácia 0,659) diferem dos da seção 1 (0,642) porque esta
> avaliação usa 5 folds externos e 200 iterações, em vez de 10 folds e 500 iterações. A
> comparação válida é a das linhas desta tabela entre si, que usam os mesmos folds.

**Configurações escolhidas em cada fold externo:**

| Fold | GridSearch (ativação, alpha, neurônios) | PSO (neurônios, alpha, ativação, taxa de aprendizado) |
|---|---|---|
| 1 | ReLU, 1,0, 50 | 29, 0,0016, ReLU, 0,00052 |
| 2 | tanh, 0,0001, 20 | 57, 0,0064, tanh, 0,00090 |
| 3 | ReLU, 1,0, 20 | 40, 2,24, tanh, 0,00118 |
| 4 | ReLU, 1,0, 100 | 24, 0,68, tanh, 0,00072 |
| 5 | tanh, 1,0, 100 | 89, 0,22, ReLU, 0,00305 |

**Interpretação.** A otimização trouxe um ganho **marginal**: o GridSearch melhorou o F1 macro
em 0,009 e a acurácia balanceada em 0,018, e o PSO ficou ligeiramente abaixo do modelo base.
Esses ganhos estão no limite do ruído. As configurações escolhidas mudam de fold para fold, o
que indica que o desempenho é pouco sensível aos hiperparâmetros. Um padrão se repete: o
GridSearch escolheu regularização forte (alpha = 1,0) em 4 de 5 folds, sugerindo que a rede
tende a sobreajustar com tantas categorias. O PSO, com apenas 30 avaliações, teve um
orçamento pequeno para explorar um espaço contínuo; um orçamento maior poderia mudar esse
resultado, mas o ganho esperado continuaria limitado pela pouca informação das entradas.

---

## 4. Interpretabilidade com SHAP

**Modelo explicado:** SMOTEN moderado + One-Hot + rede ReLU com 100 neurônios e alpha = 1,0
(a regularização mais escolhida pelo GridSearch), treinado com todos os dados.

**Como foi feito.** O pipeline transforma as três variáveis em dezenas de colunas One-Hot,
o que tornaria a explicação difícil de ler. Por isso foi usado o `KernelExplainer` sobre um
wrapper que recebe as **três variáveis originais** e devolve as probabilidades das 4 classes.
Assim, o SHAP atribui a cada variável (e não a cada coluna One-Hot) quanto ela empurrou a
previsão. Foram explicadas 400 instâncias, com 100 amostras de referência (*background*).

**Importância média (|SHAP|) por variável e classe final:**

| Variável | Classe 1 | Classe 2 | Classe 3 | Classe 4 |
|---|---|---|---|---|
| `mid_term_class` | 0,058 | 0,034 | 0,098 | 0,112 |
| `faculty` | 0,021 | 0,083 | 0,092 | 0,120 |
| `department` | 0,021 | 0,078 | 0,066 | 0,069 |

![Importância SHAP](figures/nn_shap_importance.png)

**Efeito médio da classe do mid-term sobre cada classe final** (positivo = aumenta a
probabilidade dessa classe final):

| Mid-term \ Final | Classe 1 | Classe 2 | Classe 3 | Classe 4 |
|---|---|---|---|---|
| Classe 1 | **+0,415** | +0,101 | **−0,411** | −0,105 |
| Classe 2 | +0,132 | +0,048 | −0,028 | −0,152 |
| Classe 3 | −0,022 | −0,003 | **+0,113** | −0,088 |
| Classe 4 | −0,027 | −0,021 | −0,069 | **+0,117** |

![Efeito do mid-term](figures/nn_shap_midterm.png)

**Interpretação.**

- A **classe do mid-term** é a variável mais importante para identificar os extremos: é a mais
  relevante para a classe 1 (0,058, contra 0,021 das demais) e age na direção esperada. Um
  aluno com mid-term na classe 1 tem a probabilidade da classe final 1 aumentada em
  0,415 em média, e a da classe 3 reduzida em 0,411. Um aluno com mid-term na classe 4 tem a
  classe final 4 favorecida (+0,117).
- **Faculdade** e **departamento** pesam mais para as classes 2, 3 e 4, e a faculdade é a
  variável mais importante para a classe 4 (0,120). Isso sugere que as faculdades diferem no
  padrão de notas finais, independentemente do mid-term.
- O padrão geral é coerente: nota baixa no mid-term empurra para notas finais baixas, e nota
  alta empurra para altas.

**Ressalvas.** O SHAP explica o que o **modelo** aprendeu, não relações causais. Os efeitos de
faculdade e departamento refletem diferenças de grupo nos dados, e não uma influência
direta. Os valores são aproximações do `KernelExplainer` sobre uma amostra de 400 instâncias.

---

## 5. Limitações

- Cada experimento foi executado uma vez, com uma semente (42). Diferenças menores que ~0,01
  não são conclusivas.
- A otimização teve orçamento pequeno (18 configurações no GridSearch e 30 avaliações no PSO)
  e usou 5 folds externos, por limitação de tempo de execução.
- O SMOTE (estratégia "moderada" em 50%) e os encoders foram comparados em separado. Não
  foram testadas todas as combinações, nem o PSO sobre a escolha do encoder.
- Como no restante do projeto, o resultado de referência é a validação cruzada. Os números
  do artigo parecem ter sido obtidos avaliando no próprio treino (ver documento de
  resultados), então não são comparáveis diretamente com os daqui.

---

## 6. Como reproduzir

Instale as dependências adicionais (`requirements.txt`): `scikit-learn>=1.5`,
`imbalanced-learn`, `shap`, `pyswarms` e `matplotlib`. Com o dataset processado em
`data/processed/students_performance_processed.csv`, na raiz do projeto:

```bash
python src/models/nn_smote.py          # seção 1
python src/models/nn_encoders.py       # seção 2
python src/models/nn_optimization.py   # seção 3 (leva alguns minutos)
python src/models/nn_shap.py           # seção 4
```

Os resultados numéricos ficam em `results/metrics/` (arquivos `nn_*.json`) e as figuras do SHAP
em `results/figures/`.
