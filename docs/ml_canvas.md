# ML Canvas — Intenção de Compra (Online Shoppers)

Modelo de [Louis Dorard](https://www.louisdorard.com/machine-learning-canvas) (10 blocos).
Cada bloco aponta para a **evidência** que o sustenta: seções do notebook
[`notebooks/01_eda_baseline.ipynb`](../notebooks/01_eda_baseline.ipynb) (EDA + baseline),
arquivos do repositório ou artefatos do MLflow.

Versão visual: [`ml_canvas.html`](ml_canvas.html) · Ficha do modelo: [`model_card.md`](model_card.md)

---

## 1. Proposta de valor

**Quem usa:** equipe de marketing/CRM de um e-commerce.

**Problema:** só **15,5%** das sessões terminam em compra, e a loja só descobre quem não
comprou depois que a visita acabou. Toda ação comercial é igual para todos: o mesmo cupom e o
mesmo remarketing, inclusive para quem já ia comprar.

**Valor entregue:** uma **probabilidade de compra por sessão**, servida por uma API REST, que
permite **priorizar** remarketing e ofertas para quem tem mais chance de converter e identificar
sessões com risco de abandono. Com o modelo padrão, **84 de cada 100 compradores** são
identificados.

> Evidência: notebook, seção 2 (taxa de 15,5%) e seção 6 (recall 0,840).

## 2. Fontes de dados

- Dataset público **UCI Online Shoppers Purchasing Intention**: 12.330 sessões de um único
  e-commerce, ao longo de 1 ano, 17 *features* + alvo `Revenue`.
- Arquivo `data/raw/online_shoppers_intention.csv`, **versionado com DVC**
  (MD5 `cc6ec1db03b4f10f8de52c56ff48b085`).
- Em produção: os mesmos indicadores viriam do Google Analytics / logs de navegação da loja.

> Evidência: notebook, seção 1 (MD5 confere com o `.dvc`, 0 nulos); `data/raw/*.csv.dvc`.

## 3. Tarefa de previsão

- **Tipo:** classificação binária.
- **Entrada:** uma sessão de navegação (17 colunas, sem `Revenue`).
- **Saída:** probabilidade de compra e decisão com **limiar 0,4**. Na API:
  `"Vai comprar"` / `"Nao vai comprar"`.
- **Classe positiva:** sessão que termina em compra (minoritária: 15,5%).

> Evidência: notebook, seção 2; `.env.example` (`TARGET=Revenue`, `LIMIAR=0.4`);
> `api/servico.py`.

## 4. Decisões

- Sessões com predição **"Vai comprar"** (probabilidade ≥ 0,4) entram na lista de
  **remarketing / oferta prioritária**.
- Sessões com probabilidade baixa sinalizam **risco de abandono** (caso de uso registrado em
  `MODEL_USE_CASES`).
- **Custo assimétrico:** perder um comprador (falso negativo) custa mais do que oferecer um cupom
  a quem não compraria (falso positivo). Por isso o limiar fica abaixo de 0,5.
- O modelo **prioriza**, não **bloqueia**: nenhuma sessão perde atendimento ou recebe preço pior.

> Evidência: notebook, seção 6.1 (tabela de limiares 0,3 a 0,6).

## 5. Fazendo previsões

- **API REST (FastAPI)**, serviço `api` do `docker-compose.yml`:
  - ao iniciar, roda o batch uma vez (`dvc repro`: dados, treino, registro e promoção) e depois
    mantém só a API no ar;
  - carrega do **Model Registry** a versão com alias **`production`**;
  - `POST /predict` recebe **uma sessão** e devolve `predicao`, `probabilidade`,
    `versao_modelo` e `timestamp_inicializacao`; `GET /health` confirma que a API está no ar;
  - sem modelo em production → **503**; payload fora do contrato → **422**.
- **Em lote**, como biblioteca: classe `Preditor` (`model/predictor.py`), que usa a versão em
  `staging`. Até **250 mil linhas por chamada** com 0,5 CPU e 512 MB (~130 mil linhas/s).
- **Onde o modelo fica:** a fonte oficial é o Model Registry; cada treino também grava uma cópia
  local em `models/<modelo>-v<N>.joblib` (fora do Git).

> Evidência: `api/` (`servidor.py`, `servico.py`, `rotas.py`, `esquemas.py`),
> `tests/unit/test_api.py`, `model/predictor.py`; `MODEL_LIMITATIONS` no `.env.example`.

## 6. Coleta de dados

- Novos rótulos chegam naturalmente: toda sessão termina com ou sem compra (`Revenue`).
- **Lacunas a cobrir:** o dataset **não tem janeiro nem abril** e cobre um único ano → coletar
  ao menos 12 meses para capturar a sazonalidade completa. Hoje a API recusa esses meses (422).
- Cada nova extração entra em `data/raw/`, é versionada com `dvc add` e gera uma nova versão
  processada (`_v1`, `_v2`…) no estágio `preparar_dados`.

> Evidência: notebook, seção 5 (meses ausentes); `dvc.yaml`; `api/esquemas.py`.

## 7. Features

| Grupo | Colunas | Tratamento | Evidência (notebook) |
|---|---|---|---|
| Valor da página | `PageValues` | numérica | Seção 4: corr. 0,49; conversão 3,9% → 56,3% |
| Saída/rejeição | `ExitRates`, `BounceRates` | numéricas (0 a 1) | Seção 4: corr. −0,21 e −0,15 |
| Navegação | `Administrative*`, `Informational*`, `ProductRelated*` (contagem e duração) | numéricas | Seção 3: muito assimétricas |
| Calendário | `Month`, `SpecialDay`, `Weekend` | `Month` one-hot; `Weekend` → 0/1 | Seção 5: Nov 25,4% vs Fev 1,6% |
| Visitante | `VisitorType` | one-hot | Seção 5: novos 24,9% vs recorrentes 13,9% |
| Técnicas | `OperatingSystems`, `Browser`, `Region`, `TrafficType` | numéricas (códigos) | Seção 4: correlação ≈ 0 |

Implementação: `preprocessing/preprocessor.py` (`ColumnTransformer`, `handle_unknown="ignore"`).
Para Regressão Logística e MLP, o `Treinador` acrescenta um `StandardScaler`.

## 8. Construção de modelos

- **Cinco algoritmos**, escolhidos por `ALGORITMO` (padrão *Strategy*): Random Forest (padrão),
  Gradient Boosting, AdaBoost, Regressão Logística e MLP.
- **Modelo padrão:** Random Forest `rf_n75_d12` (75 árvores, profundidade 12,
  `class_weight=balanced`). Entre os algoritmos com recall ≥ 0,84, é o de melhor precisão, F1
  e PR AUC (notebook, seção 6.2).
- **Divisão:** 80/20 estratificada, semente 42.
- **Quando retreinar:** a cada `dvc repro` (batch avulso ou subida da API); cada treino vira uma
  run no MLflow, uma nova versão no Registry e uma cópia em `models/`.
- **Custo:** treino em ~1,6 s com 0,5 CPU, pico de ~340 MB, modelo de ~5 MB.
- **Ambiente:** imagem Docker endurecida e reprodutível, com sementes fixas.

> Evidência: notebook, seções 2, 3 e 6.2; `model/algoritmos.py`, `model/trainer.py`.

## 9. Avaliação offline

- **Métrica principal:** **recall** da classe "compra". **Secundárias:** precisão, F1, ROC AUC,
  PR AUC, especificidade e acurácia.
- **Baselines** (mesmo teste, limiar 0,4):

| Modelo | Acurácia | Recall | Precisão | F1 | ROC AUC | PR AUC |
|---|---|---|---|---|---|---|
| Dummy "ninguém compra" | 0,845 | 0,000 | 0,000 | 0,000 | 0,500 | 0,155 |
| Regra `PageValues > 0` | 0,869 | 0,780 | 0,555 | 0,649 | 0,833 | 0,467 |
| Árvore de decisão (prof. 5) | 0,828 | 0,861 | 0,470 | 0,608 | 0,909 | 0,639 |
| **Random Forest (padrão)** | **0,854** | **0,840** | **0,519** | **0,641** | **0,925** | **0,716** |

- **Algoritmos do projeto** (hiperparâmetros do `.env.example`):

| `ALGORITMO` | Acurácia | Recall | Precisão | F1 | ROC AUC | PR AUC |
|---|---|---|---|---|---|---|
| **`random_forest`** | **0,854** | **0,840** | **0,519** | **0,641** | **0,925** | **0,716** |
| `gradient_boosting` | 0,895 | 0,670 | 0,660 | 0,665 | 0,926 | 0,741 |
| `ada_boost` | 0,848 | 0,859 | 0,505 | 0,636 | 0,925 | 0,694 |
| `logistic_regression` | 0,785 | 0,835 | 0,406 | 0,546 | 0,896 | 0,626 |
| `mlp` | 0,839 | 0,809 | 0,489 | 0,609 | 0,912 | 0,693 |

- **Critério automático (implementado no `promotor.py`):** acurácia no teste **> 0,60** e
  melhor que a versão atual para ir a `staging`; **> 0,70** e melhor que a atual para ir a
  `production`.
- **Análise complementar (notebook):** como o dummy já tem acurácia de 0,845, os pisos de
  acurácia só barram modelos piores que um chute; a comparação com os baselines é o que mostra
  o ganho real (recall 0,840 vs 0,780 e PR AUC 0,716 vs 0,467 contra a regra `PageValues > 0`).

> Evidência: notebook, seções 6, 6.1, 6.2 e 6.3; métricas `teste_*` de cada run no MLflow.

## 10. Monitoramento (avaliação em produção)

**O que o projeto já faz**
- **MLflow Tracking:** cada treino é uma run com métricas de treino e teste, gráficos, hashes do
  dataset, commit Git, versões das bibliotecas, tempo e memória.
- **Model Registry:** cada versão guarda estágio, autor, anotação de aprovação ou rejeição e
  histórico de transições (tag `historico_transicoes`).
- **Revalidação:** a cada treino, a versão em `staging` é reavaliada nos dados de teste atuais
  antes de ir a `production`.
- **API:** `GET /health` (healthcheck do Docker) e, em cada resposta, `versao_modelo` e
  `timestamp_inicializacao`, que mostram qual versão está servindo e desde quando.

**Próximos passos (fora do escopo desta entrega)**
- Medir a conversão das sessões priorizadas vs. não priorizadas (teste A/B da campanha).
- Registrar as previsões da API e acompanhar recall, precisão e drift de `PageValues`,
  `ExitRates` e `Month` com o `Revenue` real.

> Evidência: `model/registrador.py`, `model/promotor.py`, `model/registro.py`, `api/`;
> notebook, seção 4 (risco em `PageValues`) e seção 5 (sazonalidade).
