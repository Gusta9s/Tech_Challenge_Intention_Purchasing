# Tech Challenge — Intenção de Compra (Online Shoppers)

Sistema preditivo que estima, a partir do comportamento de navegação, se uma
sessão de e-commerce vai terminar em **compra**. O projeto cobre o ciclo de
MLOps completo: dados versionados (**DVC**), treino reprodutível em
**Docker**, rastreamento de experimentos e **Model Registry** (**MLflow**) com
promoção automática de modelos entre estágios.

---

## 📖 A história por trás do projeto

### O problema

Uma loja virtual recebe milhares de visitas por mês, mas só uma pequena
fração delas termina em compra. No dataset usado aqui (UCI *Online Shoppers
Purchasing Intention*), são **12.330 sessões**, das quais apenas **15,5%**
(1.908) compram. As outras 84,5% vão embora sem comprar — e a equipe só
descobre isso *depois* que a visita acabou. Sem um sinal antecipado, toda
ação comercial é genérica: o mesmo cupom, o mesmo banner e o mesmo
remarketing para todo mundo, inclusive para quem já ia comprar de qualquer
jeito.

A pergunta que motivou o projeto foi: **é possível prever, com os dados que
a plataforma já coleta (páginas visitadas, tempo em cada tipo de página,
taxas de rejeição e saída, valor da página, mês, tipo de visitante), quais
sessões têm maior probabilidade de virar compra?**

### A solução

1. **Preparação dos dados** — leitura do CSV bruto, separação de *features* e
   alvo (`Revenue`) e geração de um dataset processado e **versionado**
   (one-hot nas colunas categóricas `Month` e `VisitorType`, conversão do
   booleano `Weekend`).
2. **Modelagem** — cinco algoritmos disponíveis, escolhidos pela variável
   `ALGORITMO` (padrão *Strategy*): **Random Forest**, **Gradient Boosting**,
   **AdaBoost**, **Regressão Logística** e **MLP** (rede neural). Os dois
   últimos recebem uma etapa de padronização (`StandardScaler`) no pipeline. A divisão treino/teste é estratificada (80/20) para manter a
   proporção de compradores, e o limiar de decisão (`LIMIAR=0.4`) privilegia o
   *recall*: perder um comprador custa mais do que abordar um visitante que não
   compraria.
3. **Rastreabilidade (MLflow)** — cada treino vira uma *run* com
   hiperparâmetros, versão e hash do dataset, métricas de treino e de teste,
   gráficos (matriz de confusão, ROC, precisão×recall, importância de
   features, curva de loss), log de treino, autor, hash do commit Git, versões
   das bibliotecas, tempo e uso de recursos.
4. **Model Registry com promoção automática** — o modelo existe **somente** no
   Model Registry do MLflow (sem arquivo no volume). Depois de cada treino, uma
   classe própria valida a acurácia e decide o estágio: `staging`,
   `production`, `archived` ou `rejeitado` (regras na seção
   [Model Registry](#-model-registry-estágios-e-promoção-automática)).
5. **Reprodutibilidade (Docker + DVC)** — o treino roda em um container
   endurecido (usuário não-root, `cap_drop ALL`, imagem fixada por digest,
   sementes e threads fixas), orquestrado por um pipeline DVC com dois
   estágios.

### Os resultados

Modelo padrão (Random Forest, `rf_n75_d12`: 75 árvores, profundidade 12,
`class_weight=balanced`), avaliado no conjunto de teste (2.466 sessões que o
modelo nunca viu), com limiar 0,4:

| Métrica | Teste | Treino |
|---|---|---|
| **Acurácia** | 0,8544 | 0,9038 |
| **Recall** (compradores identificados) | 0,8403 | 0,9908 |
| **Precisão** | 0,5186 | 0,6179 |
| **F1-score** | 0,6414 | 0,7611 |
| **ROC AUC** | 0,9247 | 0,9927 |
| **PR AUC** | 0,7156 | 0,9679 |
| **Especificidade** | 0,8570 | 0,8879 |
| **Loss (log loss)** | 0,2947 | 0,1908 |

Na prática, o modelo **identifica ~84% dos compradores** e acerta ~85% de
todas as sessões. O custo está na precisão (~52%): como compradores são
minoria e o limiar favorece o recall, cerca de metade das sessões marcadas
como "vai comprar" não compra — aceitável para priorizar remarketing, mas um
limite a ter em mente. A distância entre treino e teste (recall 0,99 contra
0,84) indica algum sobreajuste da Random Forest, algo a atacar em evoluções
futuras.

As **limitações conhecidas** (contrato de entrada, categorias nunca vistas,
escala por chamada) foram medidas com testes de carga e estão gravadas em
cada versão do modelo no MLflow (tag `limitacoes_conhecidas`). Em resumo:
o dataset cobre um único ano e 10 meses (sem janeiro e abril), o modelo não
rejeita entradas fora do treino (valores extremos geram probabilidade sem
aviso) e, com 0,5 CPU e 512 MB, aguenta cerca de 250 mil linhas por chamada.

---

## 🧰 Pré-requisitos

| Ferramenta | Uso no projeto | Observação |
|---|---|---|
| **Git** | Clonar o repositório | Qualquer versão recente |
| **Docker** e **Docker Compose** | Treino, MLflow e pipeline DVC em container | Docker Desktop (Windows/macOS) ou Docker Engine + plugin Compose (Linux) |
| **Dataset bruto** | Entrada do pipeline | Já vem no clone, em `data/raw/` — veja o passo 2 |
| **Poetry** + **Python 3.14+** | Rodar testes e DVC fora do Docker | Opcional |

Para só treinar e acompanhar os resultados, **Git + Docker bastam**.

Hardware sugerido para os valores padrão do `.env`: 1,5 CPU livre e ~1,5 GB de
memória livre para os containers (MLflow 768 MB + treino 512 MB).

---

## 🚀 Instalação — do GitHub até a execução no Docker

### 1. Clonar o repositório

```bash
git clone https://github.com/Gusta9s/Tech_Challenge_Intention_Purchasing.git
cd Tech_Challenge_Intention_Purchasing
```

### 2. Conferir o dataset bruto

O dataset público *Online Shoppers Purchasing Intention* (UCI Machine Learning
Repository) já vem no repositório, em:

```
data/raw/online_shoppers_intention.csv
```

O arquivo esperado tem 12.330 linhas, 18 colunas (17 *features* + `Revenue`),
1.072.063 bytes e MD5 `cc6ec1db03b4f10f8de52c56ff48b085` (valor registrado em
`data/raw/online_shoppers_intention.csv.dvc`). Para conferir que o clone está
íntegro:

```bash
# Linux/macOS/Git Bash
md5sum data/raw/online_shoppers_intention.csv
# PowerShell
Get-FileHash data/raw/online_shoppers_intention.csv -Algorithm MD5
```

> O arquivo é copiado para dentro da imagem no `docker compose build`, então
> ele precisa estar no lugar antes do *build*. O `dvcstore/` (*remote* do DVC)
> é uma pasta local da máquina original e não vem no clone, por isso o
> `dvc pull` não é necessário: o CSV já está no repositório.

### 3. Criar e ajustar o `.env`

Todas as configurações vêm de variáveis de ambiente — não há valores fixos no
código. O `.env` é **obrigatório** (o compose falha com mensagem clara se
alguma variável faltar).

```bash
cp .env.example .env        # PowerShell: Copy-Item .env.example .env
```

> ⚠️ **Nunca** faça commit do `.env`: ele já está no `.gitignore`.

Os valores do `.env.example` funcionam em uma máquina comum (Windows, macOS ou
Linux com Docker). Os grupos abaixo são os que **provavelmente precisam de
ajuste** conforme a máquina, a rede e a política de segurança:

#### 🌐 Rede (portas e endereços)

| Variável | Padrão | O que ajustar |
|---|---|---|
| `MLFLOW_PORT` | `5000` | Troque se a porta 5000 já estiver ocupada (no macOS, o AirPlay Receiver costuma usá-la). |
| `MLFLOW_HOSTNAME` | `localhost` | **Nome** (não IP) do servidor MLflow, usado só quando você roda o código **fora** do Docker. Dentro do compose é o nome do serviço (`mlflow`), definido automaticamente. A URI `http://<nome>:<porta>` é montada em runtime. |
| `API_PORT` | `8000` | Porta da API. Ela escuta em todas as interfaces; nenhum IP é configurado no `.env`. |

> 🌐 **Nenhum IP no `.env`:** endereços de máquina não são configurados à mão.
> A API escuta em todas as interfaces e o sistema resolve o IP em runtime. Em
> **ambiente local** acesse tudo por **`localhost`**. Em **produção/testes via
> API**, use o **IP do servidor informado pelo administrador de rede**
> (ex.: `http://<IP-DO-SERVIDOR>:8000/predict`).
>
> 🔒 **Segurança do MLflow:** o servidor **não tem autenticação**. Por isso a
> UI é publicada apenas no loopback da máquina (só `localhost`) e **não** deve
> ser aberta à rede sem um proxy reverso com autenticação/TLS na frente. O
> `docker-compose.yml` também restringe os *hosts* aceitos (`--allowed-hosts`)
> a `mlflow` e `localhost`. Já a **API** é publicada em todas as interfaces
> (porta `API_PORT`): em rede compartilhada.

#### 💻 Recursos computacionais

| Variável | Padrão | O que ajustar |
|---|---|---|
| `TREINAMENTO_MEMORY` | `512m` | **Mínimo testado.** Com menos o treino é encerrado por falta de memória. Aumente ao trocar de algoritmo ou ao usar mais dados. |
| `TREINAMENTO_CPUS` / `TREINAMENTO_PIDS` | `0.5` / `64` | Reduza só se a máquina for muito limitada; mais CPU acelera o treino. |
| `MLFLOW_MEMORY` / `MLFLOW_CPUS` / `MLFLOW_PIDS` | `768m` / `1.0` / `128` | O servidor sobe com 768 MB (384 MB já dá OOM). |
| `TMPFS_SIZE` | `64m` | Área temporária em memória usada para gráficos e download do modelo. |

#### 🔐 Segurança e identidade

| Variável | Padrão | O que ajustar |
|---|---|---|
| `REGISTRY_AUTHOR` | `10001` | Autor registrado nas transições de estágio. Corresponde ao usuário (UID) do container; mantenha igual ao `USER` do `Dockerfile`. |
| `MLFLOW_TAGS` | tags do projeto | Tags `chave=valor` gravadas em cada run. |
| `ENVIRONMENT` | `development` | Use `production` em ambientes reais. |

#### 🎯 Critérios do modelo

| Variável | Padrão | Significado |
|---|---|---|
| `ALGORITMO` | `random_forest` | `random_forest`, `gradient_boosting`, `ada_boost`, `logistic_regression` ou `mlp`. |
| `MIN_ACCURACY_STAGING` | `0.60` | Acurácia que o modelo precisa **superar** para ir a *staging*. |
| `MIN_ACCURACY_PRODUCTION` | `0.70` | Acurácia que o modelo precisa **superar** para ir a *production*. |
| `LIMIAR` | `0.4` | Limiar de decisão: mais baixo = mais recall e menos precisão. |
| `RANDOM_SEED` | `42` | Semente de todo o pipeline (reprodutibilidade). |

As variáveis `RF_*`, `GB_*`, `ADA_*`, `LR_*` e `MLP_*` são os hiperparâmetros de cada
algoritmo; `MODEL_DESCRIPTION`, `MODEL_USE_CASES`, `MODEL_LIMITATIONS` e
`MODEL_INFRA_REQUIREMENTS` viram metadados de cada versão no Model Registry.

#### 🐧 Permissão da pasta de dados (Linux)

O container roda como usuário **10001** e grava os datasets processados em
`data/processed`, que é uma pasta do seu host. No Docker Desktop
(Windows/macOS) isso funciona direto; no **Linux**, crie a pasta e dê
permissão a esse usuário antes da primeira execução:

```bash
mkdir -p data/processed models
sudo chown 10001:10001 data/processed models
```

Além do Model Registry, cada treino grava uma cópia do modelo em `models/`
no host, como `<modelo>-v<N>.joblib` (ex.: `intention-purchasing-model-v1.joblib`).
A versão é a maior já existente na pasta mais um; arquivos antigos nunca são
sobrescritos. Defina a pasta em `MODELS_DIR` no `.env`.

### 4. Informar o commit Git (rastreabilidade)

O container não tem `.git`; o hash do commit é passado no *build* e aparece em
cada run do MLflow (tag `mlflow.source.git.commit`). Sem isso ele fica
`desconhecido`.

```bash
# Linux/macOS/Git Bash
export GIT_COMMIT=$(git rev-parse HEAD)
# PowerShell
$env:GIT_COMMIT = (git rev-parse HEAD)
```

### 5. Construir a imagem

```bash
docker compose build
```

A imagem usa `python:3.14` fixado por digest (builds reprodutíveis), instala
só as dependências de produção e copia apenas `src/`, `data/raw/` e o
`dvc.yaml`.

---

## ▶️ Executando com Docker (uma etapa do DVC por vez)

O container tem como ponto de entrada o `dvc repro`, e o `dvc.yaml` define
dois estágios:

| Estágio DVC | O que faz | Saída |
|---|---|---|
| `preparar_dados` | Lê o CSV bruto e grava o dataset processado como **nova versão** (`_v1`, `_v2`...) | `data/processed/` (no seu host) |
| `treinar_modelo` | Treina, avalia, registra a run no MLflow, registra o modelo no Model Registry e valida a promoção | `reports/metrics.json` (métrica do DVC) |

### 1. Subir o MLflow (uma vez)

```bash
docker compose up -d mlflow
```

Aguarde o status `healthy` (`docker compose ps`; leva até ~1 min). A interface
fica em **http://localhost:5000** (ou a porta que você definiu).

### 2. Rodar o pipeline completo

```bash
docker compose run --rm treinamento
```

Equivale a `dvc repro`: executa `preparar_dados` e depois `treinar_modelo`.

### 3. Rodar cada estágio separadamente

Os argumentos depois do nome do serviço são repassados ao `dvc repro`:

```bash
# só os dados (gera uma nova versão do dataset processado)
docker compose run --rm treinamento preparar_dados

# só o treino (usa o dataset processado já existente)
docker compose run --rm treinamento treinar_modelo

# forçar uma nova run de treino
docker compose run --rm treinamento -f treinar_modelo
```

> `treinar_modelo` é `always_changed`: **toda** execução é uma nova run no
> MLflow, mesmo sem mudança de código ou de dados. Já `preparar_dados` só
> roda de novo se o CSV ou o código dele mudarem (use `-f` para forçar).

Ao final de cada treino o log mostra as transições de estágio do modelo, por
exemplo `sem_estagio -> staging`.

### 4. Encerrar

```bash
docker compose down        # mantém o histórico (volume mlflow-data)
```

> ⚠️ `docker compose down -v` **apaga** o volume `mlflow-data`, ou seja, todo o
> histórico de runs e o Model Registry.

---

## 🌐 API REST (FastAPI)

O serviço `api` roda o **batch uma vez ao iniciar** (`dvc repro`: dados,
treino, registro e promoção) e depois mantém **só a API** no ar, servindo o
modelo que está em **production** no Model Registry.

```bash
docker compose up -d --build api     # sobe o MLflow e a API
docker compose ps                    # api fica "healthy" depois do batch
```

A API escuta em todas as interfaces, na porta `API_PORT` (`8000`):

| Ambiente | Endereço |
|---|---|
| Local | **http://localhost:8000** |
| Produção / testes via API | `http://<IP-DO-SERVIDOR>:8000`, com o IP informado pelo administrador de rede |

A documentação interativa fica em `/docs`.

| Rota | O que faz |
|---|---|
| `GET /health` | Confirma que a API subiu (`{"status": "ok"}`). |
| `POST /predict` | Prevê a intenção de compra de **uma sessão** com o modelo em production. |

```bash
# em produção troque localhost pelo IP do servidor
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "Administrative": 2, "Administrative_Duration": 40.5, "Informational": 0,
  "Informational_Duration": 0, "ProductRelated": 15,
  "ProductRelated_Duration": 600, "BounceRates": 0.01, "ExitRates": 0.03,
  "PageValues": 25.5, "SpecialDay": 0, "Month": "Nov", "OperatingSystems": 2,
  "Browser": 2, "Region": 1, "TrafficType": 2,
  "VisitorType": "Returning_Visitor", "Weekend": false}'
```

```json
{
  "predicao": "Vai comprar",
  "probabilidade": 0.5759,
  "timestamp_inicializacao": "2026-12-21T23:43:26.478491Z",
  "versao_modelo": "4"
}
```

- `predicao` usa o `LIMIAR` do `.env`; `versao_modelo` é a versão em
  production **carregada na inicialização**; `timestamp_inicializacao` é o
  momento (UTC) em que a API a carregou.
- Sem modelo em production a API sobe, `/health` responde `ok` e `/predict`
  responde **503**. Payload fora do contrato (mês inválido, taxa > 1...)
  responde **422**.
- O batch avulso continua disponível: `docker compose run --rm treinamento`.
- Fora do Docker: `poetry run python -m tech_challenge_intention_purchasing.api`.

---

## 📊 Acompanhando os resultados

### No MLflow (http://localhost:5000)

1. **Experiments → `intention-purchasing-<algoritmo>`**: uma linha por run,
   com nome descritivo (`rf_n75_d12_v3` = sigla do algoritmo, nº de árvores,
   profundidade e versão do modelo). Selecione runs e use **Compare** para
   comparar métricas.
2. Dentro de uma run:
   - **Parameters** — hiperparâmetros, `dataset_versao` e hashes SHA-256 do
     dataset;
   - **Metrics** — `treino_*` e `teste_*` (acurácia, precisão, recall, F1,
     ROC AUC, PR AUC, especificidade, MCC, loss), `tempo_treino_s`,
     `pico_memoria_mb`, `tamanho_modelo_mb`;
   - **Artifacts** — gráficos (`graficos/`), `relatorio_classificacao.txt`,
     `importancia_features.csv`, `ambiente.json`, `configuracao.json` e o log
     do treino (`logs/treino.log`);
   - **Tags** — equipe, commit Git, versões das bibliotecas (`env.*`),
     estágio do modelo e tags customizadas.
3. **Models → `intention-purchasing-model`**: versões, aliases `staging` e
   `production`, descrição, casos de uso, limitações, requisitos de
   infraestrutura e o histórico de transições (tag `historico_transicoes`).

### No DVC

O `reports/metrics.json` é gerado **dentro do container** (que é descartado
com `--rm`). Para ver as métricas do DVC, rode o pipeline e o `dvc metrics
show` no mesmo container:

```bash
docker compose run --rm --entrypoint sh treinamento -c "dvc repro && dvc metrics show"
```

Para inspecionar o grafo do pipeline:

```bash
docker compose run --rm --entrypoint dvc treinamento dag
```

Os datasets processados versionados ficam na sua máquina, em
`data/processed/online_shoppers_intention_processed_v<N>.csv`.

---

## 🏷️ Model Registry: estágios e promoção automática

Há **um único modelo registrado** (`intention-purchasing-model`). Os estágios
`staging` e `production` são *aliases* do MLflow, então cada um aponta para
**uma só versão** por vez. Todas as transições têm como autor o usuário
`10001`.

| Estágio | Significado |
|---|---|
| `staging` | Candidato à produção, em testes |
| `production` | Ativo e em uso |
| `archived` | Descontinuado, mantido para histórico e auditoria |
| `rejeitado` | Não atendeu aos critérios (ou perdeu para o modelo da última execução) |

A cada treino o mesmo passo roda **duas vezes, nesta ordem**:

1. **Modelo novo: sem estágio → staging.** Precisa ter acurácia **> 60%** e
   ser **melhor** que o modelo que já está em staging. Se o de staging tiver
   acurácia maior ou igual, ele é mantido e o novo fica só registrado
   (`rejeitado`).
2. **Modelo que já estava em staging: staging → production.** É revalidado nos
   dados de teste atuais; precisa ter acurácia **> 70%** e ser **melhor** que
   o modelo em production. Se for aprovado, o production anterior vai para
   `archived`; se o de production for igual ou melhor, o de staging é
   arquivado; se não passar de 70%, é rejeitado.

Se ainda não existe nenhum modelo em staging nem em production, o primeiro
modelo passa pelos dois passos na mesma execução. Como a acurácia é a mesma
a cada execução com os mesmos dados e sementes, execuções repetidas
alternam entre "novo modelo em staging" e "staging arquivado" — o modelo em
production só muda quando aparece um modelo estritamente melhor.

Cada transição grava na versão: estágio, autor, anotação de aprovação ou
rejeição (com o critério e as acurácias comparadas), data e histórico
completo.

---

## 🧪 Testes e execução fora do Docker (opcional)

```bash
poetry install
poetry run pytest
poetry run flake8 src
```

Para rodar o pipeline na sua máquina (com o MLflow do Docker no ar):

```bash
poetry run dvc repro            # usa o .env; MLFLOW_HOSTNAME e MLFLOW_PORT apontam para o MLflow
poetry run dvc metrics show
```

### 📓 Executando os notebooks (EDA e análise dos modelos) no VS Code

A pasta [notebooks/](notebooks/) traz a análise exploratória (EDA) e o estudo de cada algoritmo, com gráficos e tabelas renderizados direto na interface do VS Code:

| Notebook | Conteúdo |
|---|---|
| `01_eda_baseline.ipynb` | Integridade dos dados, EDA, baselines e comparação dos 5 algoritmos |
| `02` a `06_modelo_*.ipynb` | Random Forest, Gradient Boosting, AdaBoost, Regressão Logística e MLP, com e sem `StandardScaler` (curvas ROC/PR, matrizes de confusão, limiar, sobreajuste, importância das features) |

**Pré-requisitos**

- Python 3.14 e [Poetry](https://python-poetry.org/docs/#installation) instalados.
- VS Code com as extensões **Python** e **Jupyter** (da Microsoft).
- Dependências do projeto instaladas com `poetry install`. O `ipykernel` (kernel Jupyter) já faz parte do grupo `dev` do `pyproject.toml` e do `poetry.lock`, então vem junto: não é preciso instalá-lo à parte.

- O dataset `data/raw/online_shoppers_intention.csv` já está no repositório; não precisa de `dvc pull`. Os notebooks localizam a raiz do projeto sozinhos, então funcionam abertos de qualquer pasta do repositório.
- O MLflow/Docker **não** é necessário para os notebooks.

**Configurando o VS Code para usar o ambiente virtual do Poetry**

1. Peça ao Poetry para criar o ambiente dentro do projeto (fica em `.venv`, que o VS Code detecta automaticamente). Faça isso **antes** do `poetry install`:

   ```bash
   poetry config virtualenvs.in-project true
   poetry install
   ```

   Se o ambiente já existia fora da pasta, descubra o caminho com `poetry env info --path`.
2. Abra a pasta do projeto no VS Code (`File > Open Folder`).
3. Pressione `Ctrl+Shift+P`, execute **Python: Select Interpreter** e escolha o interpretador do Poetry (`.venv\Scripts\python.exe` no Windows, `.venv/bin/python` no Linux/macOS). Se ele não aparecer, use *Enter interpreter path...* e informe o caminho de `poetry env info --path`.
4. Abra um notebook em `notebooks/`. No canto superior direito clique em **Select Kernel > Python Environments** e escolha o mesmo ambiente (`.venv`, Python 3.14).

**Executando**

- Para rodar tudo, clique em **Run All** na barra do notebook; para rodar célula a célula, use `Shift+Enter`. Execute as células **na ordem**, pois as seguintes dependem das anteriores.
- Gráficos e tabelas aparecem logo abaixo de cada célula. Os notebooks já são versionados com as saídas da última execução, então também podem ser lidos sem rodar nada.
- Se o kernel não encontrar bibliotecas (`ModuleNotFoundError`), confirme que o kernel selecionado é o do `.venv` e rode `poetry install` novamente.
- Os notebooks `02` a `06` medem tempos de treino, então `tempo_s` varia um pouco entre execuções; as demais métricas são determinísticas (semente 42).

---

## 🗂️ Estrutura do projeto

```
├── data/
│   ├── raw/                  # CSV bruto (DVC: online_shoppers_intention.csv.dvc)
│   └── processed/            # datasets processados versionados (_v1, _v2...)
├── src/tech_challenge_intention_purchasing/
│   ├── app.py                # orquestra o fluxo (etapas: preparar_dados, treinar)
│   ├── config.py             # Config lida 100% do ambiente (.env)
│   ├── extract_data/
│   │   ├── data_loader.py    # leitura do CSV
│   │   └── divisao.py        # Amostra, DivisaoDados e divisao treino/teste
│   ├── preprocessing/        # separacao features/alvo e ColumnTransformer
│   ├── api/                  # API REST (FastAPI): esquemas, servico, rotas, servidor
│   ├── model/
│   │   ├── algoritmos.py     # estrategias: random forest, gradient boosting, adaboost, regressao logistica, mlp
│   │   ├── trainer.py        # monta e treina o Pipeline
│   │   ├── registrador.py    # runs, metricas, artefatos e modelo no MLflow
│   │   ├── registro.py       # versoes, aliases e tags do Model Registry
│   │   ├── promotor.py       # passos de promocao entre estagios (staging/production)
│   │   ├── metadados.py      # tags, parametros e descricoes das runs e versoes
│   │   ├── predictor.py      # predicao com o modelo em staging
│   │   ├── rastreabilidade.py# commit, hashes, ambiente, recursos
│   │   └── versionamento.py  # versoes dos datasets processados
│   └── metrics/
│       ├── evaluator.py      # metricas de avaliacao
│       ├── graficos.py       # graficos de performance
│       └── relatorio.py      # registro dos artefatos de avaliacao no MLflow
├── tests/unit/               # testes unitarios
├── dvc.yaml                  # pipeline: preparar_dados -> treinar_modelo
├── Dockerfile                # build multi-stage, usuario nao-root
├── docker-compose.yml        # servicos mlflow, api e treinamento (batch avulso)
└── .env.example              # modelo das variaveis de ambiente
```

### Padroes de codigo

- Funcoes e metodos com no maximo **20 linhas** (docstring incluida); o que
  passa disso e quebrado em partes menores, com o padrao *Strategy* onde ha
  variacao de comportamento (algoritmos, passos de promocao).
- Docstrings no padrao **numpy** em todos os modulos, classes e metodos, e
  *type hints* completos.
- Sem comentarios no codigo: a explicacao fica nas docstrings.
- Estilo e lint: `black -l 79` e `flake8`.

```bash
poetry run black -l 79 src tests
poetry run flake8 --max-line-length 79 src tests
```

---

## 🛠️ Problemas comuns

| Sintoma | Causa provável | Solução |
|---|---|---|
| `defina XXX no .env` ao subir o compose | Variável ausente no `.env` | Compare com o `.env.example` |
| `Dataset não encontrado em 'data/raw/...'` | CSV ausente ou fora do lugar | Passo 2 da instalação (confira o MD5) |
| Porta 5000 em uso | Outro serviço na porta | Troque `MLFLOW_PORT` |
| Treino encerrado sem erro (exit 137) | Falta de memória | Aumente `TREINAMENTO_MEMORY` |
| `Permission denied` em `data/processed` (Linux) | Pasta sem permissão para o UID 10001 | `sudo chown 10001:10001 data/processed` |
| Commit aparece como `desconhecido` | `GIT_COMMIT` não definido no build | Passo 4 e `docker compose build` |
| Histórico do MLflow sumiu | `docker compose down -v` | O volume `mlflow-data` guarda tudo; evite o `-v` |

---

## 📄 Licença

Distribuído sob a licença MIT — veja o arquivo [LICENSE](LICENSE).
