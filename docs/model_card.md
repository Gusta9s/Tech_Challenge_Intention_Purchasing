# Model Card — `intention-purchasing-model`

Ficha do modelo no formato proposto por Mitchell et al. (2019), *Model Cards for Model
Reporting*. Versão visual: [`model_card.html`](model_card.html).
Contexto de negócio: [`ml_canvas.md`](ml_canvas.md) · Evidências:
[`notebooks/01_eda_baseline.ipynb`](../notebooks/01_eda_baseline.ipynb).

---

## 1. Detalhes do modelo

| Campo | Valor |
|---|---|
| Nome no Registry | `intention-purchasing-model` (MLflow Model Registry) |
| Versão descrita | a versão com alias **`production`**, treinada com o algoritmo padrão (run `rf_n75_d12_v<N>`, experimento `intention-purchasing-random_forest`). Cada treino cria uma nova versão; o número em uso aparece em `versao_modelo` na resposta da API |
| Tipo | Classificação binária supervisionada |
| Algoritmo | `RandomForestClassifier` (scikit-learn), dentro de um `Pipeline` com `ColumnTransformer` |
| Hiperparâmetros | `n_estimators=75`, `max_depth=12`, `class_weight="balanced"`, `random_state=42` |
| Limiar de decisão | 0,4 (`LIMIAR`) |
| Alternativas no código | Gradient Boosting, AdaBoost, Regressão Logística e MLP (`ALGORITMO` no `.env`; seção 6) |
| Autores | Gustavo de Almeida Pacheco, João Victor Menezes — FIAP, MLET, Tech Challenge Fase 2 |
| Licença | MIT |
| Onde o modelo vive | Fonte oficial: **MLflow Model Registry**. Cada treino também grava uma cópia local em `models/intention-purchasing-model-v<N>.joblib` (ignorada pelo Git) |
| Como é servido | API REST (FastAPI), `POST /predict`, com a versão em `production` |
| Rastreabilidade | cada versão guarda commit Git, hash SHA-256 do dataset e do modelo, versões das bibliotecas, log de treino e histórico de transições |

## 2. Uso pretendido

**Para que serve**
- Estimar a probabilidade de uma sessão de e-commerce terminar em compra.
- **Priorizar** remarketing e ofertas (cupons) para sessões com alta propensão.
- Identificar sessões com risco de abandono.
- Apoiar análises de funil por perfil de visitante e por mês.

**Usuários previstos:** equipes de marketing, CRM e analistas de e-commerce, por meio da API.

**Uso fora do escopo**
- **Negar atendimento, ocultar produtos ou cobrar preços diferentes** com base na previsão:
  o modelo serve para priorizar ações, não para excluir pessoas.
- Aplicar em **outra loja ou outro período** sem reavaliar: o modelo foi treinado com um único
  e-commerce durante um único ano.
- Usar a probabilidade como **certeza**: cerca de metade das sessões marcadas como "Vai comprar"
  não compra (precisão ≈ 0,52).
- Prever compras em **janeiro ou abril**, meses ausentes do treino (a API recusa esses meses).

## 3. Fatores relevantes

O desempenho pode variar conforme:
- **Mês:** a conversão vai de 1,6% (fevereiro) a 25,4% (novembro); janeiro e abril não existem
  nos dados.
- **Tipo de visitante:** visitantes novos convertem 24,9% e recorrentes 13,9%.
- **Presença de `PageValues`:** 77,9% das sessões têm `PageValues = 0`, e nelas a conversão é
  de apenas 3,9%.

## 4. Dados

### Treino e avaliação

| Item | Valor |
|---|---|
| Fonte | UCI *Online Shoppers Purchasing Intention* (público) |
| Arquivo | `data/raw/online_shoppers_intention.csv`, versionado com DVC (MD5 `cc6ec1db…ff48b085`) |
| Tamanho | 12.330 sessões, 17 *features* + alvo `Revenue` |
| Classe positiva | 1.908 compras (15,5%) |
| Qualidade | 0 nulos; 125 linhas duplicadas (mantidas) |
| Divisão | 80% treino (9.864) / 20% teste (2.466), estratificada, semente 42 |

### Pré-processamento (dentro do Pipeline)
- `Month` e `VisitorType`: one-hot (`handle_unknown="ignore"`).
- `Weekend`: booleano → 0/1.
- Demais colunas numéricas: sem transformação (modelos de árvore não precisam de escala).
  Regressão Logística e MLP recebem um `StandardScaler` adicional.

## 5. Métricas

- **Principal: recall** da classe "compra". Perder um comprador custa mais do que oferecer um
  cupom a quem não compraria.
- **Secundárias:** precisão, F1, ROC AUC, PR AUC, especificidade, acurácia, MCC e log loss.
- **Por que não acurácia:** um modelo que diz "ninguém compra" já tem 84,5% de acurácia.
- **Limiar 0,4:** abaixo de 0,5 para favorecer o recall mantendo a precisão acima de 50%.

## 6. Resultados

### Treino × teste (limiar 0,4)

| Métrica | Teste | Treino |
|---|---|---|
| **Recall** | **0,840** | 0,991 |
| Acurácia | 0,854 | 0,904 |
| Precisão | 0,519 | 0,618 |
| F1 | 0,641 | 0,761 |
| ROC AUC | 0,925 | 0,993 |
| PR AUC | 0,716 | 0,968 |
| Especificidade | 0,857 | 0,888 |
| Acurácia balanceada | 0,849 | 0,939 |
| MCC | 0,582 | 0,736 |
| Log loss | 0,295 | 0,191 |

Fonte: métricas `teste_*` e `treino_*` da run no MLflow (iguais às do README).
Custo do treino: ~1,6 s, pico de ~340 MB, modelo de ~5 MB.

### Comparação com baselines (teste, limiar 0,4)

| Modelo | Acurácia | Recall | Precisão | F1 | ROC AUC | PR AUC |
|---|---|---|---|---|---|---|
| Dummy "ninguém compra" | 0,845 | 0,000 | 0,000 | 0,000 | 0,500 | 0,155 |
| Regra `PageValues > 0` | 0,869 | 0,780 | 0,555 | 0,649 | 0,833 | 0,467 |
| Árvore de decisão (prof. 5) | 0,828 | 0,861 | 0,470 | 0,608 | 0,909 | 0,639 |
| **Random Forest (este modelo)** | **0,854** | **0,840** | **0,519** | **0,641** | **0,925** | **0,716** |

**Leitura:** a regra de uma linha `PageValues > 0` é um baseline forte e tem acurácia, precisão
e F1 um pouco maiores no limiar 0,4. O modelo ganha em **recall** (+6 compradores a cada 100) e,
principalmente, em **ROC AUC e PR AUC**: ele ordena as sessões por probabilidade, o que permite
ajustar o limiar ao orçamento da campanha. A regra só dá 0 ou 1.

### Alternativas disponíveis no código (teste, limiar 0,4)

Hiperparâmetros do `.env.example`, no mesmo Pipeline do `Treinador`:

| `ALGORITMO` | Acurácia | Recall | Precisão | F1 | ROC AUC | PR AUC |
|---|---|---|---|---|---|---|
| **`random_forest` (padrão)** | **0,854** | **0,840** | **0,519** | **0,641** | **0,925** | **0,716** |
| `gradient_boosting` | 0,895 | 0,670 | 0,660 | 0,665 | 0,926 | 0,741 |
| `ada_boost` | 0,848 | 0,859 | 0,505 | 0,636 | 0,925 | 0,694 |
| `logistic_regression` | 0,785 | 0,835 | 0,406 | 0,546 | 0,896 | 0,626 |
| `mlp` | 0,839 | 0,809 | 0,489 | 0,609 | 0,912 | 0,693 |

O Gradient Boosting tem a melhor acurácia, precisão e PR AUC, mas perde 1 em cada 3 compradores
(recall 0,670). Entre os algoritmos com recall ≥ 0,84, a Random Forest tem a melhor precisão, F1
e PR AUC, por isso é o padrão.

### Sensibilidade ao limiar (Random Forest)

| Limiar | Acurácia | Recall | Precisão | F1 |
|---|---|---|---|---|
| 0,3 | 0,822 | 0,880 | 0,462 | 0,605 |
| **0,4** | **0,854** | **0,840** | **0,519** | **0,641** |
| 0,5 | 0,872 | 0,770 | 0,563 | 0,650 |
| 0,6 | 0,886 | 0,709 | 0,616 | 0,659 |

## 7. Limitações conhecidas

**Dados**
- Um único e-commerce, um único ano e só 10 meses (sem janeiro e abril); sem validação temporal.
- Possível **vazamento em `PageValues`**: segundo a documentação do dataset, ele é calculado a
  partir de páginas visitadas antes de uma transação. Em tempo real o valor é parcial; o
  desempenho em produção pode ser menor que o medido aqui.

**Modelo**
- **Sobreajuste:** recall de 0,991 no treino contra 0,840 no teste.
- **Precisão ≈ 0,52:** cerca de metade das sessões previstas como compra não compra.

**Contrato de entrada pela API** (`api/esquemas.py`, testado)
- Exige as 17 colunas, sem `Revenue`; campo faltando → **422**. Campos extras são ignorados.
- `Month` só aceita os 10 meses do treino (`Jan` e `Apr` → 422); `VisitorType` só aceita
  `Returning_Visitor`, `New_Visitor` e `Other`.
- Contagens e durações não podem ser negativas; `BounceRates`, `ExitRates` e `SpecialDay` ficam
  entre 0 e 1. Fora disso → 422.
- **Não há limite superior** para durações, `PageValues` e códigos técnicos: valores extremos
  (ex.: `PageValues=1e12`, `Browser=999`) são aceitos e geram probabilidade sem aviso.
- Uma sessão por chamada.

**Contrato de entrada no uso em lote** (`Preditor`, sem a validação da API)
- Coluna faltando gera erro; colunas extras e ordem diferente são aceitas.
- `Weekend` precisa ser booleano ou 0/1 (texto `"True"`/`"False"` falha); lote vazio falha.
- Mês ou `VisitorType` novos são ignorados no one-hot e valores negativos ou extremos geram
  probabilidade sem aviso.

**Escala** (0,5 CPU e 512 MB)
- Em lote: ~130 mil linhas/s; até 250 mil linhas por chamada (pico de 473 MB); 1 milhão já usa
  swap e 1,5 milhão é encerrado por falta de memória.

**Processo**
- A promoção automática usa **acurácia** (> 0,60 para staging e > 0,70 para production, além de
  ser melhor que a versão atual). Como o baseline "ninguém compra" já tem 0,845, esses pisos
  só barram modelos piores que um chute; o ganho real do modelo é medido pela comparação com os
  baselines (seção 6).
- A API carrega a versão em `production` **só na inicialização** (`timestamp_inicializacao`).
  Um treino avulso que promova outra versão só passa a ser servido depois que a API reiniciar.
- Cada subida do serviço `api` roda o batch (`dvc repro`) antes de servir, então cria uma nova
  run e uma nova versão no Registry.
- O `Preditor` (uso em lote) carrega a versão em **`staging`**. Quando a versão sobe direto para
  `production`, o alias `staging` fica vazio e o `Preditor` só funciona depois que um novo treino
  colocar uma versão em `staging`.

## 8. Considerações éticas

- **Sem dados pessoais:** o dataset não tem nome, e-mail, idade, gênero ou localização precisa
  (`Region` é um código anônimo). Não há atributos sensíveis para auditar viés diretamente.
- **Viés indireto:** `Region`, `Browser` e `OperatingSystems` podem se correlacionar com renda ou
  localização. Usar o modelo para **diferenciar preço ou atendimento** pode gerar tratamento
  desigual; por isso esse uso está fora do escopo.
- **Transparência:** a importância das *features* é registrada em cada run
  (`importancia_features.csv`) e pode ser explicada ao time de negócio.
- **Privacidade:** em produção, os dados de navegação devem seguir a LGPD (consentimento de
  cookies e finalidade declarada).
- **Segurança:** o MLflow não tem autenticação e fica publicado só em `localhost`; a API é
  publicada em todas as interfaces, então em rede compartilhada deve ficar atrás de um proxy com
  autenticação/TLS.

## 9. Evoluções futuras (fora do escopo desta entrega)

1. Usar o **recall** também como critério de promoção no Registry.
2. Validar `PageValues` com dados coletados **durante** a sessão antes de usar em tempo real.
3. Coletar ao menos 12 meses de dados e fazer validação temporal (treinar no passado, testar no
   futuro).
4. Definir limites superiores para as entradas da API.
5. Reduzir o sobreajuste da Random Forest e reavaliar as alternativas no MLflow.
6. Registrar as previsões da API e monitorar recall, precisão e drift de `PageValues`,
   `ExitRates` e `Month`.

## 10. Requisitos de infraestrutura

- Python 3.14 com as dependências do `pyproject.toml`, incluindo FastAPI e Uvicorn (versões das
  bibliotecas do modelo gravadas nas tags `env.*` e `dependencias`).
- Mínimo de **0,5 CPU e 512 MB** (≈ 290 MB só para carregar MLflow e modelo); modelo
  serializado de ~5 MB. O container da API usa esses mesmos limites (`TREINAMENTO_*`).
- Acesso ao servidor MLflow (Model Registry) para baixar a versão.
- API na porta `API_PORT` (8000).

## 11. Como usar

**API REST** (forma principal)
- `GET /health` → `{"status": "ok"}`.
- `POST /predict` com **uma sessão** em JSON (17 campos, sem `Revenue`) → `predicao`
  (`"Vai comprar"` / `"Nao vai comprar"`, limiar 0,4), `probabilidade`, `versao_modelo` e
  `timestamp_inicializacao`.
- Sem modelo em production → **503**; payload fora do contrato → **422**.
- Documentação interativa em `http://localhost:8000/docs`.

**Em lote** (biblioteca): classe `Preditor` (`model/predictor.py`). Recebe um `DataFrame` com as
17 colunas e devolve `vai_comprar` (0/1) e `probabilidade`, usando a versão em `staging`.

## 12. Como reproduzir

```bash
docker compose up -d --build api           # sobe o MLflow, roda o batch e serve a API
docker compose run --rm treinamento        # batch avulso: preparar_dados -> treinar_modelo
```

Métricas, gráficos e tags ficam em http://localhost:5000 (experimento
`intention-purchasing-random_forest`, modelo `intention-purchasing-model`). A API fica em
http://localhost:8000.
