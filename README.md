# 🐶 MVP: recomendação inteligente de tamanho de acessórios Zee.Dog

MVP da pós-graduação em Engenharia de Software (PUC-Rio), sprint **Qualidade de Software, Segurança e Sistemas Inteligentes**.

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eduardobbrito/mvp-pucrio-engenharia-de-software/blob/main/notebooks/MVP_ZeeDog_Recomendacao_Tamanho.ipynb)

> 🎥 **Vídeo de apresentação (2min41s):** [video_apresentacao.mp4](video_apresentacao.mp4)

Desenvolvi um sistema que recomenda o **tamanho ideal** de 8 produtos da Zee.Dog (casaco, coleira e seis modelos de peitoral) a partir da **raça** e das **medidas corporais** do cão. Escolhi um modelo de *machine learning* (KNN, depois de compará-lo com Árvore de Decisão, Naïve Bayes e SVM) e o sirvo de forma embarcada numa API Flask, consumida por um front-end HTML/CSS/JS.

![Tela da aplicação](docs/app_screenshot.png)

| Resultado (conjunto de teste, 2.496 linhas) | Valor | Threshold de deploy |
|---|---|---|
| Acurácia | **95,2%** | ≥ 85% |
| F1-Macro | **0,929** | ≥ 0,80 |

---

## Estrutura do repositório

```
├── data/
│   ├── raw/                          # fontes abertas (TARIGS, AKC, Doggo, Pet Data Set) + breedSizes_zeedog.json
│   ├── racas_tarigs.csv              # 65 raças: faixas e médias de peso, altura, pescoço, costas e tórax
│   └── dataset_zeedog_racas.csv      # dataset de classificação (12.480 linhas)
├── notebooks/
│   └── MVP_ZeeDog_Recomendacao_Tamanho.ipynb   # notebook do Colab (relatório do modelo)
├── modelo/
│   ├── modelo_zeedog.pkl             # pipeline vencedor (pré-processamento + KNN)
│   ├── modelo_zeedog.sha256          # hash de integridade verificado pela API
│   ├── modelo_meta.json              # métricas e hiperparâmetros
│   └── golden_dataset.csv            # conjunto de teste usado pelo pytest
├── app/
│   ├── app.py                        # API Flask (GET /api/racas, POST /api/predict ...)
│   ├── templates/index.html
│   └── static/ (style.css, app.js)
├── analises/
│   ├── comparar_breedsizes.py        # app × tabela por raça do zeedog.com.br
│   └── comparacao_breedsizes.csv     # resultado raça a raça
├── regras_zeedog.py                  # tabelas oficiais Zee.Dog + regra de folga e desempate
├── referencia_zeedog.py              # leitura do breedSizes do site (referência externa)
├── gerar_dataset.py                  # gera os dois CSVs a partir das fontes
├── test_modelo.py                    # suíte PyTest (desempenho, ponta a ponta e segurança)
├── pyproject.toml                    # configuração do ruff (lint/format) e do pytest
├── requirements.txt
├── video_apresentacao.mp4            # vídeo de apresentação do MVP
└── README.md
```

## Instalação

O projeto roda com **Python 3.9 a 3.12** (testei com o Python 3.9 que vem no macOS). Atualize o pip antes de instalar:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Como executar

### 1. (Opcional) Regerar os datasets

```bash
python gerar_dataset.py            # 24 cães por raça, seed 42 (reprodutível)
```

### 2. Notebook no Google Colab

Link do notebook no Colab: https://colab.research.google.com/github/eduardobbrito/mvp-pucrio-engenharia-de-software/blob/main/notebooks/MVP_ZeeDog_Recomendacao_Tamanho.ipynb

Abra o link (ou clique no botão **Abrir no Colab** acima) e use **Ambiente de execução → Executar tudo** (cerca de 1 minuto). Não é preciso configurar nada: o notebook lê os dados pela URL Raw deste repositório (`REPO_RAW`), a partir de `data/dataset_zeedog_racas.csv`, `data/racas_tarigs.csv` e `data/raw/breedSizes_zeedog.json`.

### 3. Testes automatizados

```bash
pytest -v
```

Escrevi uma suíte de 40 testes que cobre:

| Grupo | O que garante |
|---|---|
| Artefatos | `modelo_zeedog.pkl` e `golden_dataset.csv` existem; hash SHA-256 confere; o modelo expõe `predict_proba` |
| **Desempenho (gate de deploy)** | Acurácia ≥ 0,85 e F1-Macro ≥ 0,80 no golden dataset, e acurácia ≥ 0,80 em **cada** produto |
| Ponta a ponta | Cão de porte pequeno e de porte grande (regra de negócio + modelo), folga de +2 cm, chamada real a `POST /api/predict` e `GET /api/racas`, referência do site Zee.Dog na resposta |
| Segurança | API rejeita SQL injection, XSS, texto em campo numérico, NaN/∞, negativos, booleanos, campos extras e payload > 4 KB; cabeçalhos de segurança presentes |

Se alguém substituir o `.pkl` por um modelo pior, os testes de threshold falham e o deploy deve ser bloqueado. (Eu validei isso: troquei pelo Naïve Bayes e 6 testes falharam, com acurácia 0,75.)

### 4. Qualidade de código (análise estática)

```bash
pip install ruff
ruff check .          # lint (pycodestyle, pyflakes, isort, bugbear, pyupgrade, pep8-naming)
ruff format --check . # formatação
```

Deixei a configuração em `pyproject.toml`; o código e o notebook passam sem avisos.

### 5. Aplicação web

```bash
python app/app.py
# abra http://127.0.0.1:5000
```

Escolha a raça (as medidas médias são preenchidas e podem ser ajustadas), o produto, e clique em **Recomendar tamanho**. A tela mostra o tamanho, a confiança do modelo, as faixas do tamanho e a probabilidade de cada tamanho, e avisa quando a regra da tabela discorda do modelo ou quando nenhum tamanho acomoda as medidas com folga. Quando a raça e o produto existem na tabela do site, a tela mostra **lado a lado** o tamanho do app e o tamanho que o zeedog.com.br indica para a raça.

#### API

| Método | Rota | Descrição |
|---|---|---|
| GET | `/api/racas` | Raças com medidas médias e faixas |
| GET | `/api/produtos` | Produtos, tamanhos e faixas de regulagem |
| POST | `/api/predict` | Recomenda o tamanho |
| GET | `/api/health` | Status do serviço e do modelo |

```bash
curl -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" \
  -d '{"tipo_produto":"peitoral_h","peso_kg":14,"altura_cm":37,"pescoco_cm":42.5,"comprimento_cm":45,"torax_cm":52}'
```

O campo `raca` é opcional (nome da raça como em `/api/racas`) e só serve para devolver `referencia_site_zeedog`, o tamanho que o site indica para a raça.

`tipo_produto` aceita: `casaco`, `coleira`, `peitoral_airmesh`, `peitoral_airmesh_ajustavel`, `peitoral_antipuxao`, `peitoral_softerwalk`, `peitoral_flyharness`, `peitoral_h`.

---

## Dados

### Fontes

Não encontrei base pública com pescoço, tórax e comprimento medidos cão a cão, então usei dados reais no nível de **raça** (TARIGS, com AKC para completar lacunas) e gerei os cães de treino por simulação dentro dessas faixas. O notebook explica isso na seção "Sobre o dataset", com o que é real, o que é simulado e o que isso significa para as métricas.

| Fonte | Uso | Cobertura |
|---|---|---|
| [TARIGS – Size table](https://tarigs.com/size-table-dog/) | Tabela principal: peso, altura, pescoço, costas e tórax | 65 raças |
| [AKC Data](https://tmfilho.github.io/akcdata/) | Altura e peso para completar "até X cm" e pesos ausentes | 63 de 65 cruzadas |
| [Doggo Dimensions](https://github.com/PizzaMyHeart/doggo-dimensions) | Comprimento/altura para conferência | 33 cruzadas |
| [Pet Data Set](https://github.com/IvanJoskic/pet-data-set) (CC BY-NC-SA 4.0) | Peso/altura médios para conferência | 4 cruzadas (base pequena) |
| `breedSizes.json` do zeedog.com.br | **Validação externa** (não entra no treino): tamanho que o site indica hoje por raça | 49 raças em comum, 6 produtos |

### Comparação com o site da Zee.Dog

Com `python analises/comparar_breedsizes.py` eu comparo, raça a raça, o tamanho do app (medidas médias da raça) com o indicado no site:

| Métrica | Resultado |
|---|---|
| Raça × produto com o mesmo tamanho | 60,1% (140 de 233) |
| Diferença de no máximo 1 tamanho | 96,1% |
| Raças com todos os produtos iguais | 18,4% (9 de 49) |
| Quando difere, app indica maior / menor | 33,0% / 6,9% |

A diferença vem da regra de +2 cm com desempate por conforto (mais conservadora) e de medidas da TARIGS que parecem altas para algumas raças; o modelo concorda com a própria regra em ~97% desses casos. Deixei de fora `stepin` e `sweater` do site, porque não correspondem ao Peitoral H nem ao Casaco.

### Regra de negócio (rótulo)

Implementei a regra em `regras_zeedog.py`, a partir das 8 tabelas oficiais da Zee.Dog:

1. Somo **+2 cm** de folga a cada medida corporal.
2. Um tamanho é compatível se **todas** as medidas exigidas pelo produto cabem nas faixas.
3. Entre os compatíveis, escolho o de **maior conforto**: a medida fica mais perto do centro da regulagem (sobra ajuste para os dois lados). Empate → o maior.
4. Se nenhum tamanho acomoda tudo, escolho o de **menor violação total** (cm fora da faixa) e marco o encaixe como `aproximado`.

### Premissas que assumi

- Comparo a **"regulagem da frente/peito"** (casaco, Antipuxão, Softerwalk) com a **circunferência do pescoço**, a medida corporal mais próxima disponível nas fontes.
- Considero que o **pescoço fixo do Peitoral Airmesh** acomoda pescoços de até o valor fixo e no máximo 8 cm menores (ex.: PP = 16–24 cm). A "regulagem da cintura" eu comparo com o tórax.
- **Comprimento do casaco** é a medida da peça, não uma faixa de regulagem: mostro na API como informação, mas não uso na regra.
- **Lacunas da TARIGS**: em "até X" usei o mínimo da AKC; "aprox. X" virou X ± 7,5%; para peso ausente usei a AKC; o tórax ausente (3 raças) estimei por regressão linear pescoço + altura. Registrei tudo nas colunas `imputacoes` e `alerta_qualidade` de `racas_tarigs.csv`.
- **Cães sintéticos**: gerei 24 por raça, com um "porte" latente compartilhado entre as medidas (cães maiores têm todas as medidas maiores) + variação individual.
- **Ruído de medição**: calculei o rótulo com a medida **real** e usei como features a medida **informada pelo tutor**, com erro de ±1,5 cm nas circunferências, ±2 cm em costas/altura e ±4% no peso. Sem isso o rótulo seria uma função exata das features e os modelos chegariam a 97–99%, um resultado irreal.

## Segurança e privacidade (resumo)

- **Minimização (LGPD)**: não coleto nenhum dado do tutor, e a raça não entra no modelo.
- **Anonimização** que proponho para re-treino com dados reais (notebook, seção 8): pseudonimização com HMAC-SHA256, generalização do CEP, perturbação das medidas e supressão de identificadores.
- **Validação por allow-list** no back-end: produto em lista fechada, medidas numéricas finitas dentro de limites, campos extras rejeitados, payload máximo de 4 KB.
- **Integridade do modelo**: a API confere o SHA-256 do `.pkl` antes do `joblib.load` (pickle executa código).
- **Front-end sem XSS**: todo texto da API entra via `textContent`.
- **Cabeçalhos HTTP**: CSP, `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`; `debug` desligado por padrão; erros genéricos sem *stack trace*.
