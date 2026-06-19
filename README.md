# 🌭 Hotdog Detector — *"Not Hotdog"*

> *"Nós não fazemos um aplicativo de identificação de comida. Nós fazemos um aplicativo de identificação de hotdog. Ou não hotdog."*
> — **Jian-Yang**, Silicon Valley (HBO)

---

## 📋 Sumário

- [🎬 Inspiração](#-inspiração)
- [🏗️ Estrutura do Projeto](#️-estrutura-do-projeto)
- [🔄 Fluxo do Projeto](#-fluxo-do-projeto)
- [🔬 Técnicas de PDI Utilizadas](#-técnicas-de-pdi-utilizadas)
  - [1. Redimensionamento](#1--redimensionamento-cvresize)
  - [2. Histograma de Cor HSV](#2--histograma-de-cor-no-espaço-hsv)
  - [3. HOG — Histogram of Oriented Gradients](#3--hog--histogram-of-oriented-gradients)
  - [4. Concatenação do Vetor Final](#4--concatenação-do-vetor-final)
- [🤖 O Classificador — SVM](#-o-classificador--svm-com-kernel-rbf)
- [📊 Avaliação do Modelo](#-avaliação-do-modelo)
- [🚀 Como Rodar o Projeto](#-como-rodar-o-projeto)
  - [Pré-requisitos](#pré-requisitos)
  - [1. Clone o repositório](#1-clone-o-repositório)
  - [2. Crie o ambiente virtual](#2-crie-e-ative-um-ambiente-virtual-recomendado)
  - [3. Instale as dependências](#3-instale-as-dependências)
  - [4. Configure a API Key do Kaggle](#4-configure-a-api-key-do-kaggle)
  - [5. Treine o modelo](#5-treine-o-modelo)
  - [6. Avalie o modelo](#6-opcional-avalie-o-modelo)
  - [7. Rode a API](#7-rode-a-api-com-fastapi)
- [📁 Scripts](#-scripts)
- [🧰 Tecnologias](#-tecnologias)

---

## 🎬 Inspiração

Este projeto é uma homenagem direta ao famoso episódio da série **Silicon Valley** (HBO), onde o personagem **Jian-Yang** apresenta seu revolucionário app de inteligência artificial durante uma conferência de tecnologia.

Em vez de criar um reconhecedor genérico de comidas, ele surpreende a todos com um sistema que faz apenas uma coisa: dizer se aquilo é um **hotdog** ou **não é um hotdog**.

Este repositório recria essa ideia usando técnicas reais de **Processamento Digital de Imagens (PDI)** e **Machine Learning** — sem redes neurais profundas, apenas visão computacional clássica e uma SVM treinada na mão. Exatamente como Jian-Yang faria.

---

## 🏗️ Estrutura do Projeto

```
HOTDOG-DETECTOR/
│
├── main.py                    # Ponto de entrada da API FastAPI
├── train_model.py             # Script de treinamento da SVM
├── evaluate_model.py          # Script de avaliação do modelo treinado
├── modelo_svm.pkl             # Modelo treinado e serializado
├── requirements.txt           # Dependências do projeto
│
├── routes/
│   └── analysis_route.py      # Rota POST /analisar da API
│
├── services/
│   ├── classifier_service.py  # Serviço que orquestra a classificação
│   └── feature_extractor.py   # Extração de características PDI
│
└── static/
    └── index.html             # Interface web para upload de imagens
```

---

## 🔄 Fluxo do Projeto

O projeto é dividido em duas grandes fases: **treinamento** e **inferência via API**.

### Fase 1 — Treinamento

```
Dataset (Kaggle)
      │
      ▼
  Carregamento das imagens (train/hotdog + train/nothotdog)
      │
      ▼
  Extração de Features por PDI (feature_extractor.py)
  ┌──────────────────────────────────────┐
  │  1. Redimensionamento (128×64 px)    │
  │  2. Histograma de Cor HSV (H + S)    │
  │  3. HOG com GaussianBlur             │
  │  4. Concatenação em vetor único      │
  └──────────────────────────────────────┘
      │
      ▼
  Treinamento da SVM (kernel RBF, C=10, gamma=scale)
      │
      ▼
  Modelo salvo → modelo_svm.pkl
```

### Fase 2 — Inferência via API

```
Usuário faz upload de imagem (interface web)
      │
      ▼
  POST /analisar  (FastAPI)
      │
      ▼
  classifier_service.py recebe os bytes da imagem
      │
      ▼
  Extração de Features PDI (mesma pipeline do treino)
      │
      ▼
  SVM prediz: Hotdog (1) ou Não Hotdog (0)
      │
      ▼
  Retorna JSON → { "is_hotdog": true | false }
      │
      ▼
  Interface web exibe o resultado 🌭 ou ❌
```

---

## 🔬 Técnicas de PDI Utilizadas

Todas as técnicas abaixo são aplicadas na função `extract_features` em [`services/feature_extractor.py`](./services/feature_extractor.py).

### 1. 📐 Redimensionamento (`cv2.resize`)

```python
img_redimensionada = cv2.resize(img, (128, 64))
```

Todas as imagens são redimensionadas para **128×64 pixels** antes de qualquer processamento. O formato paisagem (largura > altura) não é acidental: hotdogs são, por natureza, objetos horizontais, então o redimensionamento já carrega um viés geométrico favorável.

---

### 2. 🎨 Histograma de Cor no Espaço HSV

```python
hsv = cv2.cvtColor(img_redimensionada, cv2.COLOR_BGR2HSV)
hist_h = cv2.calcHist([hsv], [0], None, [32], [0, 180])  # Matiz
hist_s = cv2.calcHist([hsv], [1], None, [32], [0, 256])  # Saturação
```

O espaço de cor **HSV** (Hue, Saturation, Value) é muito mais robusto que o RGB para descrever cores de alimentos, pois separa a informação de **matiz** (qual cor é) da **luminosidade** (quão clara é a imagem). São extraídos:

- **Histograma de Matiz (H):** 32 bins → captura a faixa de cores "marrom/dourado" típica de pão e linguiça assada.
- **Histograma de Saturação (S):** 32 bins → distingue alimentos vibrantes de fundos neutros.

Ambos são normalizados e concatenados em um vetor de **64 valores**.

---

### 3. 🧮 HOG — Histogram of Oriented Gradients

```python
cinza = cv2.cvtColor(img_redimensionada, cv2.COLOR_BGR2GRAY)
suavizada = cv2.GaussianBlur(cinza, (3, 3), 0)

vetor_hog = hog(
    suavizada,
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    block_norm='L2-Hys'
)
```

O **HOG** é um descritor clássico de forma e textura. Ele captura a distribuição de gradientes de intensidade em blocos locais da imagem, sendo capaz de representar:

- A **forma alongada e cilíndrica** do hotdog
- A **textura** da superfície (pão, grelhado)
- As **bordas** características do objeto

Antes de calcular o HOG, é aplicado um **Filtro Gaussiano (`GaussianBlur`)** com kernel 3×3 para suavizar ruídos de alta frequência, evitando que variações irrelevantes de pixel dominem os gradientes.

Os parâmetros escolhidos (`pixels_per_cell=(8,8)`, `cells_per_block=(2,2)`, `orientations=9`) são os mesmos usados no artigo original de Dalal & Triggs (2005), que popularizou o HOG para detecção de pedestres — aqui adaptado para hotdogs.

---

### 4. 🔗 Concatenação do Vetor Final

```python
return np.hstack([vetor_hog, hist_cores])
```

O vetor de características final é a **concatenação do HOG com o histograma HSV**, unindo informações de **forma/textura** com informações de **cor**. Esse vetor único é o que alimenta o classificador SVM.

---

## 🤖 O Classificador — SVM com Kernel RBF

```python
classificador = SVC(kernel="rbf", C=10, gamma="scale", probability=True)
```

Foi escolhida uma **Support Vector Machine (SVM)** com kernel **RBF (Radial Basis Function)**, pois:

- É eficiente para vetores de features de alta dimensão (como HOG)
- O kernel RBF consegue modelar fronteiras de decisão não-lineares
- Com `C=10` e `gamma="scale"`, oferece boa generalização sem overfitting
- `probability=True` habilita a estimativa de probabilidade via Platt Scaling

---

## 📊 Avaliação do Modelo

O script [`evaluate_model.py`](./evaluate_model.py) avalia o modelo treinado contra o **conjunto de teste** (separado do treino pelo próprio dataset do Kaggle).

**Métricas geradas:**

- **Acurácia geral** (`accuracy_score`)
- **Matriz de Confusão** (`confusion_matrix`):

```
              Predito: Hotdog   Predito: Não Hotdog
Real: Hotdog         TP                FN
Real: Não Hotdog     FP                TN
```

Para executar a avaliação:

```bash
python evaluate_model.py
```

---

## 🚀 Como Rodar o Projeto

### Pré-requisitos

- **Python 3.9+** instalado
- **pip** disponível no terminal
- Conta no **Kaggle** com API Key configurada (necessária para o download automático do dataset)

---

### 1. Clone o repositório

```bash
git clone https://github.com/seu-usuario/HOTDOG-DETECTOR.git
cd HOTDOG-DETECTOR
```

---

### 2. Crie e ative um ambiente virtual (recomendado)

```bash
# Criar o ambiente virtual
python -m venv venv

# Ativar no Windows (PowerShell)
.\venv\Scripts\Activate.ps1

# Ativar no Windows (CMD)
venv\Scripts\activate.bat

# Ativar no Linux/macOS
source venv/bin/activate
```

---

### 3. Instale as dependências

```bash
pip install -r requirements.txt
```

As bibliotecas instaladas são:

| Biblioteca | Uso no Projeto |
|---|---|
| `fastapi` | Framework da API REST |
| `uvicorn[standard]` | Servidor ASGI para rodar a API |
| `python-multipart` | Suporte a upload de arquivos via form |
| `opencv-python` | Leitura e processamento de imagens |
| `numpy` | Operações vetoriais/matriciais |
| `scikit-learn` | Treinamento e inferência da SVM |
| `scikit-image` | Extração do descritor HOG |
| `joblib` | Serialização e carregamento do modelo |
| `kagglehub` | Download automático do dataset do Kaggle |

---

### 4. Configure a API Key do Kaggle

O `kagglehub` utiliza as credenciais do Kaggle para baixar o dataset automaticamente. Para configurá-las:

1. Acesse [kaggle.com/settings](https://www.kaggle.com/settings)
2. Role até a seção **API** e clique em **Create New Token**
3. Um arquivo `kaggle.json` será baixado com o conteúdo:
   ```json
   {"username": "seu_usuario", "key": "sua_api_key"}
   ```
4. Mova o arquivo para o local correto:
   - **Windows:** `C:\Users\<seu_usuario>\.kaggle\kaggle.json`
   - **Linux/macOS:** `~/.kaggle/kaggle.json`

---

### 5. Treine o modelo

> ℹ️ O arquivo `modelo_svm.pkl` não está incluído no repositório. É necessário treinar o modelo localmente antes de rodar a API.

```bash
python train_model.py
```

O script irá:
1. Baixar automaticamente o dataset `hotdog-nothotdog` do Kaggle (~500MB)
2. Processar todas as imagens de treino com a pipeline de PDI
3. Treinar a SVM
4. Salvar o modelo em `modelo_svm.pkl`

---

### 6. (Opcional) Avalie o modelo

```bash
python evaluate_model.py
```

---

### 7. Rode a API com FastAPI

```bash
uvicorn main:app --reload
```

A API estará disponível em:

- 🌐 **Interface Web:** [http://localhost:8000](http://localhost:8000)
- 📖 **Documentação interativa (Swagger):** [http://localhost:8000/docs](http://localhost:8000/docs)
- 📋 **Documentação alternativa (ReDoc):** [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

### 8. Testando via interface web

Abra [http://localhost:8000](http://localhost:8000) no navegador, faça o upload de qualquer imagem e veja se é um **🌭 Hotdog** ou **❌ Não Hotdog**.

### Testando via curl

```bash
curl -X POST "http://localhost:8000/analisar" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@caminho/para/sua/imagem.jpg"
```

Resposta esperada:

```json
{ "is_hotdog": true }
```

---

## 📁 Scripts

| Script | Descrição |
|---|---|
| [`train_model.py`](./train_model.py) | Treina a SVM com o dataset do Kaggle e salva `modelo_svm.pkl` |
| [`evaluate_model.py`](./evaluate_model.py) | Avalia o modelo no conjunto de teste e exibe acurácia + matriz de confusão |
| [`main.py`](./main.py) | Inicializa a aplicação FastAPI com as rotas e arquivos estáticos |

---

## 🧰 Tecnologias

- **Python 3.9+**
- **FastAPI** — API REST moderna e de alta performance
- **OpenCV** — Processamento Digital de Imagens
- **scikit-image** — Extração do descritor HOG
- **scikit-learn** — SVM e métricas de avaliação
- **kagglehub** — Download automático de datasets

---

*"É hotdog ou não é hotdog. Simples assim."* 🌭
