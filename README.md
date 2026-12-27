<div align="center">

# 🧠 Aprendizado Supervisionado | Redes Neurais

### Classificação de dígitos e análise de sentimentos em português com PyTorch e Jupyter

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Idioma](https://img.shields.io/badge/Material-PT--BR-009B3A?style=for-the-badge)

**Material de referência:** aula do professor **Nikson Bernardes**  
**Organização do projeto:** **Arthur Cavalcante**

</div>

---

## 📌 Sobre o projeto

Uma aula prática de aprendizado supervisionado organizada em dois notebooks e um pacote Python reutilizável. O objetivo é acompanhar todo o experimento: carregar dados, separar as amostras, preparar atributos, construir uma rede neural, treinar, avaliar e interpretar previsões.

| Experimento | Entrada | Tarefa | Notebook |
| --- | --- | --- | --- |
| **MNIST** | Imagens de dígitos de 28 × 28 pixels armazenadas em CSV | Classificar os dígitos de 0 a 9 | [01_mnist.ipynb](notebooks/01_mnist.ipynb) |
| **Sentimentos em português** | Avaliações de filmes na coluna `text_pt` | Classificar avaliações como negativas ou positivas | [02_sentimentos.ipynb](notebooks/02_sentimentos.ipynb) |

Os notebooks começam com **`RUN_TRAINING = False`**. Você escolhe quando iniciar o treinamento, depois de preparar o ambiente e os dados. O projeto não inclui os datasets nem pesos de modelos treinados.

## 🧭 O que você vai estudar

- A diferença entre treino, validação e teste.
- Redes com uma camada oculta, funções de ativação e otimização por lotes.
- Classificação multiclasse de imagens e classificação binária de textos.
- Normalização de pixels, limpeza de texto e representação TF-IDF.
- Acompanhamento de perda, acurácia e matriz de confusão.
- Reutilização do mesmo pré-processamento em novas previsões.

```mermaid
flowchart TD
    A["Dados locais"] --> B["Separação das amostras"]
    B --> C["Treino"]
    B --> D["Validação"]
    B --> E["Teste reservado"]
    C --> F["Ajuste do TF-IDF e da rede"]
    F --> D
    D --> G["Modelo escolhido"]
    G --> E
```

O TF-IDF aparece somente no experimento de textos. Seu vocabulário e seus pesos são aprendidos no treino; validação, teste e novas frases usam o mesmo objeto com `transform`. A normalização dos pixels do MNIST usa a regra fixa de divisão por 255.

## 🛠️ Tecnologias

| Ferramenta | Uso no projeto |
| --- | --- |
| Python | Organização do pacote, scripts e testes |
| PyTorch | Redes, gradientes, otimizadores e inferência |
| NumPy e pandas | Matrizes, rótulos e leitura dos CSVs |
| scikit-learn | Divisão estratificada, TF-IDF e matriz de confusão |
| SciPy | Matrizes esparsas para representar os textos |
| NLTK | Stopwords em português e stemmer RSLP |
| Matplotlib | Curvas de treinamento, dígitos e matrizes de confusão |
| JupyterLab | Execução didática dos notebooks |

As versões das dependências estão declaradas em [pyproject.toml](pyproject.toml). Os arquivos de requisitos oferecem uma instalação geral e uma instalação específica para CPU.

## 🚀 Instalação

Use **Python 3.11 ou 3.12**. Extraia o projeto e abra um terminal na pasta `aprendizado-supervisionado-redes-neurais`.

### 1. Crie e ative um ambiente virtual

```bash
python -m venv .venv
```

**Windows — PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux — Bash:**

```bash
source .venv/bin/activate
```

Atualize o instalador no ambiente ativado:

```bash
python -m pip install --upgrade pip
```

### 2. Instale a versão para CPU

Para Windows ou Linux, execute:

```bash
python -m pip install -r requirements-cpu.txt
```

Esse arquivo seleciona **PyTorch 2.16.0+cpu** no índice oficial do PyTorch e inclui os requisitos gerais do projeto, com o suporte a notebooks. A instalação para CPU permite realizar os dois experimentos sem uma GPU.

<details>
<summary><strong>Tenho uma GPU e quero usá-la</strong></summary>

Consulte o [seletor oficial de instalação do PyTorch](https://pytorch.org/get-started/locally/) e instale uma distribuição da versão **2.16** compatível com seu sistema e sua plataforma de GPU. Depois, instale os requisitos gerais:

```bash
python -m pip install -r requirements.txt
```

O arquivo `requirements-cpu.txt` seleciona a distribuição para CPU; use a alternativa geral depois de preparar a distribuição adequada à GPU. A disponibilidade de CUDA depende da distribuição instalada, do hardware e dos drivers.

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

No código, `device="auto"` seleciona CUDA quando disponível e CPU nos demais casos. Também é possível solicitar `device="cpu"` explicitamente.

</details>

## 📂 Preparação dos dados

Os notebooks esperam os seguintes arquivos locais:

| Caminho | Formato esperado |
| --- | --- |
| `data/raw/mnist_train_small.csv` | Sem cabeçalho: rótulo seguido de 784 pixels |
| `data/raw/mnist_test.csv` | Mesmo formato, reservado para o teste do MNIST |
| `data/raw/imdb-reviews-pt-br.csv` | Com cabeçalho, colunas `text_pt` e `sentiment` |

Os rótulos do MNIST devem ser inteiros de **0 a 9**, e os pixels devem estar entre **0 e 255**. As avaliações usam os rótulos **`neg`** e **`pos`**. Colunas adicionais no CSV de avaliações são desconsideradas.

### Use uma cópia local

Escolha o comando correspondente à origem dos seus arquivos:

```bash
python scripts/prepare_data.py --archive CAMINHO_DO_DATASET.zip
```

```bash
python scripts/prepare_data.py --source-dir CAMINHO_DA_PASTA
```

Substitua os caminhos pelos arquivos ou pastas que você possui. O script copia somente os três nomes esperados, preserva arquivos já existentes e informa quais ainda faltam. Cada notebook precisa dos arquivos relativos ao seu próprio experimento.

Em uma sessão Colab que já contenha os CSVs MNIST, a origem pode ser `/content/sample_data`. Essa pasta não é presumida em uma instalação local. O CSV de sentimentos precisa ser obtido separadamente quando não estiver na mesma origem.

### Download opcional do material da aula

O código fornecido indica um ZIP no Google Drive. Para solicitar o download explicitamente:

```bash
python scripts/prepare_data.py --download
```

O ID usado pelo script é `1aB3ACvT8kD7AINAkkUbYz9qherwLFd8z`. **O acesso e o conteúdo desse arquivo não foram verificados nesta organização do projeto.** Se o link exigir acesso ou estiver indisponível, obtenha uma cópia pelo canal da aula e use `--archive`.

Os datasets não acompanham o repositório. Consulte [data/README.md](data/README.md) para detalhes sobre formatos, caminhos e origem do material.

### Prepare os recursos NLTK

O notebook de sentimentos usa `stopwords` em português e as regras do stemmer `rslp`. Baixe esses dois recursos uma vez:

```bash
python scripts/prepare_nltk.py
```

Eles ficam em `data/nltk/`. Instalar o pacote NLTK não instala automaticamente seus dados; essa separação é descrita na [documentação oficial](https://www.nltk.org/data.html). O pré-processador do projeto carrega recursos locais e informa quando estão ausentes.

Para um estudo inicial sem esses recursos, `PortuguesePreprocessor()` oferece apenas a limpeza básica, sem remoção de stopwords nem stemming. Esse comportamento difere do experimento completo do notebook.

## 📓 Executando os notebooks

Na raiz do projeto, com o ambiente ativado:

```bash
python -m ipykernel install --user --name redes-neurais --display-name "Python (Redes Neurais)"
python -m jupyter lab notebooks/01_mnist.ipynb
```

Ou abra o experimento de sentimentos:

```bash
python -m jupyter lab notebooks/02_sentimentos.ipynb
```

Selecione o kernel **Python (Redes Neurais)** no notebook.

1. Confira os caminhos e os parâmetros na célula de configuração.
2. Prepare os CSVs e, para sentimentos, os recursos NLTK.
3. Altere **`RUN_TRAINING = False`** para **`RUN_TRAINING = True`**.
4. Execute as células em ordem para carregar, preparar, treinar e avaliar.
5. Registre seus resultados junto com as configurações usadas.

O notebook depende do pacote que acompanha o projeto. Baixar somente o `.ipynb` não fornece os módulos importados. A visualização do GitHub é estática; a execução exige uma sessão Jupyter com as dependências instaladas.

## 🔢 Experimento 1 — Reconhecimento de dígitos

Cada linha dos CSVs MNIST representa uma imagem. A primeira coluna contém o dígito esperado; as demais formam uma imagem de 28 × 28 pixels, convertida em um vetor de **784 atributos**.

| Configuração inicial | Valor |
| --- | --- |
| Entrada | 784 pixels normalizados entre 0 e 1 |
| Camada oculta | 256 neurônios |
| Ativação | ReLU |
| Dropout | `0.1` durante o treino |
| Saída | 10 logits, um por classe |
| Otimizador | AdamW |
| Taxa de aprendizado | `0.001` |
| Épocas | 5 |
| Tamanho do lote | 128 |
| Validação | 15% do CSV de treinamento, com estratificação |
| Teste | Arquivo `mnist_test.csv`, mantido separado |

A leitura usa `pandas.read_csv(..., header=None)` para preservar a primeira amostra do arquivo sem cabeçalho. O carregador verifica a quantidade de colunas, a faixa dos pixels e os rótulos antes do treinamento.

O notebook permite acompanhar as curvas de aprendizado, observar previsões de dígitos e analisar a matriz de confusão. Esses resultados são produzidos pela sua execução; não há uma acurácia previamente atribuída ao projeto.

## 💬 Experimento 2 — Sentimentos em português

O texto passa por normalização, limpeza, remoção de stopwords e stemming. As negações **“não”, “nem”, “nunca” e “sem”** são preservadas, inclusive na etapa de stemming.

| Configuração inicial | Valor |
| --- | --- |
| Representação | TF-IDF com unigramas e bigramas |
| Vocabulário | Até 5.000 atributos aprendidos no treino |
| Camada oculta | 128 neurônios |
| Ativação | GELU |
| Dropout | `0.1` durante o treino |
| Saída | 2 logits: negativo `0` e positivo `1` |
| Otimizador | AdamW |
| Taxa de aprendizado | `0.001` |
| Épocas / lote | 5 / 64 |
| Divisão dos dados | Aproximadamente 60% treino, 20% validação e 20% teste |
| Reprodutibilidade da divisão | Estratificação e semente `42` |

Linhas vazias e duplicatas simples são removidas antes da divisão. A identificação de duplicatas considera normalização Unicode, diferenças de caixa e espaços; não pretende detectar todas as paráfrases. Textos equivalentes com rótulos conflitantes geram um erro para que os dados sejam revisados.

O TF-IDF é ajustado **somente no treino**. A matriz permanece esparsa no formato CSR e é convertida para valores densos somente no lote necessário à rede. O número real de atributos pode ser menor que 5.000, conforme o vocabulário disponível.

Na inferência, `analyze_sentence` reutiliza o vetorizador treinado e retorna `label` e `positive_probability`. Textos vazios ou sem termos conhecidos são rejeitados. A probabilidade obtida por softmax **não equivale a uma medida de confiança calibrada**.

## 🧩 Usando o pacote Python

Além dos notebooks, os componentes podem ser importados em outros experimentos. Este exemplo de MNIST pressupõe os CSVs locais preparados e inicia um treinamento quando executado:

```python
from redes_neurais import (
    build_mlp,
    evaluate_model,
    load_mnist_data,
    set_seed,
    train_model,
)

set_seed(42)
dados = load_mnist_data("data/raw", validation_size=0.15)
modelo = build_mlp(784, 10, hidden_size=256, activation="relu")

historico = train_model(
    modelo,
    dados.X_train,
    dados.y_train,
    X_val=dados.X_val,
    y_val=dados.y_val,
    epochs=5,
    batch_size=128,
    learning_rate=0.001,
    optimizer_name="AdamW",
    device="auto",
    seed=42,
    verbose=True,
)

metricas = evaluate_model(modelo, dados.X_test, dados.y_test)
print(metricas)  # loss e accuracy calculadas nesta execução
```

| Componente | Responsabilidade |
| --- | --- |
| `load_mnist_data` | Retorna `DataSplits` com matrizes e rótulos das três partições |
| `prepare_text_data` | Retorna `TextData` com partições, vetorizador e pré-processador |
| `build_mlp` | Cria a rede com uma camada oculta e saída em logits |
| `train_model` | Treina o objeto recebido e retorna uma lista de registros por época |
| `evaluate_model` | Calcula `loss` e `accuracy` nas amostras fornecidas |
| `predict` / `predict_proba` | Retornam classes / probabilidades em lotes |
| `redes_neurais.inference.analyze_sentence` | Aplica modelo e vetorizador a uma nova avaliação |

O histórico contém `epoch`, `train_loss`, `train_accuracy`, `val_loss` e `val_accuracy`. Sem validação, os campos `val_*` são `None`. Use `verbose=True` para acompanhar as métricas ao final de cada época. A opção `patience` permite parada antecipada pela perda de validação e restauração dos melhores pesos observados; ela não está ativada por padrão.

## 🧪 Decisões que ajudam a avaliar corretamente

| Decisão | Por que ela importa |
| --- | --- |
| Saída em logits | `CrossEntropyLoss` recebe os valores brutos da rede; o softmax é aplicado na inferência |
| Rótulos inteiros | As classes são convertidas para `torch.long`, conforme o contrato da função de perda |
| Validação independente | Orienta ajustes de parâmetros sem usar o teste como parte do treinamento |
| TF-IDF aprendido no treino | Evita incorporar vocabulário e estatísticas das partições de avaliação |
| Avaliação sem gradientes | Usa `eval()` e `no_grad()`; os pesos não são atualizados nessa etapa |
| Perda ponderada por amostras | Considera o tamanho real do último lote ao calcular as médias |
| Semente antes de criar a rede | Controla a inicialização dos pesos, além da ordem dos lotes |

Os contratos da perda estão na documentação de [CrossEntropyLoss](https://docs.pytorch.org/docs/2.16/generated/torch.nn.CrossEntropyLoss.html). A separação entre ajuste e transformação segue as orientações do scikit-learn sobre [vazamento de dados](https://scikit-learn.org/stable/common_pitfalls.html).

Uma semente fixa ajuda a repetir o experimento, mas não garante resultados idênticos entre diferentes versões, dispositivos e plataformas. Use a validação durante as comparações e reserve o teste para a avaliação final da configuração escolhida.

## 🗂️ Organização dos arquivos

| Caminho | Conteúdo |
| --- | --- |
| `notebooks/01_mnist.ipynb` | Aula prática de classificação de dígitos |
| `notebooks/02_sentimentos.ipynb` | Aula prática de análise de sentimentos |
| `redes_neurais/data.py` | Leitura e validação dos CSVs MNIST |
| `redes_neurais/text.py` | Limpeza, divisão dos textos e TF-IDF |
| `redes_neurais/models.py` | Construção das redes neurais |
| `redes_neurais/training.py` | Treinamento, avaliação e inferência por lotes |
| `redes_neurais/inference.py` | Análise de uma frase com o modelo de sentimentos |
| `redes_neurais/plots.py` | Gráficos e visualização de previsões |
| `scripts/prepare_data.py` | Importação local ou download explícito dos CSVs |
| `scripts/prepare_nltk.py` | Preparação explícita dos dois recursos NLTK |
| `data/README.md` | Instruções e formatos dos dados |
| `tests/` | Testes automatizados do comportamento dos componentes |
| `pyproject.toml` | Metadados, dependências e configuração do pacote |
| `requirements*.txt` | Instalação geral e instalação para CPU |
| `.gitignore` | Exclusão de dados, ambientes e arquivos gerados |
| `GITHUB.md` | Descrição, tópicos e instruções opcionais para o repositório |

## ✅ Testes e limites da validação

Na raiz, depois de instalar as dependências:

```bash
python -m unittest discover -s tests -v
```

Os **20 testes passaram em Python 3.12 com PyTorch 2.16.0+cpu**, usando dados pequenos e artificiais. Eles verificam comportamento de código: leitura dos CSVs, separação das amostras, vocabulário aprendido apenas no treino, atualização dos pesos, métricas, inferência e processamento esparso por lotes. Não medem a qualidade dos modelos nos conjuntos reais.

Os dois notebooks passaram na validação de formato e suas **17 células de código** foram executadas em IPython com `RUN_TRAINING=False`, sem tentativas de conexão. A interface gráfica no navegador e a execução em GPU não foram verificadas.

Uma verificação adicional percorreu o fluxo completo de sentimentos com textos artificiais, do TF-IDF à análise de uma nova frase. A importação de ZIP também foi verificada com arquivos temporários, preservando arquivos existentes e restringindo a escrita aos nomes esperados.

Na preparação deste projeto, a instalação para CPU e as importações foram verificadas. Os recursos externos do NLTK não foram baixados neste ambiente; a suíte usa dados e dublês locais para verificar o pré-processamento. O acesso ao ZIP do Google Drive também não foi verificado.

Para relatar resultados, execute os notebooks com os dados correspondentes e registre divisão, semente, parâmetros, versão do ambiente e métricas. Não há resultados de treinamento real ou desempenho estimado publicados neste README.

## 🧯 Problemas comuns

| Situação | Como resolver |
| --- | --- |
| CSV não encontrado | Confira `data/raw/` e os nomes esperados; use o script de preparação |
| CSV MNIST com formato inválido | Verifique ausência de cabeçalho, 785 colunas e valores numéricos válidos |
| Recurso NLTK ausente | Execute `python scripts/prepare_nltk.py` e confira `data/nltk/` |
| Poucas amostras para estratificar | Use dados suficientes de cada classe para as três partições |
| Notebook não encontra `redes_neurais` | Instale o projeto e selecione o kernel do mesmo ambiente virtual |
| CUDA indisponível | Use CPU ou confira a distribuição PyTorch, os drivers e o hardware |
| Frase sem termos conhecidos | Use uma avaliação com termos presentes no vocabulário treinado |

## 🔭 Experimentos sugeridos

- Comparar ativações, tamanhos de camada e otimizadores usando a mesma validação.
- Investigar dropout e parada antecipada antes de avaliar no teste.
- Comparar a MLP com regressão logística para sentimentos e com uma CNN para MNIST.
- Analisar precisão, revocação e F1 por classe, já disponíveis nos notebooks, e investigar classes mais confundidas.
- Estudar calibração de probabilidades e erros causados por ironia ou contexto.
- Salvar modelo, vetorizador, pré-processamento e metadados juntos para reutilização.

Essas comparações precisam ser executadas e registradas com os dados do seu experimento.

## 🐙 Organização no GitHub

Veja [GITHUB.md](GITHUB.md) para uma descrição pronta, sugestões de tópicos e comandos opcionais para um repositório novo. Escolha a visibilidade e as permissões de acesso conforme o objetivo do trabalho.

Os CSVs, recursos NLTK, ambientes virtuais, pesos e saídas locais são ignorados pelo Git. O guia do repositório inclui os comandos para o primeiro envio.

## 👨‍💻 Créditos e condições de uso

**Arthur Cavalcante** — organização deste projeto.  
**Professor Nikson Bernardes** — referência do material didático da aula.

**Licença a definir pelo autor.** Nenhum arquivo de licença foi adicionado a esta versão.

O [IMDb original de Stanford](https://ai.stanford.edu/~amaas/data/sentiment/) é uma referência para a tarefa de análise de sentimentos. A origem da tradução em português e a correspondência do CSV fornecido com essa fonte não foram verificadas. Os dados devem manter os créditos e as condições do material efetivamente utilizado.

## 📚 Referências

- [PyTorch — fundamentos de treinamento e avaliação](https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html)
- [PyTorch — CrossEntropyLoss](https://docs.pytorch.org/docs/2.16/generated/torch.nn.CrossEntropyLoss.html)
- [scikit-learn — TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- [scikit-learn — boas práticas e vazamento de dados](https://scikit-learn.org/stable/common_pitfalls.html)
- [pandas — read_csv](https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html)
- [NLTK — instalação dos recursos de dados](https://www.nltk.org/data.html)
- [NLTK — stemmer RSLP](https://www.nltk.org/_modules/nltk/stem/rslp.html)

---

<div align="center">

**Do dado à previsão: uma etapa de cada vez, com avaliação separada do treinamento.**

</div>
