# 📂 Dados da aula

Os notebooks leem CSVs locais em `data/raw/`. Os conjuntos de dados não fazem parte deste repositório e não são baixados durante a importação do pacote ou a abertura dos notebooks.

| Arquivo esperado | Formato |
| --- | --- |
| `mnist_train_small.csv` | Sem cabeçalho; primeira coluna com rótulo de 0 a 9, seguida de 784 pixels de 0 a 255. |
| `mnist_test.csv` | Mesmo formato; reservado para a avaliação final do modelo MNIST. |
| `imdb-reviews-pt-br.csv` | Com cabeçalho e colunas `text_pt` e `sentiment`; rótulos `neg` ou `pos`. Colunas adicionais são desconsideradas pelo pipeline. |

## Usar arquivos que você já possui

Copie os três CSVs para `data/raw/`, ou importe uma pasta pelo terminal na raiz:

```bash
python scripts/prepare_data.py --source-dir CAMINHO_DA_PASTA
```

Em uma sessão Colab que já contenha os CSVs MNIST, a pasta de origem pode ser `/content/sample_data`. O script procura os nomes acima diretamente na pasta indicada. O CSV de avaliações deve ser obtido separadamente se não estiver nessa origem.

Para o ZIP da aula:

```bash
python scripts/prepare_data.py --archive CAMINHO_DO_DATASET.zip
```

O script localiza os nomes esperados dentro do ZIP e copia somente esses arquivos para destinos fixos. Arquivos já existentes são preservados. Se a origem contiver apenas parte dos CSVs, os nomes que faltam serão informados.

## Download opcional do material fornecido

O código original aponta para este [arquivo do Google Drive](https://drive.google.com/file/d/1aB3ACvT8kD7AINAkkUbYz9qherwLFd8z/view). Para tentar o download explicitamente:

```bash
python scripts/prepare_data.py --download
```

O acesso e o conteúdo desse link não foram verificados nesta organização do projeto. Se houver restrição de compartilhamento ou limite de download, obtenha uma cópia pelo canal da aula e use `--archive`.

O [IMDb original de Stanford](https://ai.stanford.edu/~amaas/data/sentiment/) é uma referência para a tarefa de sentimentos. A origem da tradução em português e a correspondência do ZIP com esse conjunto não foram verificadas. Mantenha a atribuição e as condições de uso do material efetivamente recebido.

## Recursos NLTK

O notebook de sentimentos usa a lista de stopwords em português e as regras do stemmer RSLP. Prepare-as uma vez:

```bash
python scripts/prepare_nltk.py
```

O comando salva os recursos em `data/nltk/`. A classe de pré-processamento só carrega dados locais; se não os encontrar, informa o comando necessário. Também é possível estudar a limpeza básica com `PortuguesePreprocessor()` sem esses recursos, deixando explícito que esse experimento não usa stopwords nem stemming.

## Separação dos dados

- **MNIST:** o CSV de treinamento é dividido em treino e validação estratificados. O CSV de teste permanece separado.
- **Sentimentos:** linhas vazias e duplicatas simples são removidas antes da divisão; textos iguais com rótulos conflitantes são rejeitados. A divisão padrão é 60% treino, 20% validação e 20% teste, com estratificação.
- **TF-IDF:** vocabulário e IDF são aprendidos somente no treino. Validação, teste e novas frases usam `transform` com esse mesmo objeto.

Os CSVs, recursos baixados e resultados de execução são ignorados pelo Git. Não substitua esses arquivos por exemplos artificiais ao relatar resultados dos conjuntos reais.
