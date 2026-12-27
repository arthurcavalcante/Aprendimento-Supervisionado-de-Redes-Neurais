# 🐙 Configuração sugerida para o GitHub

Este documento reúne informações para organizar o repositório. Os comandos de publicação são opcionais e pressupõem um repositório novo.

## Nome do repositório

```text
aprendizado-supervisionado-redes-neurais
```

## Descrição curta

```text
Redes neurais com PyTorch em notebooks Jupyter: classificação de dígitos MNIST e análise de sentimentos em português, com preparação de dados, treinamento e avaliação.
```

## Tópicos sugeridos

Adicione os 14 tópicos abaixo no campo **Topics** do repositório:

```text
python
pytorch
machine-learning
supervised-learning
neural-networks
jupyter-notebook
mnist
image-classification
sentiment-analysis
portuguese-nlp
nlp
tf-idf
scikit-learn
nltk
```

## Organização e acesso

| Campo | Sugestão |
| --- | --- |
| Nome | `aprendizado-supervisionado-redes-neurais` |
| Página inicial | O [README.md](README.md) explica instalação, dados e notebooks |
| Visibilidade | Escolha entre pública e privada conforme a finalidade e as permissões do material |
| Licença | Nenhuma foi escolhida automaticamente; defina as permissões antes de distribuir o projeto |
| Dados | Mantenha os CSVs e recursos NLTK fora do versionamento |
| Contribuições | Use o fluxo de acesso autorizado pelo responsável pelo repositório |

## Envio opcional para um repositório novo

Crie um repositório vazio na sua conta do GitHub, com o nome acima e a visibilidade escolhida. Para este primeiro envio, deixe desmarcada a criação automática de README, licença ou `.gitignore`, pois o projeto já contém sua própria estrutura.

Na raiz do projeto, inicialize o Git e revise o que será incluído:

```bash
git init
git add .
git status --short
```

Confira se os arquivos são os esperados. O `.gitignore` exclui dados locais, recursos NLTK, ambientes, pesos e saídas geradas. Em seguida:

```bash
git commit -m "Organiza aula de redes neurais com MNIST e sentimentos"
git branch -M main
git remote add origin https://github.com/SEU_USUARIO/aprendizado-supervisionado-redes-neurais.git
git push -u origin main
```

**Substitua `SEU_USUARIO` pelo seu usuário do GitHub.** A URL é um modelo de configuração; não representa um repositório existente. Esses comandos pressupõem um projeto novo, sem remoto previamente configurado, e exigem acesso à conta de destino.

## Créditos

- **Organização:** Arthur Cavalcante.
- **Material didático de referência:** aula do professor Nikson Bernardes.
- **Datasets e recursos externos:** mantenha a atribuição e as condições de uso da fonte efetivamente utilizada, conforme [data/README.md](data/README.md).
