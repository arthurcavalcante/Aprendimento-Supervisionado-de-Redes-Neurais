"""Treino, avaliação e predição em lotes, inclusive para matrizes TF-IDF CSR."""

from collections.abc import Iterator
from copy import deepcopy
from math import isfinite, prod
from numbers import Integral, Real
import random
from typing import TypeAlias

import numpy as np
from scipy import sparse
import torch
from torch import nn


FeatureMatrix: TypeAlias = np.ndarray | sparse.spmatrix | sparse.sparray
History: TypeAlias = list[dict[str, int | float | None]]

OPTIMIZERS: dict[str, type[torch.optim.Optimizer]] = {
    "sgd": torch.optim.SGD,
    "rmsprop": torch.optim.RMSprop,
    "asgd": torch.optim.ASGD,
    "adam": torch.optim.Adam,
    "adamax": torch.optim.Adamax,
    "adadelta": torch.optim.Adadelta,
    "adamw": torch.optim.AdamW,
}


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} deve ser um inteiro positivo.")
    return int(value)


def set_seed(seed: int = 42) -> None:
    """Define as sementes de Python, NumPy e PyTorch, incluindo CUDA.

    Chame antes de construir o modelo para reproduzir sua inicialização.
    Sementes iguais não garantem resultados idênticos entre hardwares ou
    versões diferentes das bibliotecas.
    """
    if (
        isinstance(seed, bool)
        or not isinstance(seed, Integral)
        or not 0 <= seed < 2**32
    ):
        raise ValueError("seed deve ser um inteiro entre 0 e 2**32 - 1.")
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is None or (isinstance(device, str) and device.lower() == "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        result = torch.device(device)
    except (TypeError, ValueError, RuntimeError) as error:
        raise ValueError("device deve ser 'cpu', 'cuda', 'auto' ou torch.device.") from error
    if result.type not in {"cpu", "cuda"}:
        raise ValueError("Este módulo aceita somente dispositivos CPU ou CUDA.")
    if result.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA foi solicitado, mas não está disponível.")
        if result.index is not None and result.index >= torch.cuda.device_count():
            raise ValueError("O índice do dispositivo CUDA não está disponível.")
    return result


def _prepare_features(
    features: FeatureMatrix, *, allow_single: bool = False
) -> FeatureMatrix:
    if sparse.issparse(features):
        if features.ndim != 2:
            raise ValueError("Uma matriz esparsa de atributos deve ter duas dimensões.")
        features = features.tocsr(copy=False)
        values = features.data
    elif isinstance(features, np.ndarray):
        if features.ndim == 1 and allow_single:
            features = features.reshape(1, -1)
        if features.ndim < 2:
            raise ValueError("X deve ter um eixo de amostras e um ou mais eixos de atributos.")
        values = features
    else:
        raise ValueError("X deve ser um array NumPy ou uma matriz esparsa SciPy.")
    if features.shape[0] == 0 or prod(features.shape[1:]) == 0:
        raise ValueError("X deve conter pelo menos uma amostra e um atributo.")
    if values.dtype.kind not in "buif" or not np.isfinite(values).all():
        raise ValueError("Os atributos devem conter somente números reais finitos.")
    return features


def _prepare_labels(labels: np.ndarray, n_samples: int) -> np.ndarray:
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) != n_samples:
        raise ValueError("y deve ser um vetor com um rótulo por amostra de X.")
    if labels.dtype.kind not in "iu" or np.any(labels < 0):
        raise ValueError("Os rótulos devem ser inteiros não negativos, sem one-hot.")
    if np.any(labels > np.iinfo(np.int64).max):
        raise ValueError("Os rótulos não cabem no tipo torch.long.")
    return labels.astype(np.int64, copy=False)


def _batches(
    features: FeatureMatrix,
    labels: np.ndarray | None,
    batch_size: int,
    device: torch.device,
    *,
    rng: np.random.Generator | None = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor | None]]:
    n_samples = features.shape[0]
    order = rng.permutation(n_samples) if rng is not None else None
    for start in range(0, n_samples, batch_size):
        selection = (
            order[start : start + batch_size]
            if order is not None
            else slice(start, start + batch_size)
        )
        batch = features[selection]
        if sparse.issparse(batch):
            # A conversão ocorre depois do recorte: nunca densifica X completo
            # antecipadamente, mesmo quando o vocabulário de TF-IDF é grande.
            batch = batch.astype(np.float32, copy=False).toarray()
        else:
            batch = np.asarray(batch, dtype=np.float32)
        x_batch = torch.as_tensor(batch, dtype=torch.float32, device=device)
        y_batch = (
            None
            if labels is None
            else torch.as_tensor(labels[selection], dtype=torch.long, device=device)
        )
        yield x_batch, y_batch


def _validate_logits(
    logits: torch.Tensor, n_samples: int, labels: torch.Tensor | None = None
) -> None:
    if (
        not isinstance(logits, torch.Tensor)
        or logits.ndim != 2
        or logits.shape[0] != n_samples
        or logits.shape[1] < 2
    ):
        raise ValueError("O modelo deve retornar logits com formato (lote, classes).")
    if not torch.isfinite(logits).all():
        raise ValueError("O modelo produziu logits não finitos; verifique dados e treino.")
    if labels is not None and int(labels.max().item()) >= logits.shape[1]:
        raise ValueError("Um rótulo está fora do intervalo das classes do modelo.")


def evaluate_model(
    model: nn.Module,
    X: FeatureMatrix,
    y: np.ndarray,
    *,
    batch_size: int = 256,
    device: str | torch.device | None = None,
) -> dict[str, float]:
    """Calcula perda média e acurácia [0, 1] usando apenas X e y fornecidos.

    Usa ``eval`` e ``no_grad`` e restaura o modo anterior do modelo ao sair.
    Entradas esparsas são densificadas somente dentro de cada lote.
    """
    batch_size = _positive_integer(batch_size, "batch_size")
    features = _prepare_features(X)
    labels = _prepare_labels(y, features.shape[0])
    target_device = _resolve_device(device)
    was_training = model.training
    model.to(target_device)
    total_loss, correct = 0.0, 0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    try:
        model.eval()
        with torch.no_grad():
            for x_batch, y_batch in _batches(features, labels, batch_size, target_device):
                logits = model(x_batch)
                _validate_logits(logits, len(x_batch), y_batch)
                total_loss += float(criterion(logits, y_batch).item())
                correct += int((logits.argmax(dim=1) == y_batch).sum().item())
    finally:
        model.train(was_training)
    return {
        "loss": total_loss / features.shape[0],
        "accuracy": correct / features.shape[0],
    }


def train_model(
    model: nn.Module,
    X_train: FeatureMatrix,
    y_train: np.ndarray,
    *,
    X_val: FeatureMatrix | None = None,
    y_val: np.ndarray | None = None,
    epochs: int = 10,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    optimizer_name: str = "adamw",
    device: str | torch.device | None = None,
    seed: int = 42,
    patience: int | None = None,
    verbose: bool = False,
) -> History:
    """Treina o modelo em lotes e retorna as métricas de cada época.

    Cada registro contém ``epoch``, ``train_loss``, ``train_accuracy``,
    ``val_loss`` e ``val_accuracy``. As métricas de treino são acumuladas
    durante as atualizações, ponderadas pelo tamanho real de cada lote;
    as de validação são calculadas depois da época, sem gradientes.
    Sem validação, os dois campos ``val_*`` recebem ``None``.
    ``verbose=True`` imprime uma linha com as métricas ao fim de cada época.

    Os otimizadores disponíveis são SGD, RMSprop, ASGD, Adam, Adamax,
    Adadelta e AdamW, sem distinguir maiúsculas de minúsculas. A taxa de
    aprendizado deve ser finita e maior que zero.

    ``patience`` ativa parada antecipada pela perda de validação e exige
    X_val/y_val. Ao terminar, restaura os pesos da menor perda observada,
    mesmo se todas as épocas forem executadas. O histórico inclui também
    as épocas sem melhora. O modelo recebido é treinado no próprio objeto.

    ``device=None`` ou ``'auto'`` usa CUDA se disponível, senão CPU. O modo
    train/eval de entrada é restaurado ao sair. A semente controla os lotes
    e o dropout; inicialize os pesos com ``set_seed`` antes de criar a rede.
    """
    epochs = _positive_integer(epochs, "epochs")
    batch_size = _positive_integer(batch_size, "batch_size")
    if not isinstance(verbose, bool):
        raise ValueError("verbose deve ser True ou False.")
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, Real)
        or not isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("learning_rate deve ser um número finito maior que zero.")
    if not isinstance(optimizer_name, str) or optimizer_name.strip().lower() not in OPTIMIZERS:
        raise ValueError(
            "Otimizador inválido. Use SGD, RMSprop, ASGD, Adam, Adamax, Adadelta ou AdamW."
        )
    if (X_val is None) != (y_val is None):
        raise ValueError("X_val e y_val devem ser fornecidos juntos.")
    if patience is not None:
        patience = _positive_integer(patience, "patience")
        if X_val is None:
            raise ValueError("A parada antecipada exige X_val e y_val.")

    features = _prepare_features(X_train)
    labels = _prepare_labels(y_train, features.shape[0])
    if X_val is not None:
        X_val = _prepare_features(X_val)
        y_val = _prepare_labels(y_val, X_val.shape[0])
        if prod(features.shape[1:]) != prod(X_val.shape[1:]):
            raise ValueError("Treino e validação devem ter o mesmo número de atributos.")

    set_seed(seed)
    rng = np.random.default_rng(int(seed))
    target_device = _resolve_device(device)
    was_training = model.training
    model.to(target_device)
    optimizer = OPTIMIZERS[optimizer_name.strip().lower()](
        model.parameters(), lr=float(learning_rate)
    )
    criterion = nn.CrossEntropyLoss()
    history: History = []
    best_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    try:
        for epoch in range(1, epochs + 1):
            model.train()
            total_loss, correct = 0.0, 0
            for x_batch, y_batch in _batches(
                features, labels, batch_size, target_device, rng=rng
            ):
                optimizer.zero_grad(set_to_none=True)
                logits = model(x_batch)
                _validate_logits(logits, len(x_batch), y_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * len(x_batch)
                correct += int((logits.detach().argmax(dim=1) == y_batch).sum().item())

            validation = (
                None
                if X_val is None
                else evaluate_model(
                    model, X_val, y_val, batch_size=batch_size, device=target_device
                )
            )
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": total_loss / features.shape[0],
                    "train_accuracy": correct / features.shape[0],
                    "val_loss": None if validation is None else validation["loss"],
                    "val_accuracy": None if validation is None else validation["accuracy"],
                }
            )
            if verbose:
                message = (
                    f"Época {epoch}/{epochs} | "
                    f"treino: perda={history[-1]['train_loss']:.4f}, "
                    f"acurácia={history[-1]['train_accuracy']:.2%}"
                )
                if validation is not None:
                    message += (
                        f" | validação: perda={validation['loss']:.4f}, "
                        f"acurácia={validation['accuracy']:.2%}"
                    )
                print(message, flush=True)
            if patience is not None and validation is not None:
                if validation["loss"] < best_loss:
                    best_loss = validation["loss"]
                    best_state = deepcopy(model.state_dict())
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
    finally:
        model.train(was_training)
    return history


def predict_proba(
    model: nn.Module,
    X: FeatureMatrix,
    *,
    batch_size: int = 256,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Retorna probabilidades ``(amostras, classes)`` em lotes, sem gradientes.

    Um vetor NumPy 1D representa uma única amostra. O softmax é aplicado
    somente aqui, na inferência; o modelo continua produzindo logits.
    O modo train/eval anterior é restaurado ao terminar.
    """
    batch_size = _positive_integer(batch_size, "batch_size")
    features = _prepare_features(X, allow_single=True)
    target_device = _resolve_device(device)
    was_training = model.training
    model.to(target_device)
    probabilities = []
    try:
        model.eval()
        with torch.no_grad():
            for x_batch, _ in _batches(features, None, batch_size, target_device):
                logits = model(x_batch)
                _validate_logits(logits, len(x_batch))
                probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
    finally:
        model.train(was_training)
    return np.concatenate(probabilities, axis=0)


def predict(
    model: nn.Module,
    X: FeatureMatrix,
    *,
    batch_size: int = 256,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Retorna um vetor de índices de classe, com uma predição por amostra."""
    probabilities = predict_proba(model, X, batch_size=batch_size, device=device)
    return probabilities.argmax(axis=1).astype(np.int64, copy=False)
