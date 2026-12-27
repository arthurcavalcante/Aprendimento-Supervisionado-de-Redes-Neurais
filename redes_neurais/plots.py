"""Gráficos reutilizáveis de aprendizado, dígitos e classificação."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


def plot_history(history: Sequence[dict]):
    """Plota perdas e acurácias registradas pelo treinamento."""
    if not history:
        raise ValueError("O histórico de treinamento está vazio.")
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for axis, key, title in zip(axes, ("loss", "accuracy"), ("Perda", "Acurácia")):
        axis.plot(epochs, [row[f"train_{key}"] for row in history], label="Treino")
        if all(row.get(f"val_{key}") is not None for row in history):
            axis.plot(epochs, [row[f"val_{key}"] for row in history], label="Validação")
        axis.set(xlabel="Época", ylabel=title, title=f"{title} por época")
        axis.grid(alpha=0.2)
        axis.legend()
    axes[1].set_ylim(0, 1.03)
    return figure, axes


def plot_confusion(y_true, y_pred, *, class_names: Sequence[str]):
    """Mantém todas as classes visíveis, mesmo se alguma não for prevista."""
    labels = np.arange(len(class_names))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    figure, axis = plt.subplots(figsize=(7, 6), constrained_layout=True)
    ConfusionMatrixDisplay(matrix, display_labels=class_names).plot(
        ax=axis, cmap="Blues", colorbar=False
    )
    axis.set(xlabel="Classe prevista", ylabel="Classe real", title="Matriz de confusão")
    return figure, axis


def plot_digit(pixels, true_label: int, predicted_label: int | None = None):
    """Mostra uma imagem MNIST normalizada, com rótulo e previsão opcionais."""
    image = np.asarray(pixels)
    if image.size != 784:
        raise ValueError("Uma imagem MNIST deve conter 784 pixels.")
    figure, axis = plt.subplots(figsize=(3, 3), constrained_layout=True)
    axis.imshow(image.reshape(28, 28), cmap="gray", vmin=0, vmax=1)
    title = f"Dígito real: {int(true_label)}"
    if predicted_label is not None:
        title += f" | Previsto: {int(predicted_label)}"
    axis.set_title(title)
    axis.axis("off")
    return figure, axis
