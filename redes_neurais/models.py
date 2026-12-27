"""Construção de perceptrons multicamadas para classificação supervisionada."""

from math import isfinite
from numbers import Integral, Real

from torch import nn


ACTIVATIONS: dict[str, type[nn.Module]] = {
    "relu": nn.ReLU,
    "leakyrelu": nn.LeakyReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "sigmoid": nn.Sigmoid,
    "tanh": nn.Tanh,
}


def build_mlp(
    input_size: int,
    num_classes: int,
    *,
    hidden_size: int = 128,
    activation: str = "relu",
    dropout: float = 0.0,
) -> nn.Sequential:
    """Cria uma rede com uma camada oculta e saída em logits.

    Aceita ReLU, LeakyReLU, GELU, SiLU, Sigmoid e Tanh sem distinguir
    maiúsculas de minúsculas. ``leaky_relu`` também é aceito. ``dropout``
    deve estar em [0, 1); zero desativa essa camada.

    A entrada pode ter formato ``(lote, atributos)`` ou conter imagens,
    pois a primeira camada achata cada amostra. A última camada é linear:
    ``CrossEntropyLoss`` recebe logits, sem softmax aplicado pelo modelo.
    Para reproduzir os pesos iniciais, use ``set_seed`` antes desta função.
    """
    for name, value in (
        ("input_size", input_size),
        ("hidden_size", hidden_size),
        ("num_classes", num_classes),
    ):
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise ValueError(f"{name} deve ser um inteiro positivo.")
    if num_classes < 2:
        raise ValueError("num_classes deve ser pelo menos 2.")
    if not isinstance(activation, str):
        raise ValueError("activation deve ser o nome de uma ativação disponível.")
    activation_name = activation.strip().lower().replace("_", "")
    if activation_name not in ACTIVATIONS:
        raise ValueError(
            "Ativação inválida. Use ReLU, LeakyReLU, GELU, SiLU, Sigmoid ou Tanh."
        )
    if (
        isinstance(dropout, bool)
        or not isinstance(dropout, Real)
        or not isfinite(dropout)
        or not 0 <= dropout < 1
    ):
        raise ValueError("dropout deve ser um número finito no intervalo [0, 1).")

    layers: list[nn.Module] = [
        nn.Flatten(start_dim=1),
        nn.Linear(int(input_size), int(hidden_size)),
        ACTIVATIONS[activation_name](),
    ]
    if dropout > 0:
        layers.append(nn.Dropout(float(dropout)))
    layers.append(nn.Linear(int(hidden_size), int(num_classes)))
    return nn.Sequential(*layers)
