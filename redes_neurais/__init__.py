"""Componentes reutilizáveis da aula prática de redes neurais."""

from .data import DataSplits, load_mnist_csv, load_mnist_data, normalize_pixels
from .inference import SentimentPrediction, analyze_sentence
from .models import build_mlp
from .text import PortuguesePreprocessor, TextData, load_reviews_csv, prepare_text_data
from .training import evaluate_model, predict, predict_proba, set_seed, train_model

__all__ = [
    "DataSplits", "load_mnist_csv", "load_mnist_data", "normalize_pixels",
    "build_mlp", "PortuguesePreprocessor", "TextData", "load_reviews_csv",
    "prepare_text_data", "evaluate_model", "predict", "predict_proba",
    "set_seed", "train_model",
    "SentimentPrediction", "analyze_sentence",
]
