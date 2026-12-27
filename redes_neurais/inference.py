"""Inferência de sentimento usando o mesmo TF-IDF aprendido no treino."""

from dataclasses import dataclass

from .training import predict_proba


@dataclass(frozen=True)
class SentimentPrediction:
    label: str
    positive_probability: float


def analyze_sentence(model, vectorizer, sentence: str) -> SentimentPrediction:
    """Retorna a classe e sua probabilidade; não representa calibração."""
    if not isinstance(sentence, str) or not sentence.strip():
        raise ValueError("Digite uma avaliação não vazia.")
    features = vectorizer.transform([sentence])
    if features.nnz == 0:
        raise ValueError("O texto não contém termos conhecidos pelo vocabulário do modelo.")
    probabilities = predict_proba(model, features)
    if probabilities.shape != (1, 2):
        raise ValueError("A análise de sentimentos exige um modelo com duas classes.")
    positive = float(probabilities[0, 1])
    label = "positiva" if int(probabilities[0].argmax()) == 1 else "negativa"
    return SentimentPrediction(label, positive)
