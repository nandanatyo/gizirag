"""Answer metrics: Exact Match, token F1 (SQuAD definition) and BERTScore.

Normalization follows SQuAD (lower case, punctuation removed, whitespace collapsed)
except that the English article removal is not applied, because it has no meaning for
Indonesian. Stopwords are kept, as in the manual calculation of Subbab 4.4.6.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from collections.abc import Sequence

import numpy as np


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text)
    return " ".join(text.split())


def exact_match(prediction: str, reference: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(reference))


def token_f1(prediction: str, reference: str) -> float:
    pred = normalize_answer(prediction).split()
    ref = normalize_answer(reference).split()
    if not pred or not ref:
        return float(pred == ref)
    common = sum((Counter(pred) & Counter(ref)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred)
    recall = common / len(ref)
    return 2 * precision * recall / (precision + recall)


def bertscore(
    predictions: Sequence[str],
    references: Sequence[str],
    model_type: str = "xlm-roberta-large",
    batch_size: int = 32,
    device: str | None = None,
) -> dict[str, np.ndarray]:
    """BERTScore precision, recall and F1 with an explicitly fixed model."""
    from bert_score import score

    precision, recall, f1 = score(
        list(predictions),
        list(references),
        model_type=model_type,
        batch_size=batch_size,
        device=device,
        verbose=False,
    )
    return {"precision": precision.numpy(), "recall": recall.numpy(), "f1": f1.numpy()}
