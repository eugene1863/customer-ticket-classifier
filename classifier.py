from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


DATA_PATH = Path(__file__).parent / "data" / "tickets.csv"


class TicketClassifier:
    """Train and serve a text classifier for customer support tickets."""

    def __init__(self, data_path: Path = DATA_PATH) -> None:
        self.data_path = data_path
        self.pipeline = self._build_pipeline()
        self.categories: list[str] = []
        self.sample_count = 0
        self._train()

    @staticmethod
    def _build_pipeline() -> Pipeline:
        return Pipeline(
            [
                ("vectorizer", TfidfVectorizer(lowercase=True, ngram_range=(1, 2))),
                ("classifier", MultinomialNB(alpha=0.1)),
            ]
        )

    def _train(self) -> None:
        dataset = pd.read_csv(self.data_path)
        required_columns = {"text", "category"}
        if not required_columns.issubset(dataset.columns):
            raise ValueError("Training data must contain text and category columns")
        if dataset["text"].isna().any() or dataset["category"].isna().any():
            raise ValueError("Training data cannot contain empty text or category values")

        self.pipeline.fit(dataset["text"], dataset["category"])
        self.categories = sorted(dataset["category"].unique().tolist())
        self.sample_count = len(dataset)

    def predict(self, text: str) -> tuple[str, float]:
        probabilities = self.pipeline.predict_proba([text])[0]
        best_index = probabilities.argmax()
        category = str(self.pipeline.classes_[best_index])
        confidence = float(probabilities[best_index])
        return category, confidence
