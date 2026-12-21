"""Retrieval-based customer support chatbot using TF-IDF and cosine similarity."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class ChatResult:
    answer: str
    confidence: float
    category: str | None
    matched_question: str | None
    escalated: bool


class CustomerSupportBot:
    def __init__(self, faq_path: str | Path, confidence_threshold: float = 0.22):
        self.faq_path = Path(faq_path)
        self.confidence_threshold = confidence_threshold
        self.faq: list[dict[str, str]] = self._load_faq()
        if not self.faq:
            raise ValueError("FAQ knowledge base is empty.")
        questions = [item["question"] for item in self.faq]
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.question_matrix = self.vectorizer.fit_transform(questions)

    def _load_faq(self) -> list[dict[str, str]]:
        with self.faq_path.open("r", encoding="utf-8") as file:
            data: Any = json.load(file)
        required = {"category", "question", "answer"}
        if not isinstance(data, list) or any(not required.issubset(row) for row in data):
            raise ValueError("FAQ must be a list of objects with category, question, and answer.")
        return data

    def answer(self, message: str) -> ChatResult:
        message = message.strip()
        if not message:
            return ChatResult(
                answer="Please enter a question so I can help.", confidence=0.0,
                category=None, matched_question=None, escalated=False,
            )

        query_vector = self.vectorizer.transform([message])
        scores = cosine_similarity(query_vector, self.question_matrix).flatten()
        best_index = int(scores.argmax())
        confidence = float(scores[best_index])
        best_match = self.faq[best_index]

        if confidence < self.confidence_threshold:
            return ChatResult(
                answer=("I'm not confident I understood your question. Please rephrase it, "
                        "or contact our human support team for further assistance."),
                confidence=confidence, category=None, matched_question=None, escalated=True,
            )

        return ChatResult(
            answer=best_match["answer"], confidence=confidence,
            category=best_match["category"], matched_question=best_match["question"],
            escalated=False,
        )
