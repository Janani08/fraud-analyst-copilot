"""Retrieve source-grounded financial fraud guidance."""

import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_policies(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def retrieve_policies(query, policies, top_k=3):
    if not query.strip() or not policies or top_k < 1:
        return []

    documents = [
        f"{policy['title']} {policy['text']}"
        for policy in policies
    ]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
    )

    document_vectors = vectorizer.fit_transform(documents)
    query_vector = vectorizer.transform([query])

    scores = cosine_similarity(
        query_vector, document_vectors
    )[0]

    ranked = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True,
    )

    return [
        {**policies[i], "relevance_score": float(scores[i])}
        for i in ranked[:top_k]
        if scores[i] > 0
    ]