"""Keyword search using TF-IDF (lexical matching, NOT embeddings).

TF-IDF turns each text into a vector of word weights. A word gets a high
weight when it appears often in one description but rarely across all
descriptions. The query is converted with the same vocabulary, and cosine
similarity ranks the products. Only words that literally appear in the
descriptions can contribute to a score.
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def build_keyword_index(descriptions):
    """Fit a TF-IDF vectorizer on the product descriptions.

    Returns the fitted vectorizer and the TF-IDF matrix (one row per product).
    """
    vectorizer = TfidfVectorizer(lowercase=True, stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(descriptions)
    return vectorizer, tfidf_matrix


def keyword_search(query, products, vectorizer, tfidf_matrix, top_k=5):
    """Rank products by TF-IDF cosine similarity to the query.

    Products with a score of 0 share no words with the query, so they are not
    returned. This means fewer than top_k rows can come back.
    """
    query_vector = vectorizer.transform([query])
    scores = cosine_similarity(query_vector, tfidf_matrix).ravel()

    ranked_positions = scores.argsort()[::-1][:top_k]
    ranked_positions = [pos for pos in ranked_positions if scores[pos] > 0]

    results = products.iloc[ranked_positions].copy()
    results["score"] = scores[ranked_positions]
    results.insert(0, "rank", range(1, len(results) + 1))
    return results.reset_index(drop=True)


def shared_words(query, description, vectorizer):
    """Return the query words (after TF-IDF cleaning) that appear in a description."""
    analyzer = vectorizer.build_analyzer()
    query_words = set(analyzer(query))
    description_words = set(analyzer(description))
    return sorted(query_words & description_words)


def query_words_in_vocabulary(query, vectorizer):
    """Return the query words that exist in the TF-IDF vocabulary at all."""
    analyzer = vectorizer.build_analyzer()
    return sorted(word for word in set(analyzer(query)) if word in vectorizer.vocabulary_)
