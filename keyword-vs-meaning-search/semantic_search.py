"""Meaning-based search using Sentence Transformers embeddings.

The model all-MiniLM-L6-v2 converts a text into a vector of 384 numbers
(an embedding). Texts with similar meaning end up close together, even when
they use different words. Cosine similarity measures that closeness.
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

MODEL_NAME = "all-MiniLM-L6-v2"


def load_model():
    """Load the Sentence Transformers model (call this once and reuse it).

    Raises a RuntimeError with a helpful message if the package is missing or
    the model cannot be loaded (for example, no internet on the first run).
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError(
            "The 'sentence-transformers' package is not installed. "
            "Run: pip install -r requirements.txt"
        ) from error

    try:
        return SentenceTransformer(MODEL_NAME)
    except Exception as error:
        raise RuntimeError(
            f"Could not load the model '{MODEL_NAME}'. The first run downloads it "
            "(about 90 MB), so please check your internet connection and try again. "
            f"Original error: {error}"
        ) from error


def embed_texts(model, texts):
    """Convert a list of texts into a 2D numpy array of embeddings."""
    return np.asarray(model.encode(list(texts)))


def semantic_search(query, products, model, product_embeddings, top_k=5):
    """Rank products by cosine similarity between query and product embeddings."""
    query_embedding = embed_texts(model, [query])
    scores = cosine_similarity(query_embedding, product_embeddings).ravel()

    ranked_positions = scores.argsort()[::-1][:top_k]

    results = products.iloc[ranked_positions].copy()
    results["score"] = scores[ranked_positions]
    results.insert(0, "rank", range(1, len(results) + 1))
    return results.reset_index(drop=True)
