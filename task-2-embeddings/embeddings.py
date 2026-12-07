# embeddings.py
# all the "real work" lives here: loading the model, turning text into vectors,
# comparing vectors with cosine similarity, and squashing them to 2d with pca.
# this file does not import streamlit, so it can be tested on its own.

import numpy as np
from sklearn.decomposition import PCA

model_name = "all-MiniLM-L6-v2"

# sample product descriptions, grouped by product type.
# the groups are only labels used for colouring the plot.
# the positions on the map come from the real embeddings, not from these labels.
sample_products = [
    ("headphones", "wireless over-ear headphones with active noise cancellation and 30 hours of battery life"),
    ("headphones", "comfortable bluetooth earbuds with deep bass and a charging case"),
    ("headphones", "studio headphones with clear sound for music and gaming"),
    ("headphones", "noise cancelling headset with a built-in microphone for calls"),
    ("smartphones", "smartphone with a 6.5 inch oled display and a 50 megapixel camera"),
    ("smartphones", "5g mobile phone with fast processor and all-day battery"),
    ("smartphones", "touchscreen phone with face unlock and a dual-lens camera"),
    ("smartphones", "budget android phone with large screen and 128 gb storage"),
    ("water bottles", "insulated stainless steel water bottle that keeps drinks cold for 24 hours"),
    ("water bottles", "reusable leak-proof bottle for the gym, made of bpa-free plastic"),
    ("water bottles", "vacuum flask that keeps coffee hot and fits in a cup holder"),
    ("water bottles", "lightweight sports bottle with a flip-top lid and carry loop"),
]


def load_model():
    """download (first run only) and load the sentence-transformers model."""
    # imported here so that a missing install gives a clear error message
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError(
            "sentence-transformers is not installed. run: pip install -r requirements.txt"
        ) from error
    return SentenceTransformer(model_name)


def clean_sentences(sentences):
    """strip spaces and drop empty entries. raises an error if nothing is left."""
    cleaned = [s.strip() for s in sentences if isinstance(s, str) and s.strip()]
    if not cleaned:
        raise ValueError("please enter at least one sentence.")
    return cleaned


def embed_sentences(model, sentences):
    """turn a list of sentences into a 2d numpy array (one row per sentence).

    all-minilm-l6-v2 gives each sentence a vector of 384 numbers.
    """
    cleaned = clean_sentences(sentences)
    return np.asarray(model.encode(cleaned), dtype=float)


def cosine_similarity(vector_a, vector_b):
    """cosine similarity = dot product / (length of a * length of b).

    it compares the direction of two vectors, not their length.
    result is between -1 and 1. higher means closer in meaning.
    """
    length_a = np.linalg.norm(vector_a)
    length_b = np.linalg.norm(vector_b)
    if length_a == 0 or length_b == 0:
        raise ValueError("cannot compare an all-zero vector.")
    return float(np.dot(vector_a, vector_b) / (length_a * length_b))


def similarity_to_all(vector, matrix):
    """cosine similarity between one vector and every row of a matrix."""
    return [cosine_similarity(vector, row) for row in matrix]


def fit_pca(embeddings):
    """fit pca on real embeddings so we can project them to 2 dimensions."""
    embeddings = np.asarray(embeddings, dtype=float)
    if embeddings.ndim != 2 or embeddings.shape[0] < 2:
        raise ValueError("pca needs at least 2 embeddings.")
    pca = PCA(n_components=2)
    pca.fit(embeddings)
    return pca


def project_to_2d(pca, embeddings):
    """use a fitted pca to turn embeddings into (x, y) coordinates."""
    return pca.transform(np.asarray(embeddings, dtype=float))
