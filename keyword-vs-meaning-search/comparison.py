"""Compare the keyword (TF-IDF) results with the meaning (embedding) results.

All explanations are generated from the real results of the two searches. Nothing
here decides or changes the rankings.
"""

from keyword_search import shared_words

# The three predefined demonstration queries.
DEMO_QUERIES = {
    "Running Comfort": "I need shoes for running long distances without hurting my feet.",
    "Outdoor Grip": "I need footwear that gives me better grip on slippery outdoor surfaces.",
    "Summer Exercise Clothing": "Clothes that keep me cool while exercising in summer.",
}


def compare_results(keyword_results, semantic_results):
    """Split the products into: in both lists, only keyword, only semantic."""
    keyword_ids = list(keyword_results["product_id"])
    semantic_ids = list(semantic_results["product_id"])

    return {
        "both": [pid for pid in keyword_ids if pid in semantic_ids],
        "only_keyword": [pid for pid in keyword_ids if pid not in semantic_ids],
        "only_semantic": [pid for pid in semantic_ids if pid not in keyword_ids],
    }


def explain_only_keyword(query, product, vectorizer):
    """Explain why a product appeared in the keyword top 5 but not the semantic top 5."""
    words = shared_words(query, product["description"], vectorizer)
    word_text = ", ".join(f"'{w}'" for w in words)
    return (
        f"Its description contains the query word(s) {word_text}, so TF-IDF could match it. "
        "The embedding model compares overall meaning, and it ranked other products "
        "closer to what the query describes, so matching words alone were not enough here."
    )


def explain_only_semantic(query, product, vectorizer):
    """Explain why a product appeared in the semantic top 5 but not the keyword top 5."""
    words = shared_words(query, product["description"], vectorizer)
    if not words:
        return (
            "Its description shares no words with the query, so TF-IDF gave it a score of 0 "
            "and it could not appear. The embedding model still placed it among its closest "
            "matches because the overall meaning of the text is similar to the query."
        )
    word_text = ", ".join(f"'{w}'" for w in words)
    return (
        f"It shares only {word_text} with the query, which was not enough to reach the "
        "TF-IDF top 5. The embedding model compared the whole meaning of the description "
        "with the query and ranked it higher."
    )


def build_difference_report(query, keyword_results, semantic_results, vectorizer):
    """Build the difference analysis shown in the app.

    Returns a dictionary with the three groups. Each group is a list of
    (product_name, category, explanation) tuples.
    """
    groups = compare_results(keyword_results, semantic_results)
    all_results = {}
    for table in (keyword_results, semantic_results):
        for _, row in table.iterrows():
            all_results[row["product_id"]] = row

    report = {"both": [], "only_keyword": [], "only_semantic": []}

    for pid in groups["both"]:
        row = all_results[pid]
        report["both"].append((row["product_name"], row["category"], ""))

    for pid in groups["only_keyword"]:
        row = all_results[pid]
        report["only_keyword"].append(
            (row["product_name"], row["category"], explain_only_keyword(query, row, vectorizer))
        )

    for pid in groups["only_semantic"]:
        row = all_results[pid]
        report["only_semantic"].append(
            (row["product_name"], row["category"], explain_only_semantic(query, row, vectorizer))
        )

    return report


if __name__ == "__main__":
    # Command-line check: run both methods on the three demo queries and print the
    # real top 5 lists. Needs sentence-transformers; keyword results print either way.
    from dataset import load_products
    from keyword_search import build_keyword_index, keyword_search
    from semantic_search import load_model, embed_texts, semantic_search

    products = load_products()
    vectorizer, tfidf_matrix = build_keyword_index(products["description"])

    try:
        model = load_model()
        product_embeddings = embed_texts(model, products["description"])
    except RuntimeError as error:
        model = None
        print(f"[Semantic search unavailable] {error}\n")

    for title, query in DEMO_QUERIES.items():
        print("=" * 80)
        print(f"{title}: {query}")

        keyword_results = keyword_search(query, products, vectorizer, tfidf_matrix)
        print("\n  Keyword search (TF-IDF):")
        for _, row in keyword_results.iterrows():
            print(f"    {row['rank']}. {row['product_name']} [{row['category']}] "
                  f"similarity={row['score']:.3f}")

        if model is None:
            continue

        semantic_results = semantic_search(query, products, model, product_embeddings)
        print("\n  Meaning search (embeddings):")
        for _, row in semantic_results.iterrows():
            print(f"    {row['rank']}. {row['product_name']} [{row['category']}] "
                  f"similarity={row['score']:.3f}")

        groups = compare_results(keyword_results, semantic_results)
        print(f"\n  In both: {len(groups['both'])} | only keyword: "
              f"{len(groups['only_keyword'])} | only semantic: {len(groups['only_semantic'])}")
