"""Streamlit app: Keyword Search (TF-IDF) vs Meaning Search (embeddings).

Run with:  streamlit run app.py
"""

import streamlit as st

from comparison import DEMO_QUERIES, build_difference_report
from dataset import load_products
from keyword_search import build_keyword_index, keyword_search
from semantic_search import MODEL_NAME, embed_texts, load_model, semantic_search

TOP_K = 5

st.set_page_config(page_title="Keyword Search vs Meaning Search", layout="wide")


# ---------------------------------------------------------------------------
# Cached loaders: the dataset, TF-IDF index and embedding model are built once.
# ---------------------------------------------------------------------------
@st.cache_data
def get_products():
    return load_products()


@st.cache_resource
def get_keyword_index():
    products = get_products()
    return build_keyword_index(products["description"])


@st.cache_resource(show_spinner="Loading the embedding model (the first run downloads it)...")
def get_semantic_index():
    products = get_products()
    model = load_model()
    product_embeddings = embed_texts(model, products["description"])
    return model, product_embeddings


# ---------------------------------------------------------------------------
# Button callbacks: both buttons store the query that will be searched.
# ---------------------------------------------------------------------------
def run_search():
    st.session_state["active_query"] = st.session_state.get("query_text", "").strip()


def use_demo_query(query):
    st.session_state["query_text"] = query
    st.session_state["active_query"] = query


def show_result_cards(results):
    """Display one bordered card per result."""
    for _, row in results.iterrows():
        with st.container(border=True):
            st.markdown(f"**{row['rank']}. {row['product_name']}**")
            st.caption(f"{row['category']}  |  Similarity score: {row['score']:.3f}")
            st.write(row["description"])


def show_group(title, items, show_reason):
    """Display one group of the difference analysis."""
    st.markdown(f"**{title}**")
    if not items:
        st.write("None.")
        return
    for name, category, explanation in items:
        st.markdown(f"- **{name}** ({category})")
        if show_reason and explanation:
            st.caption(explanation)


products = get_products()

# ---------------------------------------------------------------------------
# A. Header
# ---------------------------------------------------------------------------
st.title("Keyword Search vs Meaning Search")
st.write(
    "This project searches 50 Nike product descriptions in two different ways and "
    "shows the results side by side."
)
st.write(
    "**Keyword search (TF-IDF)** looks for the exact words from your query. "
    "**Meaning search (embeddings)** converts text into numbers that capture meaning, so it "
    "can find related products even when the words are different. Comparing them shows "
    "the practical difference between matching words and understanding what a person asks for."
)

# ---------------------------------------------------------------------------
# B. Dataset overview
# ---------------------------------------------------------------------------
st.header("Dataset overview")
category_counts = products["category"].value_counts().rename_axis("Category").reset_index(name="Products")

metric_col, table_col = st.columns([1, 2])
with metric_col:
    st.metric("Total products", len(products))
    st.metric("Categories", len(category_counts))
with table_col:
    st.dataframe(category_counts, hide_index=True)

with st.expander("View all 50 product descriptions"):
    st.dataframe(
        products.rename(
            columns={
                "product_id": "Product ID",
                "product_name": "Product Name",
                "category": "Category",
                "description": "Product Description",
            }
        ),
        hide_index=True,
    )

# ---------------------------------------------------------------------------
# C. Search section
# ---------------------------------------------------------------------------
st.header("Search")
st.text_input(
    "Enter a search query",
    key="query_text",
    placeholder="For example: lightweight jacket for rainy runs",
)
st.button("Search", type="primary", on_click=run_search)

st.write("Or try one of the demonstration queries:")
demo_columns = st.columns(len(DEMO_QUERIES))
for column, (demo_title, demo_query) in zip(demo_columns, DEMO_QUERIES.items()):
    with column:
        st.button(demo_title, key=f"demo_{demo_title}", on_click=use_demo_query, args=(demo_query,))
        st.caption(demo_query)

# ---------------------------------------------------------------------------
# D. Search results comparison
# ---------------------------------------------------------------------------
active_query = st.session_state.get("active_query")

if active_query is None:
    st.info("Type a query and press Search, or choose a demonstration query.")
elif active_query == "":
    st.warning("The search box is empty. Please type a query first.")
else:
    st.header("Search results")
    st.write(f"Query used for both methods: **{active_query}**")

    # Keyword search (always available)
    vectorizer, tfidf_matrix = get_keyword_index()
    keyword_results = keyword_search(active_query, products, vectorizer, tfidf_matrix, TOP_K)

    # Semantic search (needs sentence-transformers and the model download)
    semantic_results = None
    semantic_error = None
    try:
        model, product_embeddings = get_semantic_index()
        semantic_results = semantic_search(active_query, products, model, product_embeddings, TOP_K)
    except RuntimeError as error:
        semantic_error = str(error)

    left, right = st.columns(2)
    with left:
        st.subheader("Keyword Search (TF-IDF)")
        if keyword_results.empty:
            st.info("No product description shares a word with this query, so TF-IDF returned nothing.")
        else:
            show_result_cards(keyword_results)
    with right:
        st.subheader("Meaning Search (Embeddings)")
        if semantic_error:
            st.error(semantic_error)
        else:
            show_result_cards(semantic_results)

    st.caption(
        "Scores are cosine similarity values produced by each algorithm. They are not accuracy "
        "or relevance percentages, and the two methods use different scales, so do not compare "
        "a TF-IDF score directly with an embedding score."
    )

    # -----------------------------------------------------------------------
    # E. Difference analysis
    # -----------------------------------------------------------------------
    if semantic_results is not None:
        st.header("Difference analysis")
        report = build_difference_report(active_query, keyword_results, semantic_results, vectorizer)

        if not report["only_keyword"] and not report["only_semantic"]:
            st.info("Both methods returned the same products for this query.")

        col_both, col_kw, col_sem = st.columns(3)
        with col_both:
            show_group("In both top 5 lists", report["both"], show_reason=False)
        with col_kw:
            show_group("Only in keyword search", report["only_keyword"], show_reason=True)
        with col_sem:
            show_group("Only in meaning search", report["only_semantic"], show_reason=True)

        st.subheader("Why do the results differ?")
        st.markdown(
            "- **Keyword search (TF-IDF)** compares the words in your query with the words in each "
            "description. It gives more weight to words that are rare across the dataset. It does not "
            "know that 'cushioned' and 'hurting my feet' are related, and it treats 'shoe' and "
            "'shoes' as different words.\n"
            "- **Meaning search (embeddings)** converts the query and each description into a vector "
            "of numbers that represents its overall meaning. Texts with similar meaning get "
            "similar vectors, so a product can rank high without sharing any words with the query.\n"
            "- **Neither method is always better.** Keyword search is predictable and good at exact "
            "terms, names and model numbers. Meaning search handles natural phrasing but can also "
            "return products that are only loosely related."
        )

# ---------------------------------------------------------------------------
# F. Conclusion
# ---------------------------------------------------------------------------
st.header("Conclusion")
st.write(
    "Keyword search is useful when users know the exact words they want to find, while "
    "semantic search is useful when users describe their needs naturally or use different words "
    f"with similar meanings. This app uses TF-IDF for keyword search and the {MODEL_NAME} "
    "model for meaning search. Each approach has advantages and limitations."
)
