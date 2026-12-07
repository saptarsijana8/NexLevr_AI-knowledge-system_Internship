# app.py
# the streamlit user interface. all the maths lives in embeddings.py.
# run with:  streamlit run app.py

import textwrap
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import embeddings as emb

st.set_page_config(page_title="embeddings, explained simply", layout="centered")

# one colour per product group, plus red for sentences typed by the user
group_colours = {
    "headphones": "#3b5bdb",
    "smartphones": "#12b886",
    "water bottles": "#f59f00",
    "your sentences": "#e03131",
}
own_sentence_option = "write my own sentence..."
max_custom_sentences = 10


# ---------- small helper functions ----------

def load_css():
    """read assets/style.css and apply it. the app still works if the file is missing."""
    css_path = Path(__file__).parent / "assets" / "style.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="loading the embedding model (the first run downloads about 90 mb)...")
def get_model():
    """load the model once and reuse it on every rerun."""
    return emb.load_model()


@st.cache_resource(show_spinner=False)
def get_sample_data():
    """embed the sample products and fit pca on them (done once, then cached)."""
    model = get_model()
    texts = [text for _, text in emb.sample_products]
    vectors = emb.embed_sentences(model, texts)
    pca = emb.fit_pca(vectors)
    coords = emb.project_to_2d(pca, vectors)
    return vectors, pca, coords


def score_pair(model, sentence_a, sentence_b):
    """embed two sentences and return their cosine similarity."""
    vectors = emb.embed_sentences(model, [sentence_a, sentence_b])
    return emb.cosine_similarity(vectors[0], vectors[1])


def describe_score(score):
    """turn a score into a plain-language hint. these cut-offs are rough rules of thumb only."""
    if score >= 0.6:
        return "quite close in meaning"
    if score >= 0.3:
        return "somewhat related"
    return "not much related"


def show_score(score):
    """draw the big similarity number."""
    st.markdown(
        f"<div class='score-box'><div class='score'>{score:.2f}</div>"
        f"<div class='score-label'>{describe_score(score)}</div></div>",
        unsafe_allow_html=True,
    )


def wrap_for_hover(text):
    """break long sentences into short lines so the hover box stays readable."""
    return "<br>".join(textwrap.wrap(text, 40))


def sentence_picker(label, key, default_index):
    """let the user pick a sample sentence or type their own. returns the chosen text."""
    sample_texts = [text for _, text in emb.sample_products]
    choice = st.selectbox(label, sample_texts + [own_sentence_option], index=default_index, key=f"{key}_choice")
    if choice == own_sentence_option:
        return st.text_input("your sentence", key=f"{key}_text", placeholder="type a sentence here")
    return choice


def build_plot_table(model, sample_coords, pca, custom_sentences):
    """combine sample points and custom points into one table for plotting.

    custom sentences are embedded for real, then projected with the same pca as the samples.
    returns the table and the custom embeddings (or nothing if there are no custom sentences).
    """
    rows = [
        {"x": x, "y": y, "group": group, "text": text}
        for (group, text), (x, y) in zip(emb.sample_products, sample_coords)
    ]
    custom_vectors = None
    if custom_sentences:
        custom_vectors = emb.embed_sentences(model, custom_sentences)
        custom_coords = emb.project_to_2d(pca, custom_vectors)
        for text, (x, y) in zip(custom_sentences, custom_coords):
            rows.append({"x": x, "y": y, "group": "your sentences", "text": text})
    table = pd.DataFrame(rows)
    table["hover_text"] = table["text"].apply(wrap_for_hover)
    return table, custom_vectors


def make_scatter_plot(table):
    """interactive plotly scatter plot using the pca coordinates."""
    figure = px.scatter(
        table,
        x="x",
        y="y",
        color="group",
        symbol="group",
        symbol_map={**{name: "circle" for name in group_colours}, "your sentences": "diamond"},
        color_discrete_map=group_colours,
        custom_data=["group", "hover_text"],
    )
    figure.update_traces(
        marker=dict(size=14, line=dict(width=1, color="white")),
        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<extra></extra>",
    )
    figure.update_layout(
        height=480,
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend_title_text="",
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(title="pca dimension 1", showticklabels=False, gridcolor="#eef1f8", zeroline=False),
        yaxis=dict(title="pca dimension 2", showticklabels=False, gridcolor="#eef1f8", zeroline=False),
    )
    return figure


# ---------- page ----------

load_css()

st.markdown(
    "<div class='hero'><h1>embeddings, explained simply</h1>"
    "<p>how can a computer tell that two sentences mean similar things, "
    "even when they share no words? the answer is embeddings.</p></div>",
    unsafe_allow_html=True,
)

# section 1: the idea in plain words
st.header("what is an embedding?")
st.write(
    "computers are good with numbers, not with meaning. an **embedding** is a list of numbers "
    "that represents what a piece of text is about. a model reads the text and writes down "
    "a list of numbers for it. we call that list a **vector**."
)
st.write(
    "the useful part: texts with similar meanings get similar lists of numbers. "
    "that lets a computer compare meaning by comparing numbers."
)

# section 2: three-step diagram
st.header("from text to numbers in three steps")
st.markdown(
    "<div class='step-row'>"
    "<div class='step-card'><div class='step-number'>step 1</div><div class='step-title'>write some text</div>"
    "<p>for example, a product description like \"wireless headphones with a microphone\".</p></div>"
    "<div class='arrow'>&rarr;</div>"
    "<div class='step-card'><div class='step-number'>step 2</div><div class='step-title'>the model reads it</div>"
    "<p>a trained language model turns the text into a vector, a long list of numbers.</p></div>"
    "<div class='arrow'>&rarr;</div>"
    "<div class='step-card'><div class='step-number'>step 3</div><div class='step-title'>compare the numbers</div>"
    "<p>vectors that point in a similar direction mean the texts are similar in meaning.</p></div>"
    "</div>",
    unsafe_allow_html=True,
)

# everything below needs the model, so load it now and stop with a clear message if that fails
try:
    model = get_model()
    sample_vectors, pca, sample_coords = get_sample_data()
except Exception as error:
    st.error(
        "the embedding model could not be loaded. check your internet connection "
        "(the model is downloaded on the first run) and that you ran "
        "`pip install -r requirements.txt`."
    )
    st.caption(f"technical detail: {error}")
    st.stop()

# section 3: a real vector
st.header("what does a vector look like?")
first_text = emb.sample_products[0][1]
first_vector = sample_vectors[0]
shown_numbers = ", ".join(f"{value:.3f}" for value in first_vector[:8])
st.write(f"this is the real embedding the model made for: *\"{first_text}\"*")
st.markdown(
    f"<div class='vector-box'>[ {shown_numbers}, ... ]</div>",
    unsafe_allow_html=True,
)
st.caption(
    f"only the first 8 of {len(first_vector)} numbers are shown. "
    "no single number means something on its own. the meaning is in all of them together."
)

# section 4: similar vs unrelated, with live scores
st.header("similar meaning, similar numbers")
st.write(
    "we measure how close two vectors are with **cosine similarity**. it compares the "
    "*direction* of the two vectors. the score is usually between 0 and 1 for everyday text: "
    "a higher number means the meanings are closer. these two examples are calculated live:"
)
example_base = "a cheap pair of earphones"
example_close = "affordable earbuds for listening to music"
example_far = "a steel bottle for cold water"
try:
    close_score = score_pair(model, example_base, example_close)
    far_score = score_pair(model, example_base, example_far)
    left, right = st.columns(2)
    with left:
        st.write(f"*\"{example_base}\"*  \nvs  \n*\"{example_close}\"*")
        show_score(close_score)
    with right:
        st.write(f"*\"{example_base}\"*  \nvs  \n*\"{example_far}\"*")
        show_score(far_score)
except Exception as error:
    st.error(f"could not calculate the example scores: {error}")

st.info(
    "a similarity score is not a percentage and not a probability. it only says how close "
    "two sentences are in meaning, according to this model. two sentences can mean the same "
    "thing and be worded completely differently."
)

# section 5: interactive map
st.header("see it on a map")
st.write(
    "each dot is one sentence. a vector has 384 numbers, which we cannot draw, so we use **pca** "
    "to squash them down to 2 numbers (x and y). pca keeps as much of the pattern as it can, "
    "but squashing loses some information. similar sentences usually end up near each other, "
    "but not every similar pair will be side by side. hover over a dot to read the sentence."
)
custom_text = st.text_area(
    "add your own sentences (one per line, up to 10)",
    placeholder="a pair of earphones for running\nmy phone battery dies too fast",
    height=110,
)
custom_sentences = [line.strip() for line in custom_text.splitlines() if line.strip()]
if len(custom_sentences) > max_custom_sentences:
    st.warning(f"only the first {max_custom_sentences} sentences will be used.")
    custom_sentences = custom_sentences[:max_custom_sentences]

try:
    plot_table, custom_vectors = build_plot_table(model, sample_coords, pca, custom_sentences)
    st.plotly_chart(make_scatter_plot(plot_table), width="stretch")

    # show which sample product each custom sentence is closest to
    if custom_vectors is not None:
        st.subheader("how your sentences compare")
        sample_texts = [text for _, text in emb.sample_products]
        result_rows = []
        for sentence, vector in zip(custom_sentences, custom_vectors):
            scores = emb.similarity_to_all(vector, sample_vectors)
            best_index = max(range(len(scores)), key=lambda i: scores[i])
            result_rows.append({
                "your sentence": sentence,
                "most similar sample": sample_texts[best_index],
                "group": emb.sample_products[best_index][0],
                "similarity score": round(scores[best_index], 3),
            })
        st.dataframe(pd.DataFrame(result_rows), width="stretch", hide_index=True)
except Exception as error:
    st.error(f"could not build the map: {error}")

# section 6: compare any two sentences
st.header("compare two sentences")
st.write("pick two sample sentences or write your own, then see how close their meanings are.")
left, right = st.columns(2)
with left:
    sentence_a = sentence_picker("sentence a", "a", default_index=0)
with right:
    sentence_b = sentence_picker("sentence b", "b", default_index=1)

if not sentence_a.strip() or not sentence_b.strip():
    st.warning("please fill in both sentences to compare them.")
else:
    try:
        pair_score = score_pair(model, sentence_a, sentence_b)
        show_score(pair_score)
        st.caption(
            "this score measures closeness in meaning, not whether the sentences are identical, "
            "and it is not a percentage of certainty. use it to compare pairs with each other."
        )
    except Exception as error:
        st.error(f"could not compare the sentences: {error}")

st.markdown(
    "<p class='note'>built with sentence-transformers (all-minilm-l6-v2), scikit-learn, plotly and streamlit.</p>",
    unsafe_allow_html=True,
)
