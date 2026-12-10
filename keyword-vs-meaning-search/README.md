# Keyword Search vs Meaning Search

A small Streamlit app that searches 50 Nike product descriptions in two ways and shows the results side by side:

1. **Keyword search** with TF-IDF (matches words)
2. **Meaning search** with sentence embeddings (matches meaning)

Everything runs locally. No paid APIs, databases or accounts.

## Quest objective

Built for the **NexLevr – AI Knowledge** quest: show at least three queries where keyword search and meaning-based search return different results, and explain why. The goal is to show the practical difference between matching exact words and understanding what a query means.

## Technologies used

| Tool | Purpose |
| --- | --- |
| Python | Main language |
| Streamlit | Interactive interface |
| Pandas | Dataset management |
| Scikit-learn | TF-IDF vectors and cosine similarity |
| Sentence Transformers (`all-MiniLM-L6-v2`) | Text embeddings |

## How keyword search works

`keyword_search.py` uses `TfidfVectorizer` from Scikit-learn. TF-IDF is **not** an embedding model: it is a word-counting method.

1. Each description becomes a vector of word weights. A word gets a higher weight if it is frequent in that description but rare across all 50 descriptions.
2. The query is converted with the same vocabulary.
3. Cosine similarity between the query vector and each product vector gives a similarity score.
4. The top 5 products with a score above 0 are shown.

Only words that literally appear in a description can add to its score. The vectorizer does no stemming, so "shoe" and "shoes" are different words, and it cannot know that "cushioning" relates to "hurting my feet".

## How semantic search works

`semantic_search.py` uses the pretrained `all-MiniLM-L6-v2` model.

1. The model turns every description into an embedding (a vector of 384 numbers) once, when the app starts.
2. The query is turned into an embedding with the same model.
3. Cosine similarity between the query embedding and each product embedding gives a similarity score.
4. The top 5 products are shown.

Texts with similar meaning tend to have similar embeddings, so a product can rank high without sharing words with the query. This is not guaranteed: the model can also rank loosely related products highly.

## Dataset details

- Exactly **50** products in `dataset.py`, each with Product ID, Product Name, Category and Product Description.
- 8 categories: Running Shoes (9), Basketball Shoes (5), Training Shoes (5), Sportswear (6), T-Shirts (7), Shorts (6), Jackets (6), Accessories (6).
- The descriptions were written for this project, inspired by Nike product lines. They are **not** official Nike copy, and some specifications are illustrative.
- `load_products()` checks that there are exactly 50 products with no duplicate IDs or descriptions.

## Project structure

```
keyword-vs-meaning-search/
├── app.py               # Streamlit interface
├── dataset.py           # The 50 products
├── keyword_search.py    # TF-IDF keyword search
├── semantic_search.py   # Embedding-based search
├── comparison.py        # Compares the two result lists + demo queries
├── requirements.txt
├── README.md
└── assets/
    └── screenshots/     # Put your screenshots here
```

## Installation

Python 3.9 or newer is recommended. On Windows, open a terminal in the project folder:

```
pip install -r requirements.txt
```

The first time the semantic search runs, `all-MiniLM-L6-v2` (about 90 MB) is downloaded, so an internet connection is needed once. After that it runs offline.

## How to run the application

```
streamlit run app.py
```

To print the three demonstration queries in the terminal instead of the browser:

```
python comparison.py
```

## Three demonstration queries

| # | Name | Query | Concept the meaning search should pick up |
| --- | --- | --- | --- |
| 1 | Running Comfort | I need shoes for running long distances without hurting my feet. | Cushioning, comfort, long-distance running, impact absorption |
| 2 | Outdoor Grip | I need footwear that gives me better grip on slippery outdoor surfaces. | Traction, outsole grip, trail running, outdoor stability |
| 3 | Summer Exercise Clothing | Clothes that keep me cool while exercising in summer. | Breathability, moisture-wicking fabric, sweat management, Dri-FIT |

### Keyword search (TF-IDF) top 5, actual output

These lists come from running `keyword_search.py` on the dataset. Scores are cosine similarity values, not relevance percentages.

**Query 1: Running Comfort**

| Rank | Product | Category | Score |
| --- | --- | --- | --- |
| 1 | Nike Free Run 5.0 | Running Shoes | 0.256 |
| 2 | Nike Dri-FIT UV Run Division Top | T-Shirts | 0.181 |
| 3 | Nike Streakfly 2 | Running Shoes | 0.152 |
| 4 | Nike Everyday Plus Cushioned Crew Socks | Accessories | 0.142 |
| 5 | Nike Zoom Fly 6 | Running Shoes | 0.116 |

Why: the top result's description says it is *not* meant for "long distances", but it contains the query words "running", "feet", "long" and "distances", so TF-IDF rewards it. The UV top (a shirt) matches only through "long" (from "long-sleeve") and "need", and the socks match through "feet" and "long". TF-IDF cannot tell that these are the wrong meaning. The cushioned marathon shoes (for example Invincible 3 and Vomero 18) describe cushioning and impact absorption without using these words, so they are not in the keyword top 5.

**Query 2: Outdoor Grip**

| Rank | Product | Category | Score |
| --- | --- | --- | --- |
| 1 | Nike Giannis Freak 6 | Basketball Shoes | 0.245 |
| 2 | Nike Dri-FIT UV Run Division Top | T-Shirts | 0.185 |
| 3 | Nike Streakfly 2 | Running Shoes | 0.109 |
| 4 | Nike Vapor Training Gloves | Accessories | 0.096 |
| 5 | Nike Club Coaches Jacket | Jackets | 0.094 |

Why: only a few words carry the matches. "grip" and "outdoor" bring in a basketball shoe, and "grip" alone brings in training gloves. The sun top matches "outdoor" and "need", while the running shoe and the jacket match only filler words ("better" and "gives"). The trail shoes (Pegasus Trail 5, Wildhorse 8) describe lugs and traction rather than the word "grip", so they do not rank in the keyword top 5.

**Query 3: Summer Exercise Clothing**

| Rank | Product | Category | Score |
| --- | --- | --- | --- |
| 1 | Nike Sportswear Premium Essentials Tee | T-Shirts | 0.283 |
| 2 | Nike Tech Fleece Joggers | Sportswear | 0.174 |
| 3 | Nike Swim Volley Shorts | Shorts | 0.155 |
| 4 | Nike Hypercharge Insulated Water Bottle | Accessories | 0.154 |
| 5 | Nike Brasilia 9.5 Training Duffel Bag | Accessories | 0.134 |

Why: the matches come from the words "summer", "cool", "exercising" and "clothes". The top tee says it is made for everyday wear "rather than exercising", and the fleece joggers mention a "cool-down". The Dri-FIT, breathable and moisture-wicking products do not use the query's words, so they do not appear.

### Verification status

| Item | Status |
| --- | --- |
| Dataset has exactly 50 products, no duplicate IDs or descriptions | Tested |
| TF-IDF top 5 for the three queries (tables above) | Tested, real output |
| Stop-word and negation behavior (see the next section) | Tested |
| App logic with the real Streamlit UI | Not tested. The code was run with Streamlit replaced by a stub, so the real interface was never launched |
| Embedding (meaning search) top 5 for the three queries | **Not tested.** The environment had no `sentence-transformers`, no `torch`, no downloaded model and no way to install or download them |
| Products in both lists / only keyword / only semantic | **Not tested** on real results, because no real embedding results exist yet |
| All three queries give meaningfully different results | **Not confirmed** |

No embedding results appear in this README because none were produced. Please complete the verification locally:

```
pip install -r requirements.txt
python comparison.py
streamlit run app.py
```

`python comparison.py` prints the real top 5 for both methods on the three queries, with scores and the in-both / only-keyword / only-semantic counts. In the app, press each demonstration button and read the Difference Analysis section.

For each query, check whether the two top-5 lists differ in at least one product and whether the difference makes sense when you read the descriptions. If a query returns identical lists, make a small, natural edit to a product description in `dataset.py` (never to the ranking code) and run it again.

## Stop words and negation in TF-IDF

`keyword_search.py` creates the vectorizer with `stop_words="english"`, which removes very common words before matching. That list includes negations such as "not", "no", "never" and "without", and also words such as "keep" and "while". Checked with scikit-learn's own analyzer:

- "shoes that are not for long distances" and "shoes for long distances" both become `['shoes', 'long', 'distances']`. Negation disappears.
- Query 1 becomes `['need', 'shoes', 'running', 'long', 'distances', 'hurting', 'feet']`, so "without" is dropped. Query 3 effectively becomes `clothes`, `cool`, `exercising`, `summer`, so "keep" and "while" are dropped.

This is visible in the results. The Nike Free Run 5.0 description says it "is not meant for long distances", yet it ranks first for Query 1, because "not" is removed and the words "long" and "distances" still match. Stop-word removal reduces noise from filler words, but it means TF-IDF cannot tell "for long distances" from "not for long distances". How well the embedding model handles this was not tested here.

## Screenshots

Add screenshots to `assets/screenshots/` and link them here.

| View | Screenshot |
| --- | --- |
| Header and dataset overview | `assets/screenshots/overview.png` (placeholder) |
| Query 1 side-by-side results | `assets/screenshots/query1.png` (placeholder) |
| Query 2 side-by-side results | `assets/screenshots/query2.png` (placeholder) |
| Query 3 side-by-side results | `assets/screenshots/query3.png` (placeholder) |
| Difference analysis | `assets/screenshots/analysis.png` (placeholder) |

## Key learnings

- TF-IDF rewards shared words, including words used in the opposite sense ("not meant for long distances").
- TF-IDF has no idea that "traction" and "grip", or "breathable" and "keep me cool", are related.
- Embeddings compare overall meaning, so they can surface products that share no words with the query.
- Neither approach is always better. Keyword search is predictable and good for exact names and terms. Meaning search handles natural phrasing but can return loosely related items.
- Similarity scores are only a ranking signal. They are not accuracy or relevance percentages, and TF-IDF and embedding scores are on different scales.
