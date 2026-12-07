# embeddings, explained simply

## project overview

a small educational app that explains text embeddings to a non-technical audience.
it has a one-page visual explainer and an interactive demo where you can see
sentences with similar meanings sit close together on a map.

## key features

- plain-language explainer: what an embedding is, and how text becomes a vector
- a real embedding shown on screen (first 8 of 384 numbers)
- live cosine similarity examples (similar pair vs unrelated pair)
- interactive plotly map of 12 sample product descriptions (headphones, smartphones, water bottles)
- hover over any dot to read the full sentence
- add your own sentences (up to 10) and see them on the map, plus the closest sample for each
- compare any two sentences (pick samples or write your own) and see their similarity score
- basic error handling for empty input and for a model that fails to load

## technologies used

- python
- streamlit (user interface)
- sentence-transformers with the `all-MiniLM-L6-v2` model (real text embeddings)
- scikit-learn (pca)
- plotly (interactive scatter plot)
- pandas and numpy (tables and maths)

## folder structure

```
task-2-embeddings/
├── app.py              # streamlit interface (sections, plot, compare tool)
├── embeddings.py       # model loading, embeddings, cosine similarity, pca
├── requirements.txt    # python dependencies
├── README.md           # this file
├── assets/
│   └── style.css       # small style tweaks (cards, score box)
├── screenshots/        # put your own screenshots of the running app here
└── .streamlit/
    └── config.toml     # colour theme (one consistent palette)
```

## installation instructions

you need python 3.9 or newer and an internet connection.
the first install downloads pytorch (a large package), so it can take a few minutes.

windows (powershell):

```
cd task-2-embeddings
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macos / linux:

```
cd task-2-embeddings
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

if powershell blocks the activate script, run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.

## how to run the application

```
streamlit run app.py
```

then open the address shown in the terminal (usually http://localhost:8501).
the first run downloads the embedding model (about 90 mb) and caches it, so later runs start faster.

## how the embedding demonstration works

1. **embed.** `embeddings.py` gives each sentence to the `all-MiniLM-L6-v2` model, which returns
   a vector of 384 numbers. these are real model outputs, not hand-made values.
2. **compare.** cosine similarity compares the direction of two vectors:
   `dot(a, b) / (length(a) * length(b))`. a higher score means the meanings are closer.
   it is not a percentage or a probability, and it does not tell you whether two sentences are identical.
3. **reduce.** a vector with 384 numbers cannot be drawn, so pca projects all the sample vectors down
   to 2 numbers (x and y) for the plot. pca is fitted on the sample sentences only. sentences you type
   are embedded with the model and projected with that same pca, so the map stays stable as you add sentences.
4. **plot.** plotly draws one dot per sentence at its pca coordinates. similar sentences usually land
   near each other, but squashing 384 dimensions into 2 loses information, so a similar pair is not
   guaranteed to sit side by side.
