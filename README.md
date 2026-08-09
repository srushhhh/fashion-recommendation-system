# StylIQ

**Semantic fashion search, powered by embeddings.** Describe what you're looking for in plain language — StylIQ finds the closest matches using sentence embeddings and FAISS similarity search, then lets you refine by brand, colour, price, and rating.

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![Streamlit](https://img.shields.io/badge/streamlit-app-FF4B4B)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

---

## Features

- 🔎 **Natural-language search** — "black party dress" or "white sneakers" instead of dropdown menus
- 🧠 **Semantic ranking** — SentenceTransformer embeddings + FAISS similarity search, not keyword matching
- 🏷️ **Product-type detection** — automatically narrows results to the right category (dresses, jeans, kurtas, sarees, etc.)
- 🎛️ **Filters** — brand, colour, price range, minimum rating
- 📊 **Match score** — every result shows how closely it matches your query

## Demo

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## Project structure

```
.
├── app.py
├── fashion_model/
│   ├── sentence_transformer/     # SentenceTransformer model folder
│   ├── fashion.index             # prebuilt FAISS index
│   ├── fashion_df.pkl            # product dataframe
│   └── embeddings.npy            # precomputed embeddings, aligned to fashion_df row order
├── requirements.txt
└── README.md
```

`fashion_df.pkl` must contain the columns: `name`, `brand`, `colour`, `price`, `avg_rating`, and optionally `img` (used for product images).

> **Note:** `recommend_products` currently rebuilds a temporary FAISS index from the filtered embeddings on every search rather than querying `fashion.index` directly. Keep `fashion.index` in place unless you refactor that function.

## Installation

```bash
git clone https://github.com/<your-username>/styliq.git
cd styliq
pip install -r requirements.txt
```

`requirements.txt`:

```
streamlit
pandas
numpy
faiss-cpu
sentence-transformers
```

Add your trained model, FAISS index, dataframe, and embeddings under `fashion_model/` as shown above.

## Usage

1. Type a query into **Describe your style**.
2. Optionally set brand, colour, price range, and minimum rating in the sidebar.
3. Choose how many results to return.
4. Click **Find my style**.

Each result shows the product image, brand/colour, name, price, rating, and a match-score bar.

## How it works

| Step | Description |
|------|-------------|
| 1. Product data | Fashion products are cleaned and loaded from a prepared dataset |
| 2. Semantic embeddings | Product text is encoded into vectors with a SentenceTransformer model |
| 3. Similarity search | FAISS finds products whose embeddings are closest to the query |
| 4. Product-type detection | Keyword matching narrows results to the right category before ranking |
| 5. User filters | Brand, colour, price range, and rating are applied on top |
| 6. Top-K results | Highest-scoring matches are returned with a match score |

### Model evaluation

The semantic model was benchmarked against hybrid ranking configurations and selected as the primary approach:

**Semantic NDCG@5: 0.762**

## Design

Dark, editorial UI: ink-black background, warm ivory text, a single antique-gold accent, Playfair Display for product names, IBM Plex Mono for data (tags, price, match score). All colors are defined as constants (`BG`, `SURFACE`, `TEXT`, `TEXT_MUTED`, `ACCENT`, `BORDER`) at the top of `app.py` for easy re-theming.

## Roadmap

- [ ] Query `fashion.index` directly instead of rebuilding a temp index per search
- [ ] Add wishlist / save-for-later
- [ ] Support multi-image product cards
- [ ] Deploy to Streamlit Community Cloud

## Contributing

Issues and PRs are welcome. Please open an issue first for larger changes so we can discuss the approach.

## License

MIT — see [LICENSE](LICENSE) for details.

## Tech stack

Python · Streamlit · SentenceTransformers · FAISS · pandas · NumPy
