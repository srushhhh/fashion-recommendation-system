import streamlit as st
import pandas as pd
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="StylIQ",
    page_icon="◆",
    layout="wide"
)


# ============================================================
# DESIGN TOKENS
# ============================================================
# Ink-black canvas, warm ivory text, single antique-gold accent.
# Display serif for names/headlines, Inter for UI copy,
# IBM Plex Mono for data — tags, prices, the match-score readout.
# The signature element is the match score rendered as a thin
# horizontal "spec sheet" bar rather than a plain percentage.

BG = "#0E0E10"
SURFACE = "#151517"
TEXT = "#EDEBE6"
TEXT_MUTED = "#8C887E"
ACCENT = "#C9A227"
BORDER = "#2A2A2C"


# ============================================================
# CUSTOM STYLING
# ============================================================

st.markdown(
    f"""
    <style>

    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,500;0,600;1,500&family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', sans-serif;
    }}

    .stApp {{
        background-color: {BG};
        color: {TEXT};
    }}

    .main {{
        padding-top: 1rem;
    }}

    .block-container {{
        padding-top: 2.5rem;
        padding-bottom: 4rem;
        max-width: 1180px;
    }}

    /* ---------- Headline / wordmark ---------- */

    .sq-wordmark {{
        text-align: center;
        font-family: 'Playfair Display', serif;
        font-weight: 600;
        font-size: 2.6rem;
        letter-spacing: 0.14em;
        color: {TEXT};
        margin-bottom: 0.35rem;
    }}

    .sq-rule {{
        width: 64px;
        height: 1px;
        background: {ACCENT};
        margin: 0 auto 1.1rem auto;
    }}

    .sq-tagline {{
        text-align: center;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        letter-spacing: 0.18em;
        text-transform: uppercase;
        color: {TEXT_MUTED};
        margin-bottom: 2.2rem;
    }}

    /* ---------- Sidebar ---------- */

    [data-testid="stSidebar"] {{
        background-color: {SURFACE};
        border-right: 1px solid {BORDER};
        padding-top: 1.5rem;
    }}

    [data-testid="stSidebar"] h2 {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.78rem;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        color: {TEXT};
        border-bottom: 1px solid {BORDER};
        padding-bottom: 0.6rem;
        margin-bottom: 0.4rem;
    }}

    [data-testid="stSidebar"] p {{
        font-size: 0.82rem;
        color: {TEXT_MUTED};
    }}

    [data-testid="stSidebar"] label {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: {TEXT_MUTED} !important;
    }}

    /* Inputs, selects, sliders */

    .stSelectbox div[data-baseweb="select"] > div {{
        background-color: {BG};
        border: 1px solid {BORDER};
        border-radius: 2px;
        color: {TEXT};
    }}

    .stTextInput input {{
        background-color: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 2px;
        color: {TEXT};
        font-family: 'Inter', sans-serif;
    }}

    .stTextInput input::placeholder {{
        color: {TEXT_MUTED};
        opacity: 0.7;
    }}

    .stSlider [data-baseweb="slider"] > div > div {{
        background: {ACCENT} !important;
    }}

    /* ---------- Buttons ---------- */

    .stButton > button {{
        width: 100%;
        border-radius: 2px;
        height: 3rem;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.82rem;
        font-weight: 500;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        background-color: transparent;
        color: {ACCENT};
        border: 1px solid {ACCENT};
        transition: all 0.15s ease;
    }}

    .stButton > button:hover {{
        background-color: {ACCENT};
        color: {BG};
        border: 1px solid {ACCENT};
    }}

    /* ---------- Alerts ---------- */

    div[data-testid="stNotificationContentSuccess"],
    div[data-testid="stNotificationContentError"],
    div[data-testid="stNotificationContentWarning"] {{
        font-family: 'Inter', sans-serif;
    }}

    /* ---------- Product cards ---------- */

    .sq-card {{
        border-top: 1px solid {BORDER};
        padding-top: 0.9rem;
        margin-top: 0.6rem;
    }}

    .sq-tags {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.68rem;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: {TEXT_MUTED};
        margin-top: 0.7rem;
    }}

    .sq-name {{
        font-family: 'Playfair Display', serif;
        font-weight: 500;
        font-size: 1.15rem;
        color: {TEXT};
        margin: 0.25rem 0 0.5rem 0;
        line-height: 1.3;
    }}

    .sq-row {{
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.82rem;
        color: {TEXT};
        margin-bottom: 0.5rem;
    }}

    .sq-price {{
        font-weight: 500;
        color: {TEXT};
    }}

    .sq-rating {{
        color: {TEXT_MUTED};
    }}

    .sq-score-label {{
        display: flex;
        justify-content: space-between;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.66rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: {TEXT_MUTED};
        margin-bottom: 0.3rem;
    }}

    .sq-score-track {{
        width: 100%;
        height: 3px;
        background: {BORDER};
        margin-bottom: 0.2rem;
    }}

    .sq-score-fill {{
        height: 3px;
        background: {ACCENT};
    }}

    /* ---------- Expander / footer ---------- */

    [data-testid="stExpander"] {{
        border: 1px solid {BORDER};
        border-radius: 2px;
        background-color: {SURFACE};
    }}

    hr {{
        border-color: {BORDER} !important;
    }}

    .sq-footer {{
        text-align: center;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        letter-spacing: 0.06em;
        color: {TEXT_MUTED};
        line-height: 1.8;
    }}

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    return SentenceTransformer(
        "fashion_model/sentence_transformer"
    )


# ============================================================
# LOAD FAISS INDEX
# ============================================================

@st.cache_resource
def load_faiss_index():

    return faiss.read_index(
        "fashion_model/fashion.index"
    )


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_data():

    return pd.read_pickle(
        "fashion_model/fashion_df.pkl"
    )


# ============================================================
# LOAD EMBEDDINGS
# ============================================================

@st.cache_data
def load_embeddings():

    return np.load(
        "fashion_model/embeddings.npy"
    )


# Load everything

model = load_model()

index = load_faiss_index()

fashion_df = load_data()

embeddings = load_embeddings()


# ============================================================
# FILTER PRODUCTS
# ============================================================

def filter_products(
    colour=None,
    brand=None,
    min_price=None,
    max_price=None,
    min_rating=None
):

    filtered_df = fashion_df.copy()


    # --------------------------------------------------------
    # COLOUR
    # --------------------------------------------------------

    if colour and colour != "All":

        filtered_df = filtered_df[
            filtered_df["colour"].astype(str).str.contains(
                colour,
                case=False,
                na=False
            )
        ]


    # --------------------------------------------------------
    # BRAND
    # --------------------------------------------------------

    if brand and brand != "All":

        filtered_df = filtered_df[
            filtered_df["brand"].astype(str).str.contains(
                brand,
                case=False,
                na=False
            )
        ]


    # --------------------------------------------------------
    # MINIMUM PRICE
    # --------------------------------------------------------

    if min_price is not None:

        filtered_df = filtered_df[
            filtered_df["price"] >= min_price
        ]


    # --------------------------------------------------------
    # MAXIMUM PRICE
    # --------------------------------------------------------

    if max_price is not None:

        filtered_df = filtered_df[
            filtered_df["price"] <= max_price
        ]


    # --------------------------------------------------------
    # MINIMUM RATING
    # --------------------------------------------------------

    if min_rating is not None:

        filtered_df = filtered_df[
            filtered_df["avg_rating"] >= min_rating
        ]


    return filtered_df


# ============================================================
# DETECT PRODUCT TYPE
# ============================================================

def detect_product_type(query):

    query = str(query).lower()


    product_types = {

        "dress": [
            "dress",
            "dresses"
        ],

        "jeans": [
            "jean",
            "jeans"
        ],

        "sneakers": [
            "sneaker",
            "sneakers"
        ],

        "shoes": [
            "shoe",
            "shoes"
        ],

        "shirt": [
            "shirt",
            "shirts"
        ],

        "top": [
            "top",
            "tops"
        ],

        "skirt": [
            "skirt",
            "skirts"
        ],

        "trousers": [
            "trouser",
            "trousers",
            "pants"
        ],

        "jacket": [
            "jacket",
            "jackets"
        ],

        "kurta": [
            "kurta",
            "kurtas"
        ],

        "saree": [
            "saree",
            "sarees"
        ]
    }


    for product_type, keywords in product_types.items():

        for keyword in keywords:

            if keyword in query:

                return product_type


    return None


# ============================================================
# RECOMMENDATION FUNCTION
# ============================================================

def recommend_products(
    query,
    top_k=5,
    colour=None,
    brand=None,
    min_price=None,
    max_price=None,
    min_rating=None
):

    # --------------------------------------------------------
    # STEP 1 — Apply normal filters
    # --------------------------------------------------------

    filtered_df = filter_products(
        colour=colour,
        brand=brand,
        min_price=min_price,
        max_price=max_price,
        min_rating=min_rating
    )


    # --------------------------------------------------------
    # STEP 2 — Detect product type
    # --------------------------------------------------------

    product_type = detect_product_type(
        query
    )


    # --------------------------------------------------------
    # STEP 3 — Apply product type filter
    # --------------------------------------------------------

    if product_type:

        filtered_df = filtered_df[
            filtered_df["name"].astype(str).str.contains(
                product_type,
                case=False,
                na=False
            )
        ]


    # --------------------------------------------------------
    # STEP 4 — Check whether products exist
    # --------------------------------------------------------

    if filtered_df.empty:

        return pd.DataFrame()


    # --------------------------------------------------------
    # STEP 5 — Get original indices
    # --------------------------------------------------------

    filtered_indices = filtered_df.index.tolist()


    # --------------------------------------------------------
    # STEP 6 — Get embeddings
    # --------------------------------------------------------

    filtered_embeddings = embeddings[
        filtered_indices
    ].astype("float32")


    # --------------------------------------------------------
    # STEP 7 — Temporary FAISS index
    # --------------------------------------------------------

    temp_index = faiss.IndexFlatL2(
        filtered_embeddings.shape[1]
    )

    temp_index.add(
        filtered_embeddings
    )


    # --------------------------------------------------------
    # STEP 8 — Encode user query
    # --------------------------------------------------------

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    ).astype("float32")


    # --------------------------------------------------------
    # STEP 9 — Search
    # --------------------------------------------------------

    search_k = min(
        top_k,
        len(filtered_indices)
    )


    distances, indices = temp_index.search(
        query_embedding,
        search_k
    )


    # --------------------------------------------------------
    # STEP 10 — Convert FAISS indices
    # --------------------------------------------------------

    original_indices = [

        filtered_indices[i]

        for i in indices[0]

    ]


    # --------------------------------------------------------
    # STEP 11 — Get recommendations
    # --------------------------------------------------------

    recommendations = fashion_df.loc[
        original_indices
    ].copy()


    # --------------------------------------------------------
    # STEP 12 — Match Score
    # --------------------------------------------------------

    recommendations["Match Score"] = (

        (1 / (1 + distances[0])) * 100

    ).round(2)


    # --------------------------------------------------------
    # STEP 13 — Return
    # --------------------------------------------------------

    return recommendations.reset_index(
        drop=True
    )


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="sq-wordmark">STYLIQ</div>
    <div class="sq-rule"></div>
    <div class="sq-tagline">Semantic fashion search &mdash; describe it, we'll find it</div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("Filters")

    st.write(
        "Narrow the search before you look."
    )


    # --------------------------------------------------------
    # BRAND
    # --------------------------------------------------------

    brands = sorted(
        fashion_df["brand"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )


    selected_brand = st.selectbox(
        "Brand",
        ["All"] + brands
    )


    # --------------------------------------------------------
    # COLOUR
    # --------------------------------------------------------

    colours = sorted(
        fashion_df["colour"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )


    selected_colour = st.selectbox(
        "Colour",
        ["All"] + colours
    )


    # --------------------------------------------------------
    # PRICE
    # --------------------------------------------------------

    min_dataset_price = int(
        fashion_df["price"].min()
    )


    max_dataset_price = int(
        fashion_df["price"].max()
    )


    price_range = st.slider(
        "Price range (₹)",
        min_value=min_dataset_price,
        max_value=max_dataset_price,
        value=(
            min_dataset_price,
            max_dataset_price
        )
    )


    # --------------------------------------------------------
    # RATING
    # --------------------------------------------------------

    selected_rating = st.slider(
        "Minimum rating",
        min_value=0.0,
        max_value=5.0,
        value=0.0,
        step=0.5
    )


    # --------------------------------------------------------
    # NUMBER OF RESULTS
    # --------------------------------------------------------

    top_k = st.slider(
        "Number of recommendations",
        min_value=3,
        max_value=10,
        value=5
    )


# ============================================================
# SEARCH
# ============================================================

query = st.text_input(
    "Describe your style",
    placeholder=(
        "e.g. black party dress, "
        "blue denim jeans, white sneakers"
    )
)


st.write("")


# ============================================================
# SEARCH BUTTON
# ============================================================

search_button = st.button(
    "Find my style",
    use_container_width=True
)


# ============================================================
# RECOMMENDATIONS
# ============================================================

if search_button:


    # --------------------------------------------------------
    # CHECK QUERY
    # --------------------------------------------------------

    if not query.strip():

        st.warning(
            "Please enter what you're looking for first."
        )


    else:


        # ----------------------------------------------------
        # RUN RECOMMENDER
        # ----------------------------------------------------

        with st.spinner(
            "Finding your matches..."
        ):

            results = recommend_products(

                query=query,

                top_k=top_k,

                colour=(
                    None
                    if selected_colour == "All"
                    else selected_colour
                ),

                brand=(
                    None
                    if selected_brand == "All"
                    else selected_brand
                ),

                min_price=price_range[0],

                max_price=price_range[1],

                min_rating=(
                    None
                    if selected_rating == 0
                    else selected_rating
                )
            )


        # ----------------------------------------------------
        # NO RESULTS
        # ----------------------------------------------------

        if results.empty:

            st.error(
                "No products matched your search. "
                "Try changing your filters."
            )


        # ----------------------------------------------------
        # RESULTS
        # ----------------------------------------------------

        else:

            st.markdown(
                f"""
                <div class="sq-tags" style="margin-top:1.2rem;">
                    {len(results)} results &middot; ranked by semantic match
                </div>
                <div class="sq-name" style="font-size:1.4rem;">
                    Recommended for you
                </div>
                <div style="color:{TEXT_MUTED}; font-size:0.85rem; margin-bottom:0.5rem;">
                    Matched to &ldquo;{query}&rdquo; and your selected filters.
                </div>
                """,
                unsafe_allow_html=True
            )


            # ------------------------------------------------
            # PRODUCT CARDS
            # ------------------------------------------------

            for start in range(
                0,
                len(results),
                3
            ):

                cols = st.columns(3)


                row = results.iloc[
                    start:start + 3
                ]


                for col, (_, product) in zip(
                    cols,
                    row.iterrows()
                ):


                    with col:


                        # ------------------------------------
                        # IMAGE
                        # ------------------------------------

                        if (
                            "img" in product.index
                            and pd.notna(product["img"])
                        ):

                            try:

                                st.image(
                                    product["img"],
                                    use_container_width=True
                                )

                            except Exception:

                                st.markdown(
                                    f'<div style="color:{TEXT_MUTED}; '
                                    f'font-family:\'IBM Plex Mono\', monospace; '
                                    f'font-size:0.75rem;">Image unavailable</div>',
                                    unsafe_allow_html=True
                                )


                        # ------------------------------------
                        # RATING (formatted for the card)
                        # ------------------------------------

                        if pd.notna(product["avg_rating"]):

                            rating_text = f"{product['avg_rating']:.1f} / 5"

                        else:

                            rating_text = "Unrated"


                        # ------------------------------------
                        # MATCH SCORE BAR WIDTH
                        # ------------------------------------

                        score = float(product["Match Score"])

                        score_width = max(0, min(100, score))


                        # ------------------------------------
                        # CARD BODY
                        # ------------------------------------

                        st.markdown(
                            f"""
                            <div class="sq-card">
                                <div class="sq-tags">{product['brand']} &middot; {product['colour']}</div>
                                <div class="sq-name">{product['name']}</div>
                                <div class="sq-row">
                                    <span class="sq-price">₹{product['price']:,.0f}</span>
                                    <span class="sq-rating">{rating_text}</span>
                                </div>
                                <div class="sq-score-label">
                                    <span>Match</span>
                                    <span>{score:.1f}%</span>
                                </div>
                                <div class="sq-score-track">
                                    <div class="sq-score-fill" style="width:{score_width}%;"></div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

# ============================================================
# ABOUT THE MODEL
# ============================================================

st.markdown("---")

with st.expander("How does StylIQ work?"):

    st.markdown(
        """
        **1. Product data**
        Fashion products are cleaned and prepared from the
        fashion dataset.

        **2. Semantic understanding**
        Product descriptions and attributes are converted
        into vector embeddings using SentenceTransformer.

        **3. Similarity search**
        FAISS performs efficient similarity search between
        the user's query and product embeddings.

        **4. Product-type filtering**
        Explicit product types such as dresses, jeans,
        shirts and sneakers are identified to improve
        recommendation relevance.

        **5. User preferences**
        Recommendations can be refined using brand, colour,
        price range and minimum rating.

        **6. Top-K recommendations**
        The system returns the most relevant products
        according to semantic similarity.

        ---

        **Model evaluation**

        The semantic recommendation model achieved the
        best NDCG@5 among the tested approaches.

        Semantic NDCG@5: **0.762**

        This was higher than the tested hybrid configurations,
        so the semantic model was selected as the primary
        ranking approach.
        """
    )


st.markdown("---")

st.markdown(
    f"""
    <div class="sq-footer">
        STYLIQ &mdash; AI-powered fashion recommendation system<br>
        Built with Python &middot; SentenceTransformers &middot; FAISS &middot; Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
