import streamlit as st
import pandas as pd
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Fashion Finder",
    page_icon="👗",
    layout="wide"
)


# ============================================================
# CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>

    .main {
        padding-top: 1rem;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .stButton > button {
        width: 100%;
        border-radius: 12px;
        height: 3rem;
        font-size: 18px;
        font-weight: bold;
    }

    [data-testid="stSidebar"] {
        padding-top: 1rem;
    }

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
    <h1 style="text-align:center;">
        👗 Fashion Finder
    </h1>
    """,
    unsafe_allow_html=True
)


st.markdown(
    """
    <p style="text-align:center; font-size:18px;">
        AI-powered fashion recommendations tailored to your style ✨
    </p>
    """,
    unsafe_allow_html=True
)


st.write("")


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("🎀 Filters")

    st.write(
        "Personalize your recommendations."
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
        "🏷️ Brand",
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
        "🎨 Colour",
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
        "💰 Price Range",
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
        "⭐ Minimum Rating",
        min_value=0.0,
        max_value=5.0,
        value=0.0,
        step=0.5
    )


    # --------------------------------------------------------
    # NUMBER OF RESULTS
    # --------------------------------------------------------

    top_k = st.slider(
        "🔢 Number of recommendations",
        min_value=3,
        max_value=10,
        value=5
    )


# ============================================================
# SEARCH
# ============================================================

query = st.text_input(
    "🔍 Describe your style",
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
    "✨ FIND MY STYLE",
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
            "Finding your perfect matches... ✨"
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

            st.success(
                f"Found {len(results)} recommendations ✨"
            )


            st.subheader(
                "💖 Recommended For You"
            )


            st.caption(
                f"Recommendations based on semantic similarity "
                f"to “{query}” and your selected preferences."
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

                                st.write(
                                    "🖼️ Image unavailable"
                                )


                        # ------------------------------------
                        # PRODUCT NAME
                        # ------------------------------------

                        st.markdown(
                            f"### {product['name']}"
                        )


                        # ------------------------------------
                        # BRAND
                        # ------------------------------------

                        st.write(
                            f"**Brand:** {product['brand']}"
                        )


                        # ------------------------------------
                        # COLOUR
                        # ------------------------------------

                        st.write(
                            f"**Colour:** {product['colour']}"
                        )


                        # ------------------------------------
                        # PRICE
                        # ------------------------------------

                        st.write(
                            f"**Price:** "
                            f"₹{product['price']:,.0f}"
                        )


                        # ------------------------------------
                        # RATING
                        # ------------------------------------

                        if pd.notna(
                            product["avg_rating"]
                        ):

                            st.write(
                                f"⭐ "
                                f"{product['avg_rating']:.1f}/5"
                            )

                        else:

                            st.write(
                                "⭐ No rating available"
                            )


                        # ------------------------------------
                        # MATCH SCORE
                        # ------------------------------------

                        st.write(
                            f"🎯 Match: "
                            f"{product['Match Score']:.2f}%"
                        )


                        st.divider()

# ============================================================
# ABOUT THE MODEL
# ============================================================

st.markdown("---")

with st.expander("🧠 How does Fashion Finder work?"):

    st.markdown(
        """
        ### Recommendation Pipeline

        **1. Product Data**
        
        Fashion products are cleaned and prepared from the
        fashion dataset.

        **2. Semantic Understanding**
        
        Product descriptions and attributes are converted
        into vector embeddings using SentenceTransformer.

        **3. Similarity Search**
        
        FAISS performs efficient similarity search between
        the user's query and product embeddings.

        **4. Product-Type Filtering**
        
        Explicit product types such as dresses, jeans,
        shirts and sneakers are identified to improve
        recommendation relevance.

        **5. User Preferences**
        
        Recommendations can be refined using:
        
        - Brand
        - Colour
        - Price range
        - Minimum rating

        **6. Top-K Recommendations**
        
        The system returns the most relevant products
        according to semantic similarity.

        ### Model Evaluation

        The semantic recommendation model achieved the
        best NDCG@5 among the tested approaches.

        **Semantic NDCG@5: 0.762**

        This was higher than the tested hybrid configurations,
        so the semantic model was selected as the primary
        ranking approach.
        """
    )


st.markdown("---")

st.markdown(
    """
    <div style="text-align:center;">

    👗 **Fashion Finder**  
    AI-powered fashion recommendation system

    Built using **Python • SentenceTransformers • FAISS • Streamlit**

    </div>
    """,
    unsafe_allow_html=True
)