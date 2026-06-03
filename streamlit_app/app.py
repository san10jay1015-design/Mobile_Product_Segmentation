import streamlit as st
import pandas as pd
import sys
import os

sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "src"
        )
    )
)

from recommendation import get_recommendations

# ==========================
# PAGE CONFIG
# ==========================

st.set_page_config(
    page_title="Mobile Product Segmentation",
    page_icon="📱",
    layout="wide"
)

# ==========================
# CUSTOM CSS
# ==========================

st.markdown("""
<style>

/* Main Background */
.stApp{
    background-color:#0E1117;
    color:white;
}

/* Title */
.main-title{
    font-size:55px;
    font-weight:800;
    text-align:center;
    background: linear-gradient(to right,#00E5FF,#8A2BE2);
    -webkit-background-clip:text;
    -webkit-text-fill-color:transparent;
    margin-bottom:10px;
}

/* Subtitle */
.subtitle{
    text-align:center;
    color:#B0B0B0;
    font-size:18px;
    margin-bottom:30px;
}

/* Cards */
.metric-card{
    background:#161B22;
    padding:20px;
    border-radius:15px;
    border:1px solid #30363D;
    text-align:center;
}

/* Section */
.section{
    background:#161B22;
    padding:25px;
    border-radius:20px;
    margin-top:20px;
    border:1px solid #30363D;
}

</style>
""", unsafe_allow_html=True)

# ==========================
# LOAD DATA
# ==========================

df = pd.read_csv("dataset/mobile_reviews_clustered.csv")

# ==========================
# HEADER
# ==========================

st.markdown(
    '<div class="main-title">📱 Mobile Product Segmentation</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI Powered Customer Segmentation & Product Recommendation Dashboard</div>',
    unsafe_allow_html=True
)

# ==========================
# KPI CARDS
# ==========================

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Reviews", f"{len(df):,}")

with col2:
    st.metric("Brands", df["brand"].nunique())

with col3:
    st.metric("Countries", df["country"].nunique())

with col4:
    st.metric("Clusters", df["cluster"].nunique())

# ==========================
# DATASET OVERVIEW
# ==========================

st.markdown("---")

st.subheader("📊 Dataset Overview")

col1, col2 = st.columns([1,2])

with col1:
    st.info(f"Rows: {df.shape[0]}")
    st.info(f"Columns: {df.shape[1]}")

with col2:
    st.dataframe(df.head())

# ==========================
# EDA SECTION
# ==========================

st.markdown("---")

st.subheader("📈 Exploratory Data Analysis")

col1, col2, col3 = st.columns(3)

with col1:
    st.image(
        "reports/top_brands.png",
        caption="Top Brands"
    )

with col2:
    st.image(
        "reports/rating_distribution.png",
        caption="Rating Distribution"
    )

with col3:
    st.image(
        "reports/sentiment_distribution.png",
        caption="Sentiment Distribution"
    )

# ==========================
# CLUSTER DISTRIBUTION
# ==========================

st.markdown("---")

st.subheader("🎯 Customer Segment Distribution")

cluster_counts = df["cluster"].value_counts().sort_index()

st.bar_chart(cluster_counts)

# ==========================
# PRODUCT SEARCH
# ==========================

st.markdown("---")

st.subheader("🔍 Product Explorer")

models = sorted(df["model"].unique())

selected_model = st.selectbox(
    "Choose a Mobile Model",
    models
)

if st.button("View Product Details"):

    result = df[df["model"] == selected_model]

    st.success(f"Showing details for {selected_model}")

    st.dataframe(
        result[
            [
                "brand",
                "model",
                "price_usd",
                "rating",
                "sentiment",
                "cluster"
            ]
        ].head(10)
    )

    st.subheader("🎯 Recommended Products")

    recommendations = get_recommendations(selected_model)

    if recommendations is not None:
        st.dataframe(recommendations)

# ==========================
# CLUSTER INSIGHTS
# ==========================

st.markdown("---")

st.subheader("💡 Business Insights")

c1, c2 = st.columns(2)

with c1:

    st.info("""
### Cluster 0
Budget Segment

• Affordable devices

• Average ratings

• Cost-conscious customers
""")

    st.success("""
### Cluster 1
High Satisfaction Segment

• Highest ratings

• Strong engagement

• Best overall experience
""")

with c2:

    st.warning("""
### Cluster 2
Low Satisfaction Segment

• Lowest ratings

• Improvement needed

• Weak customer perception
""")

    st.error("""
### Cluster 3
Premium Segment

• Highest pricing

• Premium customers

• Feature-rich devices
""")

# ==========================
# FOOTER
# ==========================

st.markdown("---")

st.markdown(
"""
<center>

### 🚀 Mobile Product Segmentation & Recommendation System

Built using:

Python • Pandas • Scikit-Learn • Streamlit • K-Means Clustering

</center>
""",
unsafe_allow_html=True
)