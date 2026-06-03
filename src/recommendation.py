import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("dataset/mobile_reviews_clustered.csv")

features = [
    "price_usd",
    "rating",
    "battery_life_rating",
    "camera_rating",
    "performance_rating",
    "design_rating",
    "display_rating"
]

product_df = (
    df.groupby(["brand", "model"])[features]
    .mean()
    .reset_index()
)

scaler = StandardScaler()
scaled_features = scaler.fit_transform(product_df[features])

similarity_matrix = cosine_similarity(scaled_features)

def get_recommendations(product_name, top_n=5):

    idx = product_df[
        product_df["model"] == product_name
    ].index

    if len(idx) == 0:
        return None

    idx = idx[0]

    scores = list(enumerate(similarity_matrix[idx]))

    scores = sorted(
        scores,
        key=lambda x: x[1],
        reverse=True
    )

    scores = scores[1:top_n+1]

    recommendations = []

    for i, score in scores:
        recommendations.append({
            "Brand": product_df.iloc[i]["brand"],
            "Model": product_df.iloc[i]["model"]
        })

    return pd.DataFrame(recommendations)