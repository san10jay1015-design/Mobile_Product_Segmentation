import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

import joblib
import os

# Load cleaned dataset
df = pd.read_csv("dataset/mobile_reviews_cleaned.csv")

features = [
    "price_usd",
    "rating",
    "battery_life_rating",
    "camera_rating",
    "performance_rating",
    "design_rating",
    "display_rating",
    "helpful_votes"
]

X = df[features]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# KMeans
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

df["cluster"] = kmeans.fit_predict(X_scaled)

# Create models folder if it doesn't exist
os.makedirs("models", exist_ok=True)

# Save trained model
joblib.dump(kmeans, "models/kmeans_model.pkl")

# Save scaler
joblib.dump(scaler, "models/scaler.pkl")

print("Models saved successfully!")

# Save clustered dataset
df.to_csv(
    "dataset/mobile_reviews_clustered.csv",
    index=False
)

print("\nCluster Counts:\n")
print(df["cluster"].value_counts())

print("\nClustered dataset saved successfully!")