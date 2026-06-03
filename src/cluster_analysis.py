import pandas as pd

# Load clustered dataset
df = pd.read_csv("dataset/mobile_reviews_clustered.csv")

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

# Cluster averages
cluster_summary = df.groupby("cluster")[features].mean()

print("\nCluster Summary:\n")
print(cluster_summary.round(2))