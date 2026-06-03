import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("dataset/mobile_reviews_cleaned.csv")

# Style
sns.set_style("whitegrid")

# --------------------------
# 1. Top 10 Brands
# --------------------------

plt.figure(figsize=(10,5))
df["brand"].value_counts().head(10).plot(kind="bar")
plt.title("Top 10 Mobile Brands")
plt.xlabel("Brand")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("reports/top_brands.png")
plt.show()

# --------------------------
# 2. Rating Distribution
# --------------------------

plt.figure(figsize=(8,5))
sns.histplot(df["rating"], bins=20)
plt.title("Rating Distribution")
plt.tight_layout()
plt.savefig("reports/rating_distribution.png")
plt.show()

# --------------------------
# 3. Sentiment Distribution
# --------------------------

plt.figure(figsize=(8,5))
sns.countplot(x=df["sentiment"])
plt.title("Sentiment Distribution")
plt.tight_layout()
plt.savefig("reports/sentiment_distribution.png")
plt.show()

print("EDA charts saved in reports folder.")