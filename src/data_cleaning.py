import pandas as pd

# Load dataset
df = pd.read_csv("dataset/Mobile Reviews Sentiment null.csv")

print("Original Shape:", df.shape)

# Fill numeric columns
df["price_usd"] = df["price_usd"].fillna(
    df["price_usd"].median()
)

df["rating"] = df["rating"].fillna(
    df["rating"].median()
)

# Fill categorical columns
df["price_local"] = df["price_local"].fillna(
    df["price_local"].mode()[0]
)

df["sentiment"] = df["sentiment"].fillna(
    df["sentiment"].mode()[0]
)

df["source"] = df["source"].fillna(
    df["source"].mode()[0]
)

# Convert date column
df["review_date"] = pd.to_datetime(
    df["review_date"],
    errors="coerce"
)

# Check remaining missing values
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# Save cleaned dataset
df.to_csv(
    "dataset/mobile_reviews_cleaned.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")