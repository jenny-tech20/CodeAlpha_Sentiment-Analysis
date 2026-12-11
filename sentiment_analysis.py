
import pandas as pd
import matplotlib.pyplot as plt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import os

# Create output folder
os.makedirs("Sentiment_Results", exist_ok=True)

# Load dataset
df = pd.read_csv("dataset.csv", encoding="utf-8-sig")

print("========== DATASET LOADED ==========")
print(df.head())

# Initialize sentiment analyzer
analyzer = SentimentIntensityAnalyzer()

# Calculate sentiment scores
def analyze_sentiment(text):
    if pd.isna(text):
        text = ""

    scores = analyzer.polarity_scores(str(text))
    compound = scores["compound"]

    if compound >= 0.05:
        sentiment = "Positive"
    elif compound <= -0.05:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    return pd.Series([
        scores["pos"],
        scores["neg"],
        scores["neu"],
        compound,
        sentiment
    ])

# Apply sentiment analysis
df[["Positive_Score", "Negative_Score",
    "Neutral_Score", "Compound_Score",
    "Sentiment"]] = df["Quote"].apply(analyze_sentiment)

# Save detailed results
df.to_csv(
    "Sentiment_Results/sentiment_results.csv",
    index=False,
    encoding="utf-8-sig"
)

# Sentiment summary
summary = df["Sentiment"].value_counts().reset_index()
summary.columns = ["Sentiment", "Count"]

summary.to_csv(
    "Sentiment_Results/sentiment_summary.csv",
    index=False
)

print("\n========== SENTIMENT SUMMARY ==========")
print(summary)

# Display sample results
print("\n========== SAMPLE RESULTS ==========")
print(df[["Quote", "Sentiment", "Compound_Score"]].head(10))

# Create sentiment distribution chart
plt.figure(figsize=(8, 5))
summary.plot(
    kind="bar",
    x="Sentiment",
    y="Count",
    legend=False
)

plt.title("Sentiment Distribution of Quotes")
plt.xlabel("Sentiment")
plt.ylabel("Number of Quotes")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    "Sentiment_Results/sentiment_distribution.png"
)
plt.close()

print("\nSentiment Analysis Completed Successfully!")
print("Results saved in Sentiment_Results folder.")
