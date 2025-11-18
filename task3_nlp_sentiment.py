import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
import pandas as pd

nltk.download("vader_lexicon")

df = pd.read_csv("reviews.csv")

sia = SentimentIntensityAnalyzer()

df["sentiment"] = df["text"].apply(lambda x: sia.polarity_scores(str(x))["compound"])
df["label"] = df["sentiment"].apply(lambda x: "positive" if x > 0 else ("negative" if x < 0 else "neutral"))

df.to_csv("sentiment_output.csv", index=False)
print(df.head())
