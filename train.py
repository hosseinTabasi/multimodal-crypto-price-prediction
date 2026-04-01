import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

df = pd.read_csv("data/sample_crypto_data.csv")

X = df[["close", "volume", "sentiment", "whale_tx_count"]]
y = df["target_up"]

model = RandomForestClassifier()
model.fit(X, y)

os.makedirs("results", exist_ok=True)
joblib.dump(model, "results/model.pkl")

print("Training done")