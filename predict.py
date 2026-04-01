import pandas as pd
import joblib

model = joblib.load("results/model.pkl")

new_data = pd.DataFrame([{
    "close": 0.0000032,
    "volume": 20000,
    "sentiment": 0.1,
    "whale_tx_count": 2
}])

pred = model.predict(new_data)[0]
prob = model.predict_proba(new_data)[0][1]

print("Prediction:", "UP" if pred == 1 else "DOWN")
print("Probability:", round(prob, 4))