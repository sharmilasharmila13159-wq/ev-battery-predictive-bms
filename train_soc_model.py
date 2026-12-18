import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_FILE = "data/battery_data.csv"          # change to your file name
FEATURES = ["voltage", "current", "temperature"]   # change to your column names
TARGET = "soc"

# 1) Load and clean the data
df = pd.read_csv(DATA_FILE)
df = df[FEATURES + [TARGET]].dropna().drop_duplicates()

X = df[FEATURES]
y = df[TARGET]

# 2) Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3) Train the model
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# 4) Evaluate
pred = model.predict(X_test)
mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))
r2 = r2_score(y_test, pred)
print(f"MAE:  {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2:   {r2:.4f}")

# 5) Plot actual vs predicted SoC
plt.figure(figsize=(8, 4))
plt.plot(y_test.values[:100], label="Actual SoC")
plt.plot(pred[:100], label="Predicted SoC")
plt.xlabel("Test sample")
plt.ylabel("SoC")
plt.legend()
plt.tight_layout()
plt.savefig("soc_comparison.png", dpi=150)

# 6) Save the trained model
joblib.dump(model, "soc_model.joblib")