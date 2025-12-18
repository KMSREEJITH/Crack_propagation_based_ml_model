# train_model.py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import pickle

# --------------------------
# Random Dataset Generation
# --------------------------
np.random.seed(42)
num_samples = 1000

data = pd.DataFrame({
    "initial_crack_mm": np.random.uniform(0.5, 5.0, num_samples),
    "stress_range_MPa": np.random.uniform(50, 400, num_samples),
    "K_max_MPa_sqrt_m": np.random.uniform(10, 50, num_samples),
    "Paris_C": np.random.uniform(1e-12, 1e-10, num_samples),
    "Paris_m": np.random.uniform(2.5, 4.5, num_samples),
    "num_cycles": np.random.uniform(1e3, 1e6, num_samples)
})

# Paris law to compute final crack length (target)
# delta_a = C*(delta_K)^m * N  simplified
data["final_crack_mm"] = data["initial_crack_mm"] + \
    data["Paris_C"] * (data["K_max_MPa_sqrt_m"] ** data["Paris_m"]) * data["num_cycles"]

# --------------------------
# Train/Test Split
# --------------------------
X = data.drop("final_crack_mm", axis=1)
y = data["final_crack_mm"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --------------------------
# Train Model
# --------------------------
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# --------------------------
# Evaluate
# --------------------------
y_pred = model.predict(X_test)
print("R2 Score:", r2_score(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))

# --------------------------
# Save Model
# --------------------------
with open("crack_growth_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved as crack_growth_model.pkl")
