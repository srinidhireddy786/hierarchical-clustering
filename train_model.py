import pandas as pd
import joblib
import os

from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("mall_customers.csv")

# Features for clustering
X = df[["AnnualIncome", "SpendingScore"]]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train Model
model = AgglomerativeClustering(
    n_clusters=5,
    linkage='ward'
)

clusters = model.fit_predict(X_scaled)

# Save scaler
os.makedirs("models", exist_ok=True)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)

print("Scaler saved successfully")