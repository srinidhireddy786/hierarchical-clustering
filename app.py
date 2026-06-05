import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler

from scipy.cluster.hierarchy import linkage
from scipy.cluster.hierarchy import dendrogram

import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Mall Customer Segmentation",
    layout="wide"
)

st.title("Mall Customer Segmentation using Hierarchical Clustering")

# Load dataset
df = pd.read_csv("mall_customers.csv")

st.subheader("Dataset Preview")

st.dataframe(df)

# Feature Selection
features = df[
    ["AnnualIncome", "SpendingScore"]
]

# Scaling
scaler = StandardScaler()

X_scaled = scaler.fit_transform(features)

# Number of clusters
n_clusters = st.slider(
    "Select Number of Clusters",
    min_value=2,
    max_value=10,
    value=5
)

# Hierarchical Clustering
model = AgglomerativeClustering(
    n_clusters=n_clusters,
    linkage='ward'
)

df["Cluster"] = model.fit_predict(X_scaled)

# Scatter Plot
st.subheader("Customer Segments")

fig = px.scatter(
    df,
    x="AnnualIncome",
    y="SpendingScore",
    color=df["Cluster"].astype(str),
    hover_data=["Age", "Gender"],
    title="Customer Clusters"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# Cluster Distribution
st.subheader("Cluster Distribution")

cluster_counts = (
    df["Cluster"]
    .value_counts()
    .sort_index()
    .reset_index()
)

cluster_counts.columns = [
    "Cluster",
    "Count"
]

fig2 = px.bar(
    cluster_counts,
    x="Cluster",
    y="Count",
    title="Customers per Cluster"
)

st.plotly_chart(
    fig2,
    use_container_width=True
)

# Dendrogram
st.subheader("Dendrogram")

linked = linkage(
    X_scaled,
    method='ward'
)

fig3, ax = plt.subplots(
    figsize=(10,5)
)

dendrogram(linked)

plt.title(
    "Hierarchical Clustering Dendrogram"
)

st.pyplot(fig3)

# Cluster Summary
st.subheader("Cluster Summary")

summary = df.groupby(
    "Cluster"
)[
    ["AnnualIncome", "SpendingScore", "Age"]
].mean()

st.dataframe(summary)

# Download Results
csv = df.to_csv(index=False)

st.download_button(
    label="Download Clustered Dataset",
    data=csv,
    file_name="clustered_mall_customers.csv",
    mime="text/csv"
)