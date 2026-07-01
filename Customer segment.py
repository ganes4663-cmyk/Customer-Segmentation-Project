import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load Dataset
# Change file name if needed
df = pd.read_csv("customers.csv")

print(df.head())

# Select Features
X = df[['Age', 'Annual Income', 'Spending Score']]

# Scale Data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# KMeans Clustering
kmeans = KMeans(n_clusters=4, random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# Cluster Summary
print("\nCustomer Segments")
print(df.groupby('Cluster')[['Age','Annual Income','Spending Score']].mean())

# Scatter Plot
plt.figure(figsize=(8,6))

plt.scatter(
    df['Annual Income'],
    df['Spending Score'],
    c=df['Cluster'],
    cmap='viridis',
    s=80
)

plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation")
plt.colorbar(label="Cluster")
plt.show()

# Save Output
df.to_csv("segmented_customers.csv", index=False)

print("\nSegmented customers saved as segmented_customers.csv")
