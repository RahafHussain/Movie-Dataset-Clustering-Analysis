import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import numpy as np

# Load the dataset
data = pd.read_csv('imdb_top_1000.csv')

# Getting the relevant features
features = data[['Released_Year', 'Meta_score']]

# Checking for missing or duplicate values
print("Missing Values:")
print(features.isnull().sum(), "\n")
print("Duplicates:", data.duplicated().sum(), "\n")

# Dropping rows with missing Metascores
features = features.dropna(subset=['Meta_score'])
print("# of rows after dropping missing Metascores: ", len(features), "\n")
# Dropping rows with non-numeric values for Release Year
features['Released_Year'] = pd.to_numeric(features['Released_Year'], errors='coerce')
features = features.dropna(subset=['Released_Year'])
features['Released_Year'] = features['Released_Year'].astype(int)
print("# of rows after dropping non-numeric release years: ", len(features), "\n")

# Scaling the data
scaler = MinMaxScaler()
scaled_features = scaler.fit_transform(features)

# Plotting the data
plt.figure(figsize=(15, 10))
plt.title('Release Year vs. Metascore', fontsize=20)
plt.xlabel('Release Year', fontsize=20)
plt.ylabel('Metascore', fontsize=20)
plt.scatter(x=scaled_features[:, 0], y=scaled_features[:, 1], s=100)
plt.tick_params(axis='both', labelsize=15)
plt.show()

# Using the elbow method to determine the optimal number of clusters 
inertia = []
for i in range(1, 11): # Trying different numbers of clusters from 1 to 10
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(scaled_features)
    inertia.append(kmeans.inertia_)

# Plotting the elbow curve
plt.figure(figsize=(15, 10))
plt.plot(range(1, 11), inertia, marker='o', linestyle='--')
plt.title('Elbow Method for Optimal Clusters', fontsize=20)
plt.xlabel('Number of Clusters', fontsize=20)
plt.ylabel('Inertia', fontsize=20)
plt.xticks(range(1, 11))
plt.tick_params(axis='both', labelsize=15)
plt.show()

# Applying K-Means with the optimal number of clusters (3, according to the elbow curve)
clusters = 3
kmeans = KMeans(n_clusters=clusters, init='k-means++', random_state=42)
kmeans.fit(scaled_features)

# Cluster labels and centroids
labels = kmeans.labels_
centroids = kmeans.cluster_centers_

# Plotting the clusters
h = 0.02
min_x, max_x = scaled_features[:, 1].min() - 0.01, scaled_features[:, 1].max() + 0.01
min_y, max_y = scaled_features[:, 0].min() - 0.01, scaled_features[:, 0].max() + 0.01
xx, yy = np.meshgrid(np.arange(min_x, max_x, h), np.arange(min_y, max_y, h))
z = kmeans.predict(np.c_[xx.ravel(), yy.ravel()])
z = z.reshape(xx.shape)

plt.figure(figsize=(15, 10))
plt.imshow(z, interpolation='nearest', extent=(xx.min(), xx.max(), yy.min(), yy.max()), cmap=plt.cm.Pastel2, aspect='auto', origin='lower')
plt.scatter(scaled_features[:, 1], scaled_features[:, 0], c=labels, s=100, cmap=plt.cm.Paired)
plt.scatter(centroids[:, 1], centroids[:, 0], s=300, c='red', alpha=0.5, marker='X')
plt.title('K-Means Clustering - Release Year vs. Metascore', fontsize=20)
plt.xlabel('Release Year', fontsize=20)
plt.ylabel('Metascore', fontsize=20)
plt.tick_params(axis='both', labelsize=15)
plt.show()

# Print the centroids with their original values
original_centroids = scaler.inverse_transform(centroids)
for i, centroid in enumerate(original_centroids):
    release_year = int(round(centroid[0]))
    metascore = int(round(centroid[1]))
    print(f"Centroid {i+1}: Release Year = {release_year}, Metascore = {metascore}")