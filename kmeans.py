import math
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset using pandas
df = pd.read_csv('cluster_data.csv')

# Convert dataframe to the format: [feature1, feature2]
data = df.values.tolist()

k = 3  

# Initialize centroids (random points from data)
import random
centroids = random.sample(data, k)

def distance(p1, p2):
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

while True:
    clusters = [[] for _ in range(k)]

    # Assign points to nearest centroid
    for point in data:
        dists = [distance(point, c) for c in centroids]
        idx = dists.index(min(dists))
        clusters[idx].append(point)

    # Compute new centroids
    new_centroids = []
    for cluster in clusters:
        if cluster:
            x_mean = sum(p[0] for p in cluster) / len(cluster)
            y_mean = sum(p[1] for p in cluster) / len(cluster)
            new_centroids.append([x_mean, y_mean])
        else:
            new_centroids.append([0, 0])

    # Stop if no change
    if new_centroids == centroids:
        break

    centroids = new_centroids

# Output
print("Final Centroids:", centroids)
for i, cluster in enumerate(clusters):
    print(f"Cluster {i+1}: {cluster}")

# Plot clusters and centroids
colors = ['blue', 'green', 'red', 'cyan', 'magenta', 'yellow']
for i in range(k):
    cluster_points = clusters[i]
    x = [p[0] for p in cluster_points]
    y = [p[1] for p in cluster_points]
    plt.scatter(x, y, color=colors[i], label=f'Cluster {i+1}')

# Plot centroids
centroid_x = [c[0] for c in centroids]
centroid_y = [c[1] for c in centroids]
plt.scatter(centroid_x, centroid_y, color='black', marker='X', s=100, label='Centroids')

plt.xlabel('X')
plt.ylabel('Y')
plt.title('K-Means Clustering')
plt.legend()
plt.grid(True)
plt.show()
